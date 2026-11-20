import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import httpx

from budian.config import Config
from budian.credentials import api_key
from budian.deployment import (activate, environment, initialize, read_json, recover_interrupted,
                               release, selected_release, stage, verify_release, smoke)
from budian.runtime import write_metadata
from budian.runtime import process_ticks
from test_core import fixture

SERVER = '''
import argparse,json
from http.server import BaseHTTPRequestHandler,HTTPServer
p=argparse.ArgumentParser();p.add_argument('port',type=int);p.add_argument('model');a=p.parse_args()
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args): pass
 def answer(self,value):
  data=json.dumps(value).encode();self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
 def do_GET(self):
  self.answer({'data':[{'id':a.model}]} if self.path=='/v1/models' else {})
 def do_POST(self):
  self.rfile.read(int(self.headers.get('content-length',0)))
  if a.model=='rawonly':
   if self.path=='/v1/chat/completions':
    self.send_response(400);self.send_header('Content-Length','0');self.end_headers();return
   self.answer({'choices':[{'text':'OK'}],'usage':{'completion_tokens':1}});return
  self.answer({'choices':[{'message':{'content':'' if a.model=='empty' else 'OK'}}]})
HTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
'''


class ProcessManager:
    """Actual socket/process boundary; systemd and CUDA are represented by this fixture."""
    def __init__(self, root, script, port):
        self.root, self.script, self.port = root, script, port
        self.child = None

    def start(self):
        name = selected_release(self.root)
        _, manifest = release(self.root, name)
        model = manifest['connection']['served_model_name']
        self.child = subprocess.Popen([sys.executable, str(self.script), str(self.port), model],
                                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.monotonic() + 3
        with httpx.Client(trust_env=False) as client:
            while time.monotonic() < deadline:
                try:
                    if client.get(f'http://127.0.0.1:{self.port}/health', timeout=.2).status_code == 200:
                        return
                except httpx.HTTPError:
                    time.sleep(.02)
        raise ValueError('synthetic service failed to start')

    def stop(self):
        if self.child is not None:
            self.child.terminate()
            self.child.wait(timeout=3)
            self.child.stderr.close()
            self.child = None


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.base = Path(self.directory.name)
        model = self.base / 'model'; model.mkdir(); fixture(model)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0)); port = sock.getsockname()[1]
        self.config = Config(port=port, dashboard_port=None, state_dir=str(self.base/'state'))
        self.config.repository.path = str(model)
        self.path = self.base/'service.json'; self.config.save(self.path)
        self.root = self.base/'releases'
        self.initial = initialize(self.path,self.root,'oryn.service')['active']
        self.env = patch.dict(os.environ,BUDIAN_API_KEY='fixture-key');self.env.start();self.addCleanup(self.env.stop)

    def test_configuration_drift_prevents_loading(self):
        path,_ = verify_release(self.root,self.initial)
        data = read_json(path/'config.json');data['port']+=1;write_metadata(path/'config.json',data)
        with self.assertRaisesRegex(ValueError,'changed'):
            verify_release(self.root,self.initial)

    def test_dependency_and_model_drift_are_rejected(self):
        path,_=release(self.root,self.initial)
        value=environment(sys.executable,path/'config.json')
        value['packages'].append(['changed-package','1'])
        with patch('budian.deployment.environment',return_value=value), self.assertRaisesRegex(ValueError,'changed'):
            verify_release(self.root,self.initial)
        (Path(self.config.repository.path)/'config.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'changed'):
            verify_release(self.root,self.initial)

    def test_large_tokenizer_metadata_is_hashed_without_rejecting_the_model(self):
        path=Path(self.config.repository.path)/'tokenizer.json'
        with path.open('wb') as stream:
            stream.seek(33*1024*1024)
            stream.write(b' ')
        candidate=stage(self.path,self.root,sys.executable,'large-tokenizer')['release']
        _,manifest=verify_release(self.root,candidate)
        self.assertEqual(len(manifest['model_reference']['files']['tokenizer.json']['sha256']),64)

    def test_base_model_without_chat_template_can_complete_release_probe(self):
        self.config.served_model_name='rawonly';self.config.save(self.path)
        candidate=stage(self.path,self.root,sys.executable,'rawonly')['release']
        script=self.base/'server.py';script.write_text(SERVER)
        manager=ProcessManager(self.root,script,self.config.port)
        self.addCleanup(manager.stop)
        manager.start()
        result=activate(self.root,candidate,timeout=3,manager=manager)
        self.assertEqual(result['status'],'committed')

    def test_probe_does_not_mask_execution_errors_and_accepts_generated_special_tokens(self):
        _,manifest=release(self.root,self.initial)
        connection=manifest['connection']
        original=httpx.Client
        for mode in ('execution-error','special-token'):
            paths=[]
            def respond(request):
                paths.append(request.url.path)
                if request.url.path=='/v1/models':
                    return httpx.Response(200,json={'data':[{'id':connection['served_model_name']}]})
                if request.url.path=='/health':
                    return httpx.Response(200,json={})
                return (httpx.Response(500,json={'error':{'message':'fixture'}}) if mode=='execution-error'
                        else httpx.Response(200,json={'choices':[{'message':{'content':''}}],
                                                     'usage':{'completion_tokens':1}}))
            client=original(transport=httpx.MockTransport(respond),base_url='http://fixture')
            with patch('budian.deployment.httpx.Client',return_value=client):
                if mode=='execution-error':
                    with self.assertRaises(httpx.HTTPStatusError):
                        smoke(connection,'fixture-key',3)
                else:
                    smoke(connection,'fixture-key',3)
            self.assertNotIn('/v1/completions',paths)

    def test_public_status_failure_after_commit_preserves_confirmed_candidate(self):
        from budian.deployment import status
        candidate=stage(self.path,self.root,sys.executable,'candidate')['release']
        script=self.base/'server.py';script.write_text(SERVER)
        manager=ProcessManager(self.root,script,self.config.port)
        self.addCleanup(manager.stop);manager.start()
        def public_status(root,phase,reason=None):
            if phase=='committed':
                raise OSError('fixture status write failure')
            status(root,phase,reason)
        with patch('budian.deployment.status',side_effect=public_status):
            with self.assertRaises(OSError):
                activate(self.root,candidate,timeout=3,manager=manager)
        state=read_json(self.root/'state.json')
        self.assertEqual(state['active'],candidate)
        self.assertEqual(state['previous'],self.initial)
        self.assertIsNone(state['pending'])

    def test_staging_preserves_ports_and_interrupted_owner_uses_confirmed_release(self):
        self.config.port+=1;self.config.save(self.path)
        with self.assertRaisesRegex(ValueError,'preserve'):
            stage(self.path,self.root,sys.executable,'changed-port')
        state=read_json(self.root/'state.json')
        state['pending']={'release':'unconfirmed','pid':-1,'start_ticks':'1'}
        write_metadata(self.root/'state.json',state)
        with self.assertRaisesRegex(ValueError,'recovery is pending'):
            stage(self.path,self.root,sys.executable,'blocked')
        with self.assertRaisesRegex(ValueError,'recovery is pending'):
            activate(self.root,self.initial,timeout=3)
        self.assertEqual(selected_release(self.root),self.initial)
        recover_interrupted(self.root)
        self.assertIsNone(read_json(self.root/'state.json')['pending'])
        self.assertEqual(read_json(self.base/'state/deployment-status.json')['phase'],'interrupted')

    def test_candidate_commit_rollback_and_failed_candidate_with_actual_socket(self):
        self.config.served_model_name='candidate';self.config.save(self.path)
        candidate=stage(self.path,self.root,sys.executable,'candidate')['release']
        script=self.base/'server.py';script.write_text(SERVER)
        manager=ProcessManager(self.root,script,self.config.port)
        self.addCleanup(manager.stop)
        manager.start()
        result=activate(self.root,candidate,timeout=3,manager=manager)
        self.assertEqual(result['status'],'committed')
        self.assertEqual(read_json(self.root/'state.json')['previous'],self.initial)
        pid=manager.child.pid
        self.assertTrue(activate(self.root,candidate,timeout=3,manager=manager)['already_active'])
        self.assertEqual(manager.child.pid,pid)
        self.assertEqual(read_json(self.root/'state.json')['previous'],self.initial)
        self.assertEqual(activate(self.root,self.initial,timeout=3,manager=manager,check_current=False)['status'],'committed')
        # The unhealthy candidate's name is mismatched by the synthetic manager.
        original=manager.start
        def broken():
            original()
            if selected_release(self.root)==candidate:
                raise ValueError('candidate load failed')
        with patch.object(manager,'start',side_effect=broken):
            result=activate(self.root,candidate,timeout=3,manager=manager)
        self.assertEqual(result['status'],'rolled_back')
        self.assertEqual(read_json(self.root/'state.json')['active'],self.initial)
        self.assertIsNone(read_json(self.root/'state.json')['pending'])
        self.assertEqual(read_json(self.base/'state/deployment-status.json')['phase'],'rolled_back')
        self.config.served_model_name='empty';self.config.save(self.path)
        bad=stage(self.path,self.root,sys.executable,'bad-generation')['release']
        result=activate(self.root,bad,timeout=3,manager=manager)
        self.assertEqual(result['status'],'rolled_back')
        self.assertEqual(read_json(self.root/'state.json')['active'],self.initial)

    def test_failed_rollback_reports_intervention_and_keeps_confirmed_pointer(self):
        candidate=stage(self.path,self.root,sys.executable,'candidate')['release']
        script=self.base/'server.py';script.write_text(SERVER)
        manager=ProcessManager(self.root,script,self.config.port)
        self.addCleanup(manager.stop);manager.start()
        with patch.object(manager,'start',side_effect=ValueError('unavailable')):
            with self.assertRaisesRegex(ValueError,'intervention'):
                activate(self.root,candidate,timeout=3,manager=manager)
        self.assertEqual(read_json(self.root/'state.json')['active'],self.initial)
        self.assertEqual(read_json(self.root/'state.json')['pending']['phase'],'recovering')
        self.assertEqual(read_json(self.base/'state/deployment-status.json')['phase'],'rollback_failed')

    def test_generated_credential_is_private_and_symlinks_are_refused(self):
        with patch.dict(os.environ,{},clear=True):
            path=Path(self.config.state_dir)/'api-key';path.write_text('private-key\n');path.chmod(0o600)
            self.assertEqual(api_key(self.config),'private-key')
            path.chmod(0o644);self.assertIsNone(api_key(self.config))
            path.unlink();path.symlink_to(self.path);self.assertIsNone(api_key(self.config))

    def test_interruption_after_old_service_stop_is_recovered_by_independent_monitor(self):
        state=read_json(self.root/'state.json')
        state['pending']={'release':'unconfirmed','phase':'stopping','pid':-1,'start_ticks':'1'}
        write_metadata(self.root/'state.json',state)
        script=self.base/'server.py';script.write_text(SERVER)
        manager=ProcessManager(self.root,script,self.config.port);self.addCleanup(manager.stop)
        recover_interrupted(self.root,restart=True,manager=manager,timeout=3)
        self.assertIsNone(read_json(self.root/'state.json')['pending'])
        self.assertEqual(read_json(self.root/'state.json')['active'],self.initial)
        with httpx.Client(trust_env=False) as client:
            self.assertEqual(client.get(f'http://127.0.0.1:{self.config.port}/v1/models').json()['data'][0]['id'],'budian')

    def test_controller_death_stops_unconfirmed_process_and_restarts_confirmed_selection(self):
        script=self.base/'server.py';script.write_text(SERVER)
        shim=self.base/'candidate-python'
        shim.write_text(f'#!{sys.executable}\n'+'''import os,sys,json
if sys.argv[1:3] == ['-m','budian.cli']:
 value=json.load(open(sys.argv[sys.argv.index('--config')+1]))
 os.execv(sys.executable,[sys.executable,''' + repr(str(script)) + ''',str(value['port']),value['served_model_name']])
os.execv(sys.executable,[sys.executable,*sys.argv[1:]])
''')
        shim.chmod(0o700)
        root=self.base/'interrupted'
        original=initialize(self.path,root,'oryn.service',python=shim)['active']
        self.config.served_model_name='candidate';self.config.save(self.path)
        candidate=stage(self.path,root,shim,'candidate')['release']
        owner=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])
        launcher=None
        def launch():
            return subprocess.Popen([sys.executable,'-m','budian.deployment',str(root)],
                                    stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        def wait_model(name):
            deadline=time.monotonic()+8
            with httpx.Client(trust_env=False,timeout=.3) as client:
                while time.monotonic()<deadline:
                    try:
                        response=client.get(f'http://127.0.0.1:{self.config.port}/v1/models')
                        if response.json()['data'][0]['id']==name:
                            return
                    except (httpx.HTTPError,ValueError,KeyError):
                        pass
                    time.sleep(.05)
            self.fail('release process did not become ready')
        try:
            state=read_json(root/'state.json')
            state['pending']={'release':candidate,'pid':owner.pid,'start_ticks':process_ticks(owner.pid)}
            write_metadata(root/'state.json',state)
            launcher=launch();wait_model('candidate')
            owner.terminate();owner.wait(timeout=3)
            self.assertEqual(launcher.wait(timeout=8),1)
            launcher.stderr.close()
            launcher=launch();wait_model('budian')
            self.assertEqual(read_json(root/'state.json')['active'],original)
            self.assertIsNone(read_json(root/'state.json')['pending'])
        finally:
            if owner.poll() is None:
                owner.terminate();owner.wait(timeout=3)
            if launcher is not None:
                if launcher.poll() is None:
                    launcher.terminate();launcher.wait(timeout=8)
                launcher.stderr.close()
