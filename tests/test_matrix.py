"""Coordinator CPU contracts and actual process timeout; no model/GPU acceptance."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from budian.config import Config
from tools.validate_matrix import GROUPS,inspect_manifest,run,run_child


class MatrixTests(unittest.TestCase):
    def fixture(self,root):
        model=root/'fixture-model';model.mkdir()
        (model/'config.json').write_text('{"model_type":"fixture"}')
        cases=root/'cases.jsonl';cases.write_text('{"messages":[{"role":"user","content":"fixture"}],"input_tokens":1}\n')
        groups=[]
        for index,(weights,kv) in enumerate(GROUPS):
            c=Config(kv_cache_dtype=kv);c.repository.path=str(model)
            config=root/f'config-{index}.json';config.write_text(json.dumps(asdict(c)))
            groups.append({'weights':weights,'kv':kv,'config':config.name,'cases':cases.name})
        manifest=root/'matrix.json';manifest.write_text(json.dumps({'groups':groups}))
        return manifest

    def test_empty_template_is_blocked_and_nvfp4_or_duplicate_labels_never_run(self):
        template=Path(__file__).resolve().parents[1]/'examples/acceptance-matrix.json'
        with tempfile.TemporaryDirectory() as temporary,patch('tools.validate_matrix.run_child') as child:
            root=Path(temporary)
            result=run(template,root/'empty',execute=True)
            self.assertEqual(result['status'],'blocked');child.assert_not_called()
            manifest=self.fixture(root)
            data=json.loads(manifest.read_text());data['groups'][0]['weights']='nvfp4';manifest.write_text(json.dumps(data))
            with self.assertRaises(ValueError):inspect_manifest(manifest)
            data['groups'][0]['weights']='fp8';manifest.write_text(json.dumps(data))
            with self.assertRaises(ValueError):inspect_manifest(manifest)
            data['groups'][0]['weights']='int4';data['groups'][-1]=data['groups'][0];manifest.write_text(json.dumps(data))
            with self.assertRaises(ValueError):inspect_manifest(manifest)

    def test_kv_mismatch_no_gpu_and_existing_output_are_explicit(self):
        with tempfile.TemporaryDirectory() as temporary,patch('tools.validate_matrix.run_child') as child:
            root=Path(temporary);manifest=self.fixture(root)
            no_gpu={'gpus':[],'packages':{'vllm':None},'cuda_runtime':{'available':False}}
            with patch('tools.validate_matrix.detect',return_value=no_gpu):
                result=run(manifest,root/'blocked',execute=True)
            self.assertEqual(result['status'],'blocked');child.assert_not_called()
            with self.assertRaises(FileExistsError):run(manifest,root/'blocked')
            path=root/'config-0.json';config=json.loads(path.read_text());config['kv_cache_dtype']='fp8';path.write_text(json.dumps(config))
            self.assertIn('config_kv_does_not_match_declared_group',inspect_manifest(manifest)[0]['blockers'])

    def test_weight_filter_allows_two_kv_groups_without_other_weight_configs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);manifest=self.fixture(root)
            data=json.loads(manifest.read_text())
            for row in data['groups']:
                if row['weights']=='mxfp4': row['config']=''
            manifest.write_text(json.dumps(data))
            result=run(manifest,root/'plan',weights='int4')
            self.assertEqual(result['status'],'planned')
            self.assertEqual([(row['weights_declared'],row['kv']) for row in result['groups']],
                             [('int4','bfloat16'),('int4','fp8')])
            self.assertEqual(result['acceptance'],'not_completed')

    def test_serial_reports_are_smoke_only_and_first_failure_stops_later_groups(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);manifest=self.fixture(root)
            hardware={'gpus':[{'synthetic':True}],'packages':{'vllm':'fixture'},'cuda_runtime':{'available':True}}
            seen=[]
            def fixture_child(argv,timeout):
                seen.append(argv)
                Path(argv[argv.index('--output')+1]).write_text(json.dumps({'status':'smoke_completed','real_forward':True,'model_fingerprint':'synthetic-contract-only'}))
                return {'returncode':0,'timed_out':False,'process_group_cleanup_confirmed':True}
            with patch('tools.validate_matrix.detect',return_value=hardware),patch('tools.validate_matrix.run_child',side_effect=fixture_child):
                result=run(manifest,root/'success',execute=True)
            self.assertEqual(len(seen),4)
            self.assertEqual(result['status'],'smoke_completed')
            self.assertEqual(result['acceptance'],'not_completed')
            self.assertFalse(result['quality_verified'])
            with patch('tools.validate_matrix.detect',return_value=hardware),patch('tools.validate_matrix.run_child',return_value={'returncode':2,'timed_out':False,'process_group_cleanup_confirmed':False}) as child:
                result=run(manifest,root/'failed',execute=True)
            self.assertEqual(child.call_count,1)
            self.assertEqual(result['groups'][1]['status'],'not_run_after_failure')

    def test_actual_timed_out_cpu_child_is_terminated_before_return(self):
        result=run_child([sys.executable,'-c','import time;time.sleep(60)'],.05)
        self.assertTrue(result['timed_out'])
        self.assertTrue(result['process_group_cleanup_confirmed'])
        self.assertNotEqual(result['returncode'],0)

    def test_interrupt_records_unstarted_groups_without_running_them(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);manifest=self.fixture(root)
            hardware={'gpus':[{}],'packages':{'vllm':'fixture'},'cuda_runtime':{'available':True}}
            with patch('tools.validate_matrix.detect',return_value=hardware),patch('tools.validate_matrix.run_child',side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):run(manifest,root/'cancelled',execute=True)
            report=json.loads((root/'cancelled/matrix.json').read_text())
            self.assertEqual(report['status'],'cancelled')
            self.assertEqual(report['groups'][1]['status'],'not_run_after_cancel')
