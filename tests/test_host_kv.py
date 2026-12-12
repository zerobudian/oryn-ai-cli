import json
import unittest
from unittest.mock import patch
from budian.config import Config
from budian.host_kv import plan, gpu_utilization, runtime_pressure, memory_snapshot, GIB
from budian.optimization import resolve
from budian.runtime import command
from test_optimization import gpu


class HostKVTests(unittest.TestCase):
    def test_zdr_cpu_pool_is_ram_only_and_safety_is_forbidden(self):
        c=Config(retention='zdr',cpu_kv_cache_gib=8).validate()
        memory={'total_bytes':90*GIB,'available_bytes':80*GIB,'shm_free_bytes':40*GIB,'shm_filesystem':'tmpfs'}
        result=plan(c,memory)
        self.assertEqual(result['engine_options']['kv_transfer_config']['kv_connector_extra_config']['spec_name'],'CPUOffloadingSpec')
        for filesystem in (None,'ext4','overlay'):
            with self.subTest(filesystem=filesystem), self.assertRaisesRegex(ValueError,'RAM-backed'):
                plan(c,{**memory,'shm_filesystem':filesystem})
        with self.assertRaises(ValueError):
            Config(cpu_kv_cache_gib=8,kv_retention_enabled=False).validate()
        for retention in ('zdr','kv'):
            with self.subTest(retention=retention), self.assertRaises(ValueError):
                Config(retention=retention,safety_backend='decider_08').validate()

    def test_large_finite_gib_settings_fail_capacity_checks_without_overflow(self):
        memory = {'shm_filesystem':'tmpfs','total_bytes': 100*GIB, 'available_bytes': 90*GIB, 'shm_free_bytes': 80*GIB}
        for field in ('cpu_kv_cache_gib', 'host_ram_reserve_gib'):
            c = Config(retention='kv', cpu_kv_cache_gib=8)
            setattr(c, field, 1e308)
            c.validate()
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'CPU KV pool'):
                plan(c, memory)

    def test_real_reader_applies_cgroup_v2_and_v1_limits(self):
        from pathlib import Path
        from types import SimpleNamespace
        for legacy in (False, True):
            files={'/proc/meminfo': 'MemTotal: 104857600 kB\nMemAvailable: 94371840 kB\n'}
            if legacy:
                files.update({'/sys/fs/cgroup/memory/memory.limit_in_bytes': str(40*GIB),
                              '/sys/fs/cgroup/memory/memory.usage_in_bytes': str(35*GIB)})
            else:
                files.update({'/sys/fs/cgroup/memory.max': str(40*GIB), '/sys/fs/cgroup/memory.current': str(35*GIB)})
            with patch.object(Path,'exists',lambda p: str(p) in files), patch.object(Path,'read_text',lambda p: files[str(p)]), patch('budian.host_kv.shutil.disk_usage',return_value=SimpleNamespace(free=80*GIB)):
                memory=memory_snapshot()
            self.assertEqual(memory['total_bytes'],40*GIB)
            self.assertEqual(memory['available_bytes'],5*GIB)

    def test_reclaimable_page_cache_counts_as_available_memory(self):
        from pathlib import Path
        from types import SimpleNamespace
        # Mirrors the real GPU instance: 66 GiB cgroup limit, 35 GiB current
        # dominated by page cache, ~40 GiB reclaimable inactive_file.
        for legacy, stat_name in ((False, 'inactive_file'), (True, 'total_inactive_file')):
            with self.subTest(legacy=legacy):
                files = {'/proc/meminfo': 'MemTotal: 104857600 kB\nMemAvailable: 94371840 kB\n',
                         '/sys/fs/cgroup/memory/memory.stat': f'anon 1000\n{stat_name} {40 * GIB}\n'}
                if legacy:
                    files.update({'/sys/fs/cgroup/memory/memory.limit_in_bytes': str(66 * GIB),
                                  '/sys/fs/cgroup/memory/memory.usage_in_bytes': str(35 * GIB)})
                else:
                    files.update({'/sys/fs/cgroup/memory.max': str(66 * GIB),
                                  '/sys/fs/cgroup/memory.current': str(35 * GIB),
                                  '/sys/fs/cgroup/memory.stat': f'anon 1000\n{stat_name} {40 * GIB}\n'})
                with patch.object(Path, 'exists', lambda p: str(p) in files), \
                     patch.object(Path, 'read_text', lambda p: files[str(p)]), \
                     patch('budian.host_kv.shutil.disk_usage', return_value=SimpleNamespace(free=80 * GIB)):
                    memory = memory_snapshot()
                self.assertEqual(memory['total_bytes'], 66 * GIB)
                self.assertEqual(memory['available_bytes'], 71 * GIB)
                # The 16 GiB pool the old accounting rejected now fits.
                memory['shm_filesystem'] = 'tmpfs'
                config = Config(retention='kv', cpu_kv_cache_gib=16)
                self.assertTrue(plan(config, memory)['enabled'])

    def test_missing_or_corrupt_stat_falls_back_to_no_reclaimable(self):
        from pathlib import Path
        from types import SimpleNamespace
        files = {'/proc/meminfo': 'MemTotal: 104857600 kB\nMemAvailable: 94371840 kB\n',
                 '/sys/fs/cgroup/memory.max': str(40 * GIB),
                 '/sys/fs/cgroup/memory.current': str(35 * GIB),
                 '/sys/fs/cgroup/memory.stat': 'anon not-a-number\n'}
        with patch.object(Path, 'exists', lambda p: str(p) in files), \
             patch.object(Path, 'read_text', lambda p: files[str(p)]), \
             patch('budian.host_kv.shutil.disk_usage', return_value=SimpleNamespace(free=80 * GIB)):
            memory = memory_snapshot()
        self.assertEqual(memory['available_bytes'], 5 * GIB)
        # A large pool still fails closed without reclaimable accounting.
        memory['shm_filesystem'] = 'tmpfs'
        with self.assertRaises(ValueError):
            plan(Config(retention='kv', cpu_kv_cache_gib=16), memory)

    def test_native_pool_is_bounded_by_ram_cgroup_and_shm(self):
        config = Config(retention='kv', cpu_kv_cache_gib=None)
        memory = {'shm_filesystem':'tmpfs','total_bytes': 100*GIB, 'available_bytes': 90*GIB, 'shm_free_bytes': 80*GIB}
        result = plan(config, memory)
        self.assertEqual(result['cpu_bytes'], 50*GIB)
        self.assertEqual(result['engine_options']['kv_transfer_config']['kv_connector'], 'OffloadingConnector')
        memory['shm_free_bytes'] = 64*1024**2
        with self.assertRaises(ValueError): plan(config, memory)
        memory['shm_free_bytes'] = 80*GIB
        memory['available_bytes'] = 8*GIB
        with self.assertRaises(ValueError): plan(config, memory)

    def test_explicit_budget_and_zdr_do_not_silently_change_policy(self):
        for value in [-1, True, 'auto', float('nan')]:
            with self.assertRaises(ValueError): Config(cpu_kv_cache_gib=value).validate()
        Config(cpu_kv_cache_gib=None).validate()
        with self.assertRaises(ValueError): Config(retention='kv',cpu_kv_cache_gib=None,verification_mode='verified').validate()
        self.assertFalse(plan(Config())['enabled'])

    def test_cpu_pool_reserves_the_resident_ple_table(self):
        from budian.model_profile import QWEN4_35B_A3B
        memory = {'shm_filesystem': 'tmpfs', 'total_bytes': 64 * GIB,
                  'available_bytes': 50 * GIB, 'shm_free_bytes': 40 * GIB}
        config = Config(cpu_kv_cache_gib=None)
        with patch('budian.optimization.declared_profile', return_value=QWEN4_35B_A3B):
            result = plan(config, memory)
            expected_ple = QWEN4_35B_A3B.ngram_host_bytes()['host_bytes']
            self.assertEqual(result['reserved_ple_bytes'], expected_ple)
            self.assertEqual(result['cpu_bytes'], 50 * GIB - 8 * GIB - expected_ple)
            config.cpu_kv_cache_gib = 16
            with self.assertRaises(ValueError):
                plan(config, memory)
        memory = {'shm_filesystem':'tmpfs','total_bytes': 100*GIB, 'available_bytes': 90*GIB, 'shm_free_bytes': 80*GIB}
        with self.assertRaises(ValueError): plan(Config(retention='kv', cpu_kv_cache_gib=60), memory)

    def test_session_kv_mode_selects_the_out_of_tree_spec(self):
        memory = {'shm_filesystem': 'tmpfs', 'total_bytes': 100 * GIB, 'available_bytes': 90 * GIB, 'shm_free_bytes': 80 * GIB}
        config = Config(retention='kv', cpu_kv_cache_gib=8, session_kv_mode='observe').validate()
        transfer = plan(config, memory)['engine_options']['kv_transfer_config']
        self.assertEqual(transfer['kv_connector'], 'SessionKVObservingConnector')
        self.assertEqual(transfer['kv_connector_module_path'], 'budian.session_kv_connector')
        extra = plan(config, memory)['engine_options']['kv_transfer_config']['kv_connector_extra_config']
        self.assertEqual(extra['spec_name'], 'SessionKVOffloadingSpec')
        self.assertEqual(extra['spec_module_path'], 'budian.session_kv_spec')
        self.assertEqual(extra['session_kv_mode'], 'observe')
        self.assertEqual(extra['gpu_cycle_seconds'], 600)
        self.assertEqual(extra['host_cycle_seconds'], 1800)
        native = plan(Config(retention='kv', cpu_kv_cache_gib=8), memory)
        native_extra = native['engine_options']['kv_transfer_config']['kv_connector_extra_config']
        self.assertEqual(native_extra['spec_name'], 'CPUOffloadingSpec')
        self.assertNotIn('session_kv_mode', native_extra)

    def test_session_kv_configuration_requires_a_pool_and_retention(self):
        for kwargs in ({'session_kv_mode': 'observe'},
                       {'session_kv_mode': 'on'},
                       {'session_kv_mode': 'observe', 'cpu_kv_cache_gib': 8, 'kv_retention_enabled': False}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs).validate()

    def test_gpu_startup_cap_and_actual_connector_argv(self):
        config = Config(retention='kv', cpu_kv_cache_gib=8, gpu_memory_utilization=.99)
        devices = [gpu(0,'12.0',32768)]
        self.assertEqual(gpu_utilization(config, devices), .9)
        devices[0]['free_mib']=4096
        self.assertEqual(gpu_utilization(config, devices), 2048/32768)
        devices[0]['free_mib']=1024
        with self.assertRaises(ValueError): gpu_utilization(config, devices)
        for total, free in [(0, 0), (32768, float('nan')), (32768, 32769)]:
            with self.assertRaises(ValueError):
                gpu_utilization(config, [dict(total_mib=total, free_mib=free)])
        memory = {'shm_filesystem':'tmpfs','total_bytes': 100*GIB, 'available_bytes': 90*GIB, 'shm_free_bytes': 80*GIB}
        execution = resolve(config, {'gpus':[gpu(0,'12.0',32768)]})
        with patch('budian.host_kv.memory_snapshot', return_value=memory): cmd=command(config, {}, execution)
        self.assertEqual(json.loads(cmd[cmd.index('--kv-transfer-config')+1])['kv_connector_extra_config']['cpu_bytes_to_use'], 8*GIB)
        self.assertEqual(cmd[cmd.index('--gpu-memory-utilization')+1], '0.9')

    def test_runtime_pressure_and_blackwell_default(self):
        config=Config(retention='kv', cpu_kv_cache_gib=8)
        memory={'shm_filesystem':'tmpfs','total_bytes':100*GIB,'available_bytes':50*GIB,'shm_free_bytes':80*GIB}
        with patch('budian.host_kv.memory_snapshot',return_value=memory), patch.dict('os.environ',{},clear=True), patch('budian.host_kv.subprocess.run') as run:
            run.return_value.stdout='0, GPU-test-0, 32768, 4096\n'
            self.assertFalse(runtime_pressure(config))
            run.return_value.stdout='0, GPU-test-0, 32768, 2000\n'
            self.assertTrue(runtime_pressure(config))
        self.assertEqual(resolve(Config(), {'gpus':[gpu(0,'8.9')]})['profile'],'portable')
        self.assertEqual(resolve(Config(), {'gpus':[gpu(0,'12.0')]})['profile'],'blackwell_sm120')


class HostKVGatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_initial_reserve_probe_allows_requests_without_waiting_for_sweep(self):
        import httpx
        from budian.gateway import create_app
        c = Config(adaptive_admission=False, retention='kv', cpu_kv_cache_gib=8)
        with patch.dict('os.environ', {'BUDIAN_API_KEY': 'fixture'}), \
             patch('budian.gateway.runtime_pressure', return_value=False) as probe:
            app = create_app(c, 'private', httpx.MockTransport(lambda request: httpx.Response(200, json={})))
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url='http://test',
                    headers={'Authorization': 'Bearer fixture'}) as client:
                probe.assert_called_once_with(c)
                result = await client.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'text'}]})
                self.assertEqual(result.status_code, 200)

    async def test_failed_initial_reserve_probe_keeps_admission_closed(self):
        import httpx
        from budian.gateway import create_app
        c = Config(adaptive_admission=False, retention='kv', cpu_kv_cache_gib=8)
        with patch.dict('os.environ', {'BUDIAN_API_KEY': 'fixture'}), \
             patch('budian.gateway.runtime_pressure', side_effect=ValueError('no telemetry')):
            app = create_app(c, 'private', httpx.MockTransport(lambda request: httpx.Response(200, json={})))
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url='http://test',
                    headers={'Authorization': 'Bearer fixture'}) as client:
                result = await client.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'text'}]})
                self.assertEqual(result.status_code, 429)

    async def test_pressure_closes_admission_and_clears_external_connector(self):
        import asyncio
        import httpx
        from budian.gateway import create_app
        seen=[]
        async def handler(request):
            seen.append(request)
            return httpx.Response(200,json={'success':True})
        config=Config(adaptive_admission=False, retention='kv',cpu_kv_cache_gib=8,cache_ttl_seconds=1)
        with patch.dict('os.environ',{'BUDIAN_API_KEY':'fixture'}), patch('budian.gateway.runtime_pressure',return_value=True):
            app=create_app(config,'backend',httpx.MockTransport(handler))
            async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test',headers={'Authorization':'Bearer fixture'}) as client:
                response=await client.post('/v1/chat/completions',json={'messages':[{'role':'user','content':'fixture'}]})
                self.assertEqual(response.status_code,429)
                await asyncio.sleep(1.2)
                self.assertTrue(any(r.url.path=='/reset_prefix_cache' and r.url.params.get('reset_external')=='true' for r in seen))


class CacheCycleTests(unittest.TestCase):
    def test_gpu_cleanup_does_not_extend_host_generation(self):
        from budian.host_kv import CacheCycles
        cycle=CacheCycles(0)
        self.assertIsNone(cycle.due(599))
        self.assertEqual(cycle.due(600),'gpu')
        # Failed operations do not call complete and must stay due.
        self.assertEqual(cycle.due(601),'gpu')
        cycle.complete('gpu',601)
        self.assertIsNone(cycle.due(602))
        self.assertEqual(cycle.due(1800),'all')
        cycle.complete('all',1800)
        self.assertIsNone(cycle.due(1801))
        self.assertEqual(cycle.due(1801,True),'all')

    def test_cycle_bounds_and_nonfinite_telemetry(self):
        for kwargs in ({'gpu_kv_cycle_seconds':True},{'host_kv_cycle_seconds':0},
                       {'gpu_kv_cycle_seconds':1000,'host_kv_cycle_seconds':900}):
            with self.assertRaises(ValueError): Config(**kwargs).validate()
        config=Config(adaptive_admission=False, retention='kv',cpu_kv_cache_gib=8)
        memory={'shm_filesystem':'tmpfs','total_bytes':100*GIB,'available_bytes':50*GIB,'shm_free_bytes':80*GIB}
        with patch('budian.host_kv.memory_snapshot',return_value=memory),patch.dict('os.environ',{},clear=True),patch('budian.host_kv.subprocess.run') as run:
            run.return_value.stdout='0, GPU-test-0, 32768, NaN\n'
            with self.assertRaises(ValueError): runtime_pressure(config)
            run.return_value.stdout='partial driver output\n'
            with self.assertRaises(ValueError): runtime_pressure(config)
            run.return_value.stdout='0, GPU-test-0, 32768, 20000\n'
            config.tensor_parallel_size=2
            with self.assertRaises(ValueError): runtime_pressure(config)


class TieredGatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_gpu_reset_preserves_host_namespace_host_expiry_rotates_it(self):
        import asyncio
        import httpx
        from budian.gateway import create_app
        now=[0.]
        seen=[]
        reset_ok=[True]
        async def handler(request):
            seen.append(request)
            if request.url.path=='/reset_prefix_cache':
                return httpx.Response(200,json={'success':reset_ok[0]})
            return httpx.Response(200,json={'choices':[{'message':{'content':'fixture'}}]})
        config=Config(adaptive_admission=False, retention='kv',cpu_kv_cache_gib=8,cache_ttl_seconds=1)
        with patch.dict('os.environ',{'BUDIAN_API_KEY':'fixture'}),patch('budian.gateway.runtime_pressure',return_value=False):
            app=create_app(config,'backend',httpx.MockTransport(handler),clock=lambda:now[0])
            async with app.router.lifespan_context(app),httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test',headers={'Authorization':'Bearer fixture','X-Budian-Session':'one'}) as client:
                await asyncio.sleep(1.1)  # The reserve probe opens admission.
                body={'messages':[{'role':'user','content':'fixture'}]}
                self.assertEqual((await client.post('/v1/chat/completions',json=body)).status_code,200)
                salt=json.loads(seen[-1].content)['cache_salt']
                now[0]=600
                reset_ok[0]=False
                self.assertEqual((await client.post('/v1/chat/completions',json=body)).status_code,503)
                reset_ok[0]=True
                self.assertEqual((await client.post('/v1/chat/completions',json=body)).status_code,200)
                self.assertEqual(json.loads(seen[-1].content)['cache_salt'],salt)
                resets=[r for r in seen if r.url.path=='/reset_prefix_cache']
                self.assertTrue(all('reset_external' not in r.url.params for r in resets))
                now[0]=1800
                reset_ok[0]=False
                self.assertEqual((await client.post('/v1/chat/completions',json=body)).status_code,503)
                reset_ok[0]=True
                self.assertEqual((await client.post('/v1/chat/completions',json=body)).status_code,200)
                self.assertNotEqual(json.loads(seen[-1].content)['cache_salt'],salt)
                self.assertTrue(any(r.url.params.get('reset_external')=='true' for r in seen))

    async def test_active_request_is_drained_before_gpu_reset(self):
        import asyncio
        import httpx
        from budian.gateway import create_app
        entered, finish = asyncio.Event(), asyncio.Event()
        now=[0.]
        resets=[]
        async def handler(request):
            if request.url.path=='/reset_prefix_cache':
                resets.append(request)
                return httpx.Response(200,json={'success':True})
            if request.url.path=='/v1/chat/completions' and json.loads(request.content)['messages'][-1]['content']=='hold':
                entered.set()
                await finish.wait()
            return httpx.Response(200,json={'choices':[]})
        config=Config(adaptive_admission=False, retention='kv',cpu_kv_cache_gib=8,cache_ttl_seconds=1)
        with patch.dict('os.environ',{'BUDIAN_API_KEY':'fixture'}),patch('budian.gateway.runtime_pressure',return_value=False):
            app=create_app(config,'backend',httpx.MockTransport(handler),clock=lambda:now[0])
            async with app.router.lifespan_context(app),httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test',headers={'Authorization':'Bearer fixture'}) as client:
                await asyncio.sleep(1.1)
                body={'messages':[{'role':'user','content':'hold'}]}
                task=asyncio.create_task(client.post('/v1/chat/completions',json=body))
                try:
                    await asyncio.wait_for(entered.wait(),2)
                    now[0]=600
                    blocked=await client.post('/v1/chat/completions',json={'messages':[{'role':'user','content':'next'}]})
                    self.assertEqual(blocked.status_code,429)
                    self.assertEqual(resets,[])
                finally:
                    finish.set()
                    await task
                result=await client.post('/v1/chat/completions',json={'messages':[{'role':'user','content':'next'}]})
                self.assertEqual(result.status_code,200)
                self.assertEqual(len(resets),1)
