import json
import unittest
from unittest.mock import patch
from budian.config import Config
from budian.host_kv import plan, gpu_utilization, runtime_pressure, GIB
from budian.optimization import resolve
from budian.runtime import command
from test_optimization import gpu


class HostKVTests(unittest.TestCase):
    def test_native_pool_is_bounded_by_ram_cgroup_and_shm(self):
        config = Config(retention='kv', cpu_kv_cache_gib=None)
        memory = {'total_bytes': 100*GIB, 'available_bytes': 90*GIB, 'shm_free_bytes': 80*GIB}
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
        with self.assertRaises(ValueError): Config(cpu_kv_cache_gib=None).validate()
        self.assertFalse(plan(Config())['enabled'])
        memory = {'total_bytes': 100*GIB, 'available_bytes': 90*GIB, 'shm_free_bytes': 80*GIB}
        with self.assertRaises(ValueError): plan(Config(retention='kv', cpu_kv_cache_gib=60), memory)

    def test_gpu_startup_cap_and_actual_connector_argv(self):
        config = Config(retention='kv', cpu_kv_cache_gib=8, gpu_memory_utilization=.99)
        devices = [gpu(0,'12.0',32768)]
        self.assertEqual(gpu_utilization(config, devices), .9)
        devices[0]['free_mib']=4096
        self.assertEqual(gpu_utilization(config, devices), 2048/32768)
        devices[0]['free_mib']=1024
        with self.assertRaises(ValueError): gpu_utilization(config, devices)
        memory = {'total_bytes': 100*GIB, 'available_bytes': 90*GIB, 'shm_free_bytes': 80*GIB}
        execution = resolve(config, {'gpus':[gpu(0,'12.0',32768)]})
        with patch('budian.host_kv.memory_snapshot', return_value=memory): cmd=command(config, {}, execution)
        self.assertEqual(json.loads(cmd[cmd.index('--kv-transfer-config')+1])['kv_connector_extra_config']['cpu_bytes_to_use'], 8*GIB)
        self.assertEqual(cmd[cmd.index('--gpu-memory-utilization')+1], '0.9')

    def test_runtime_pressure_and_blackwell_default(self):
        config=Config(retention='kv', cpu_kv_cache_gib=8)
        memory={'total_bytes':100*GIB,'available_bytes':50*GIB,'shm_free_bytes':80*GIB}
        with patch('budian.host_kv.memory_snapshot',return_value=memory), patch.dict('os.environ',{},clear=True), patch('budian.host_kv.subprocess.run') as run:
            run.return_value.stdout='0, GPU-test-0, 32768, 4096\n'
            self.assertFalse(runtime_pressure(config))
            run.return_value.stdout='0, GPU-test-0, 32768, 2000\n'
            self.assertTrue(runtime_pressure(config))
        self.assertEqual(resolve(Config(), {'gpus':[gpu(0,'8.9')]})['profile'],'portable')
        self.assertEqual(resolve(Config(), {'gpus':[gpu(0,'12.0')]})['profile'],'blackwell_sm120')


class HostKVGatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_pressure_closes_admission_and_clears_external_connector(self):
        import asyncio
        import httpx
        from budian.gateway import create_app
        seen=[]
        async def handler(request):
            seen.append(request)
            return httpx.Response(200,json={'success':True})
        config=Config(retention='kv',cpu_kv_cache_gib=8,cache_ttl_seconds=1)
        with patch.dict('os.environ',{'BUDIAN_API_KEY':'fixture'}), patch('budian.gateway.runtime_pressure',return_value=True):
            app=create_app(config,'backend',httpx.MockTransport(handler))
            async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test',headers={'Authorization':'Bearer fixture'}) as client:
                response=await client.post('/v1/chat/completions',json={'messages':[{'role':'user','content':'fixture'}]})
                self.assertEqual(response.status_code,429)
                await asyncio.sleep(1.2)
                self.assertTrue(any(r.url.path=='/reset_prefix_cache' and r.url.params.get('reset_external')=='true' for r in seen))
