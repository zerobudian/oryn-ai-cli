"""VLM protocol/state fixtures with real PIL input; no model or GPU claims."""
import json
import asyncio
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from budian.gateway import create_app as gateway
from budian.mlx_backend import create_app
from budian.mlx_vision import VisionEngine, ImageProcessorCompat, local_config
from test_apple import apple_config, hardware
from test_vision import image_url


class FixtureVision(VisionEngine):
    async def load(self):
        self.core=SimpleNamespace(synchronize=lambda:None,clear_cache=lambda:None,random=SimpleNamespace(seed=lambda value:None))
        self.model=SimpleNamespace(config=SimpleNamespace(model_type='fixture',image_token_index=5))
        self.processor=object()

    def _check_memory(self):pass


class VisionAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.config=apple_config(vision_enabled=True,max_model_len=32,max_output_tokens=4)
        self.engine=FixtureVision(self.config,{})
        self.calls=[]
        self.forward=[]
        self.prompts=[]
        self.pixel_orders=[]
        def prepare(processor,images,prompts,**kwargs):
            result={'input_ids':np.ones((1,5+len(images or [])*7),dtype=np.int32),
                    'attention_mask':np.ones((1,5+len(images or [])*7),dtype=np.int32),
                    'pixel_values':np.zeros((len(images),3,8,8)) if images else None,
                    'image_grid_thw':np.ones((len(images or []),3))}
            self.calls.append(result)
            return result
        self.prepare=prepare
        def template(processor,config,messages,**kwargs):
            self.prompts.append(messages)
            return 'payload-free fixture template'
        def generate(model,processor,prompt,**kwargs):
            self.forward.append(kwargs)
            self.pixel_orders.append([image.getpixel((0,0)) for image in kwargs.get('image') or []])
            self.assertIs(kwargs['input_ids'],self.calls[-1]['input_ids'])
            self.assertIs(kwargs['image_grid_thw'],self.calls[-1]['image_grid_thw'])
            for key in ('vision_cache','prompt_cache_state','apc_manager'):self.assertIsNone(kwargs[key])
            yield SimpleNamespace(text='synthetic vision result',finish_reason='stop',prompt_tokens=kwargs['input_ids'].shape[1],generation_tokens=1)
        modules={'mlx_vlm':SimpleNamespace(stream_generate=generate),
                 'mlx_vlm.prompt_utils':SimpleNamespace(apply_chat_template=template),
                 'mlx_vlm.utils':SimpleNamespace(prepare_inputs=prepare,should_add_special_tokens=lambda *args:False)}
        self.modules=modules
        self.patcher=patch.dict('sys.modules',modules);self.patcher.start()
        self.app=create_app(self.config,'backend-key',self.engine)
        self.context=self.app.router.lifespan_context(self.app);await self.context.__aenter__()
        self.client=httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),base_url='http://backend',
                                       headers={'Authorization':'Bearer backend-key'})

    async def asyncTearDown(self):
        await self.client.aclose();await self.context.__aexit__(None,None,None);self.patcher.stop()

    def body(self,urls=None):
        urls=urls if urls is not None else [image_url()]
        return {'messages':[{'role':'user','content':[{'type':'text','text':'describe'}]+[
            {'type':'image_url','image_url':{'url':url}} for url in urls]}], 'max_tokens':4}

    async def test_single_processor_result_is_used_for_actual_budget_and_forward(self):
        response=await self.client.post('/v1/chat/completions',json=self.body())
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()['usage']['prompt_tokens'],12)
        self.assertEqual(len(self.calls),1)
        self.assertEqual(len(self.forward),1)
        self.assertNotIn('data:image',json.dumps(self.prompts))
        self.assertEqual(self.prompts[0][0]['content'][1],{'type':'image'})
        self.assertEqual(self.forward[0]['prefill_step_size'],512)
        self.assertIsNone(self.engine.job)

    async def test_visual_context_overflow_fails_before_generation(self):
        self.config.max_model_len=15
        response=await self.client.post('/v1/chat/completions',json=self.body())
        self.assertEqual(response.status_code,400,response.text)
        self.assertEqual(len(self.calls),1)
        self.assertEqual(self.forward,[])

    async def test_historical_image_markers_keep_user_message_and_order(self):
        red,blue=image_url(color=(255,0,0)),image_url(color=(0,0,255))
        body=self.body([red])
        body['messages'] += [{'role':'assistant','content':'ack'}, self.body([blue,red])['messages'][0]]
        self.config.max_model_len=64
        with patch('budian.vision.decode_image',wraps=__import__('budian.vision',fromlist=['decode_image']).decode_image) as decode:
            response=await self.client.post('/v1/chat/completions',json=body)
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(decode.call_count,2)
        messages=self.prompts[0]
        self.assertEqual([m['role'] for m in messages],['user','assistant','user'])
        self.assertEqual(sum(p['type']=='image' for p in messages[0]['content']),1)
        self.assertEqual(sum(p['type']=='image' for p in messages[2]['content']),2)
        self.assertEqual(self.pixel_orders[0],[(255,0,0),(0,0,255),(255,0,0)])

    async def test_invalid_pixels_count_and_role_fail_without_forward(self):
        self.config.vision_max_image_pixels=4
        response=await self.client.post('/v1/chat/completions',json=self.body())
        self.assertEqual(response.status_code,413)
        self.config.vision_max_image_pixels=20_000_000
        body=self.body();body['messages'][0]['role']='assistant'
        response=await self.client.post('/v1/chat/completions',json=body)
        self.assertEqual(response.status_code,400)
        self.assertEqual(self.forward,[])

    async def test_processor_error_releases_images_and_engine(self):
        saved=[]
        def failed(processor,images,**kwargs):
            saved.extend(images)
            raise ValueError('synthetic processor failure')
        self.modules['mlx_vlm.utils'].prepare_inputs=failed
        response=await self.client.post('/v1/chat/completions',json=self.body())
        self.assertEqual(response.status_code,503)
        self.assertEqual(response.json()['error']['type'],'server_error')
        with self.assertRaises(ValueError):saved[0].getpixel((0,0))
        self.modules['mlx_vlm.utils'].prepare_inputs=self.prepare
        self.assertEqual((await self.client.post('/v1/chat/completions',json=self.body())).status_code,200)

    async def test_cancel_during_image_processing_holds_engine_until_image_cleanup(self):
        started,release=threading.Event(),threading.Event()
        saved=[]
        def held(processor,images,**kwargs):
            saved.extend(images);started.set();release.wait(3)
            return self.prepare(processor,images,**kwargs)
        self.modules['mlx_vlm.utils'].prepare_inputs=held
        task=asyncio.create_task(self.client.post('/v1/chat/completions',json=self.body()))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait,2))
            job=self.engine.job
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):await task
            self.assertTrue(job.stopped.is_set())
            self.assertEqual((await self.client.post('/v1/chat/completions',json=self.body())).status_code,429)
            release.set()
            await asyncio.wait_for(asyncio.wrap_future(job.future),2)
            self.assertEqual(self.forward,[])
            with self.assertRaises(ValueError):saved[0].getpixel((0,0))
            self.modules['mlx_vlm.utils'].prepare_inputs=self.prepare
            self.assertEqual((await self.client.post('/v1/chat/completions',json=self.body())).status_code,200)
        finally:
            release.set()
            if not task.done():task.cancel()

    async def test_simulated_processor_oom_releases_images_and_allows_retry(self):
        saved=[]
        def failed(processor,images,**kwargs):
            saved.extend(images);raise MemoryError('synthetic allocation failure')
        self.modules['mlx_vlm.utils'].prepare_inputs=failed
        response=await self.client.post('/v1/chat/completions',json=self.body())
        self.assertEqual(response.status_code,503)
        self.assertEqual(response.json()['error']['type'],'server_error')
        with self.assertRaises(ValueError):saved[0].getpixel((0,0))
        self.modules['mlx_vlm.utils'].prepare_inputs=self.prepare
        self.assertEqual((await self.client.post('/v1/chat/completions',json=self.body())).status_code,200)

    async def test_private_resets_require_auth_and_wait_for_active_engine(self):
        self.assertEqual((await self.client.post('/reset_mm_cache',headers={'Authorization':'bad'})).status_code,401)
        self.engine.guard.acquire()
        try:self.assertEqual((await self.client.post('/reset_encoder_cache')).status_code,409)
        finally:self.engine.guard.release()
        self.assertEqual((await self.client.post('/reset_encoder_cache')).json()['success'],True)

    async def test_shared_gateway_image_then_text_and_stream_keep_serving(self):
        async def proxy(request):
            result=await self.client.request(request.method,request.url.path,content=request.content,headers=dict(request.headers))
            return httpx.Response(result.status_code,headers=result.headers,content=result.content)
        with patch.dict('os.environ',{'BUDIAN_API_KEY':'public-key'}):
            app=gateway(self.config,'backend-key',transport=httpx.MockTransport(proxy))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://gateway',headers={'Authorization':'Bearer public-key'}) as client:
                for body in (self.body(),{'messages':[{'role':'user','content':'text'}],'max_tokens':4},
                             {**self.body(),'stream':True,'stream_options':{'include_usage':True}}):
                    response=await client.post('/v1/chat/completions',json=body)
                    self.assertEqual(response.status_code,200,response.text)
                    if body.get('stream'):self.assertIn('data: [DONE]',response.text)


class VisionContractTests(unittest.TestCase):
    def test_text_options_only_filtered_when_image_processor_declares_typed_kwargs(self):
        class Processor:
            valid_kwargs=SimpleNamespace(__annotations__={'size':object})
            def __call__(self,**kwargs):return kwargs
        result=ImageProcessorCompat(Processor())(padding=True,size=8)
        self.assertEqual(result,{'size':8})
        Processor.valid_kwargs.__annotations__['padding']=bool
        self.assertEqual(ImageProcessorCompat(Processor())(padding=True),{'padding':True})

    def test_custom_checkpoint_python_is_rejected_without_execution(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'config.json').write_text(json.dumps({'model_file':'evil.py','vision_config':{'x':1}}))
            (root/'evil.py').write_text('raise AssertionError("must not execute")')
            with self.assertRaisesRegex(ValueError,'model_file'):local_config(root)

    def test_apple_vision_preflight_requires_actual_vlm_dependencies_and_declaration(self):
        from budian.apple import preflight
        from test_core import fixture
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);fixture(root)
            source=json.loads((root/'config.json').read_text());source['vision_config']={'hidden_size':16}
            (root/'config.json').write_text(json.dumps(source))
            config=apple_config(vision_enabled=True);config.repository.path=directory
            data=hardware();data['packages'].update({'mlx-vlm':'0.7.12','Pillow':'fixture'})
            data['metal']['vision_supported']=True
            self.assertTrue(preflight(config,hardware=data)['ready'])
            source['model_file']='custom.py';(root/'config.json').write_text(json.dumps(source))
            self.assertFalse(preflight(config,hardware=data)['ready'])
