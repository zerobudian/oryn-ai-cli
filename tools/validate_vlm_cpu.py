"""Actual random tiny MLX-VLM CPU image forward. No Metal/Oryn quality evidence."""
from pathlib import Path
import argparse
import asyncio
import base64
from dataclasses import asdict
from contextlib import AsyncExitStack
import io
import json
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


async def validate():
    import importlib.metadata
    import httpx
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from mlx.utils import tree_flatten
    from mlx_vlm.models.llava import Model,ModelConfig
    from mlx_vlm.models.llava.config import TextConfig,VisionConfig
    from transformers import CLIPImageProcessorPil,LlavaProcessor,PreTrainedTokenizerFast
    from tokenizers import Tokenizer,models,pre_tokenizers
    from PIL import Image
    from budian.config import Config
    from budian.mlx_backend import create_app
    from budian.mlx_vision import VisionEngine
    from budian.mlx_vision import probe
    checks=[]
    with tempfile.TemporaryDirectory(prefix='oryn-vlm-cpu-') as directory:
        root=Path(directory)
        text=TextConfig(model_type='llama',hidden_size=16,num_hidden_layers=1,intermediate_size=32,
                        num_attention_heads=2,num_key_value_heads=2,vocab_size=32,max_position_embeddings=128)
        vision=VisionConfig(model_type='clip_vision_model',num_hidden_layers=1,hidden_size=16,
                            intermediate_size=32,num_attention_heads=2,image_size=8,patch_size=4,projection_dim=16)
        model_config=ModelConfig(text_config=text,vision_config=vision,model_type='llava',
                                 image_token_index=5,vision_feature_layer=-1,vocab_size=32,eos_token_id=[2])
        (root/'config.json').write_text(json.dumps(asdict(model_config)))
        mx.random.seed(1)
        model=Model(model_config)
        mx.save_safetensors(str(root/'model.safetensors'),dict(tree_flatten(model.parameters())))
        del model
        vocab={'[UNK]':0,'[BOS]':1,'[EOS]':2,'hello':3,'world':4,'<image>':5}
        vocab.update({f't{i}':i for i in range(6,32)})
        raw=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]'));raw.pre_tokenizer=pre_tokenizers.Whitespace()
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token='[UNK]',bos_token='[BOS]',eos_token='[EOS]',pad_token='[EOS]',
                                          additional_special_tokens=['<image>'])
        template="{% for message in messages %}{% if message['content'] is string %}{{ message['content'] }} {% else %}{% for part in message['content'] %}{% if part['type']=='image' %}<image> {% else %}{{ part['text'] }} {% endif %}{% endfor %}{% endif %}{% endfor %}"
        processor=LlavaProcessor(image_processor=CLIPImageProcessorPil(size={'shortest_edge':8},crop_size={'height':8,'width':8}),
                                 tokenizer=tokenizer,patch_size=4,vision_feature_select_strategy='default',
                                 num_additional_image_tokens=1,chat_template=template)
        processor.save_pretrained(root)
        contract=probe(str(root))
        assert contract['api_supported'] and contract['model_supported'] and contract['vision_supported']
        checks.append('actual installed VLM API and built-in model/template probe')
        config=Config(inference_backend='mlx',max_num_seqs=1,activation_dtype='auto',enable_auto_tool_choice=False,
                       vision_enabled=True,max_model_len=64,max_output_tokens=4,host_ram_reserve_gib=0)
        config.repository.path=str(root)
        engine=VisionEngine(config,{'memory_limit_bytes':1 << 30,'allocator_cache_limit_bytes':1 << 20})
        app=create_app(config,'synthetic-key',engine)
        buffer=io.BytesIO();Image.new('RGB',(8,8),(230,25,60)).save(buffer,format='PNG')
        url='data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()
        body={'messages':[{'role':'user','content':[{'type':'text','text':'hello world'}, {'type':'image_url','image_url':{'url':url}}]}],
              'temperature':0,'max_tokens':4}
        async with app.router.lifespan_context(app):
            assert engine.vision_modules
            checks.append('strict local VLM weight/processor load with populated real vision modules')
            calls={'vision':0,'prepare':0}
            original=type(engine.model.vision_tower).__call__
            def forward(self,*args,**kwargs):
                calls['vision']+=1
                return original(self,*args,**kwargs)
            import mlx_vlm.utils as utils
            import importlib
            dispatch=importlib.import_module('mlx_vlm.generate.dispatch')
            prepare=utils.prepare_inputs
            def process(*args,**kwargs):
                calls['prepare']+=1
                return prepare(*args,**kwargs)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://local',
                                         headers={'Authorization':'Bearer synthetic-key'}) as client, \
                        AsyncExitStack() as patches:
                patches.enter_context(patch.object(type(engine.model.vision_tower),'__call__',forward))
                patches.enter_context(patch.object(utils,'prepare_inputs',process))
                patches.enter_context(patch.object(dispatch,'prepare_inputs',process))
                response=await client.post('/v1/chat/completions',json=body)
                assert response.status_code==200,response.text
                first=response.json()
                assert first['usage']['prompt_tokens']>2 and 0<first['usage']['completion_tokens']<=4
                assert calls=={'vision':1,'prepare':1},calls
                checks.append('real image encoder/projector+decoder CPU forward; one processor and one vision forward per request')
                response=await client.post('/v1/chat/completions',json={**body,'stream':True,'stream_options':{'include_usage':True}})
                assert response.status_code==200 and 'data: [DONE]' in response.text,response.text
                packets=[json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: {')]
                out=''.join(p['choices'][0]['delta'].get('content','') for p in packets if p['choices'])
                assert out==first['choices'][0]['message']['content'] and packets[-1]['usage']==first['usage']
                assert calls=={'vision':2,'prepare':2},calls
                checks.append('stream/nonstream content and visual-token usage agree; no cross-request feature cache')
                before=calls['vision']
                response=await client.post('/v1/chat/completions',json={'messages':[{'role':'user','content':'hello world'}],
                                                                      'max_tokens':4,'temperature':0})
                assert response.status_code==200 and calls['vision']==before,response.text
                checks.append('text-only request on a loaded VLM skips the image encoder')
                multi={'messages':body['messages']+[{'role':'assistant','content':'world'},body['messages'][0]],
                       'max_tokens':4,'temperature':0}
                before=calls['prepare']
                response=await client.post('/v1/chat/completions',json=multi)
                assert response.status_code==200 and calls['prepare']==before+1,response.text
                assert response.json()['usage']['prompt_tokens']>first['usage']['prompt_tokens']
                checks.append('historical multi-image dialog is processed once and includes both image-token spans')
                before=calls['vision']
                config.max_model_len=first['usage']['prompt_tokens']+3
                response=await client.post('/v1/chat/completions',json=body)
                assert response.status_code==400 and calls['vision']==before,response.text
                checks.append('expanded visual+text token budget fails before image encoder execution')
                config.max_model_len=64
                for path in ('/reset_mm_cache','/reset_encoder_cache'):
                    assert (await client.post(path)).status_code==200
                assert engine.job is None and not engine.guard.locked()
                checks.append('private image cleanup endpoints and engine release')
    return {'status':'passed','checks':checks,'device':'CPU','real_vision_forward':True,'metal_execution':False,
            'packages':{name:importlib.metadata.version(name) for name in ('mlx','mlx-vlm','transformers','Pillow')},
            'scope':'random tiny Llava, synthetic tokenizer/processor and generated RGB image; no Oryn, Qwen, CUDA/Metal, NVFP4, quality, long-context or speedup certification'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);args=parser.parse_args()
    result=asyncio.run(validate());output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
