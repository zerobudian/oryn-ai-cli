"""Real MLX CPU + random tiny Llama API smoke; never Metal/private-model evidence."""
from pathlib import Path
import argparse
import asyncio
from dataclasses import asdict
import json
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


async def validate():
    import importlib.metadata
    import httpx
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from mlx.utils import tree_flatten
    from mlx_lm.models.llama import Model, ModelArgs
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from budian.config import Config
    from budian.mlx_backend import Engine, create_app
    checks = []
    with tempfile.TemporaryDirectory(prefix='oryn-mlx-cpu-') as directory:
        root = Path(directory)
        args = ModelArgs(model_type='llama', hidden_size=16, num_hidden_layers=1,
                         intermediate_size=32, num_attention_heads=2,
                         num_key_value_heads=2, vocab_size=32, rms_norm_eps=1e-5)
        source = asdict(args)
        source['max_position_embeddings'] = 128
        (root/'config.json').write_text(json.dumps(source))
        mx.random.seed(1)
        model = Model(args)
        mx.save_safetensors(str(root/'model.safetensors'), dict(tree_flatten(model.parameters())))
        del model
        vocab = {'[UNK]':0,'[BOS]':1,'[EOS]':2,'hello':3,'world':4}
        vocab.update({f't{i}':i for i in range(5,32)})
        raw = Tokenizer(models.WordLevel(vocab=vocab, unk_token='[UNK]'))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token='[UNK]', bos_token='[BOS]', eos_token='[EOS]')
        tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }} {% endfor %}"
        tokenizer.save_pretrained(root)
        config = Config(inference_backend='mlx', max_num_seqs=1, activation_dtype='auto',
                        enable_auto_tool_choice=False, max_model_len=64, max_output_tokens=4,
                        host_ram_reserve_gib=0)
        config.repository.path = str(root)
        # Explicit CPU harness bypasses Apple platform preflight only. Production
        # does not fall back to this CPU engine on a missing Metal device.
        engine = Engine(config, {'memory_limit_bytes':1 << 30,'allocator_cache_limit_bytes':1 << 20})
        app = create_app(config, 'synthetic-cpu-key', engine)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://local',
                                         headers={'Authorization':'Bearer synthetic-cpu-key'}) as client:
                response = await client.post('/v1/chat/completions', json={'messages':[{'role':'user','content':'hello world'}],
                                              'max_tokens':4,'temperature':0})
                assert response.status_code == 200, response.text
                first = response.json()
                assert first['usage']['prompt_tokens'] == 2 and 1 <= first['usage']['completion_tokens'] <= 4
                checks.append('real local tiny-weight load, tokenizer, generation and usage')
                response = await client.post('/v1/chat/completions', json={'messages':[{'role':'user','content':'hello world'}],
                                              'max_tokens':4,'temperature':0,'stream':True,'stream_options':{'include_usage':True}})
                assert response.status_code == 200 and 'data: [DONE]' in response.text, response.text
                parts = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: {')]
                text = ''.join(p['choices'][0]['delta'].get('content','') for p in parts if p['choices'])
                assert text == first['choices'][0]['message']['content']
                assert parts[-1]['usage'] == first['usage']
                checks.append('stream/nonstream greedy content and token counts agree')
                response = await client.post('/v1/completions', json={'prompt':'hello '*63,'max_tokens':4})
                assert response.status_code == 400, response.text
                checks.append('actual tokenizer context overflow is rejected')
                response = await client.post('/v1/completions', json={'prompt':'hello','max_tokens':4})
                assert response.status_code == 200, response.text
                checks.append('engine remains usable after rejected context')
                assert engine.job is None and not engine.guard.locked()
                assert not (root/'requests.jsonl').exists()
                checks.append('job cleanup and no request-log file')
    return {'status':'passed','checks':checks,
            'packages':{name:importlib.metadata.version(name) for name in ('mlx','mlx-lm','transformers','psutil')},
            'real_forward':True,'device':'CPU','metal_execution':False,'private_model_execution':False,
            'scope':'random tiny Llama checkpoint and synthetic tokenizer, direct real MLX CPU generation; no model quality, Apple Metal, CUDA, NVFP4, MTP, vision, throughput or 128K validation'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    report = asyncio.run(validate())
    output = Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
