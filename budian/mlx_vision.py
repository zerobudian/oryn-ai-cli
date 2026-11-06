"""MLX-VLM adapter: local images, single preprocessing pass, request-local state."""
import inspect
from pathlib import Path

from .mlx_backend import Engine, RequestError, CancelledGeneration
from .model import json_object
from .vision import ImageBatch


class ImageProcessorCompat:
    """Keep tokenizer-only options out of strict HF image-processor kwargs."""
    TEXT_OPTIONS = {'padding', 'padding_side', 'truncation', 'max_length', 'add_special_tokens', 'pad_to_multiple_of'}

    def __init__(self, processor):
        self.processor = processor

    def __getattr__(self, name):
        return getattr(self.processor, name)

    def __call__(self, *args, **kwargs):
        declared = getattr(getattr(self.processor, 'valid_kwargs', None), '__annotations__', None)
        if declared:
            kwargs = {name: value for name, value in kwargs.items()
                      if name not in self.TEXT_OPTIONS or name in declared}
        return self.processor(*args, **kwargs)


def local_config(root):
    config = json_object((root / 'config.json').read_text())
    # MLX-VLM's model_file path executes Python even with trust_remote_code=False.
    if config.get('model_file'):
        raise ValueError('checkpoint-defined Python model_file is disabled')
    if not isinstance(config.get('vision_config'), dict) or not config['vision_config']:
        raise ValueError('checkpoint must declare its actual vision_config')
    return config


def vision_contract(model):
    from mlx.utils import tree_flatten
    modules = []
    for _, module in model.named_modules():
        namespace = type(module).__module__
        if namespace.startswith('mlx_vlm.models.') and '.vision' in namespace:
            parameters = tree_flatten(module.parameters())
            if parameters:
                modules.append({'type': namespace + '.' + type(module).__name__,
                                'parameter_elements': sum(int(value.size) for _, value in parameters)})
    if not modules or not callable(getattr(model, 'get_input_embeddings', None)):
        raise ValueError('loaded MLX-VLM model did not establish a populated built-in vision component')
    return modules


class VisionEngine(Engine):
    def _load(self):
        import mlx.core as mx
        from mlx_vlm import load as load_model
        from mlx_vlm.prompt_utils import MODEL_CONFIG
        root = Path(self.config.repository.path).resolve(strict=True)
        local_config(root)
        self.core = mx
        self._configure_memory(root)
        self.model, self.processor = load_model(str(root), lazy=False, strict=True,
                                                trust_remote_code=False, local_files_only=True)
        if self.model.config.model_type not in MODEL_CONFIG:
            raise ValueError('vision model has no inspected multimodal chat-template contract')
        self.vision_modules = vision_contract(self.model)
        image_processor = getattr(self.processor, 'image_processor', None)
        if getattr(getattr(image_processor, 'valid_kwargs', None), '__annotations__', None):
            self.processor.image_processor = ImageProcessorCompat(image_processor)
        self.tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor

    def _responses(self, body, maximum, job):
        from mlx_vlm import stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import prepare_inputs, should_add_special_tokens
        self._check_memory()
        batch, prepared = ImageBatch(self.config), {}
        try:
            if job.stopped.is_set():
                raise CancelledGeneration()
            messages = body.get('messages', [{'role': 'user', 'content': body.get('prompt', '')}])
            for message in messages:
                content = message.get('content')
                if isinstance(content, list):
                    for part in content:
                        if job.stopped.is_set():
                            raise CancelledGeneration()
                        if part.get('type') == 'image_url':
                            batch.add(part['image_url']['url'])
            # Use payload-free markers. Never send data URLs into the text template.
            clean_messages = []
            for message in messages:
                clean = dict(message)
                if isinstance(message.get('content'), list):
                    clean['content'] = [({'type': 'image'} if p['type'] == 'image_url' else {'type': 'text', 'text': p['text']})
                                        for p in message['content']]
                clean_messages.append(clean)
            prompt = apply_chat_template(self.processor, self.model.config, clean_messages,
                                         num_images=len(batch.images), add_generation_prompt=True)
            if not isinstance(prompt, str):
                raise RequestError('this vision model requires an unsupported non-string prompt contract')
            prepared = prepare_inputs(self.processor, images=batch.images or None, prompts=prompt,
                                      image_token_index=getattr(self.model.config, 'image_token_index', None),
                                      add_special_tokens=should_add_special_tokens(self.model.config.model_type, self.processor))
            ids = prepared.get('input_ids')
            if ids is None or ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1]:
                raise RequestError('vision processor did not return a single tokenized prompt')
            if ids.shape[1] + maximum > self.config.max_model_len:
                raise RequestError('visual tokens plus text and output exceed the configured context length')
            pixels = prepared.get('pixel_values')
            if batch.images and pixels is None:
                raise RequestError('vision processor did not return image tensors')
            self._check_memory()
            if job.stopped.is_set():
                raise CancelledGeneration()
            if body.get('seed') is not None:
                self.core.random.seed(body['seed'])
            # Caller-prepared input_ids bypass MLX-VLM's second processor call.
            # All grid/position metadata remains attached; do not infer layouts.
            extras = {name: value for name, value in prepared.items()
                      if name not in {'input_ids', 'pixel_values', 'attention_mask'}}
            reserved = {'vision_cache', 'prompt_cache_state', 'apc_manager', 'prompt_cache', 'mask',
                        'max_tokens', 'temperature', 'top_p', 'prefill_step_size', 'seed', 'image', 'prompt'}
            if extras.keys() & reserved:
                raise RequestError('unsupported processor state or generation override')
            yield from stream_generate(self.model, self.processor, prompt, image=batch.images or None,
                                       input_ids=ids, pixel_values=pixels, mask=prepared.get('attention_mask'),
                                       max_tokens=maximum, temperature=body.get('temperature', self.config.temperature),
                                       top_p=body.get('top_p', self.config.top_p),
                                       prefill_step_size=self.config.mlx_prefill_step_size,
                                       vision_cache=None, prompt_cache_state=None, apc_manager=None,
                                       **extras)
        finally:
            prepared.clear()
            batch.close()


def probe(model_path=''):
    import importlib.metadata
    import mlx.core as mx
    from mlx_vlm import load as load_model, stream_generate
    from mlx_vlm.utils import get_model_and_args, prepare_inputs
    from mlx_vlm.prompt_utils import MODEL_CONFIG, apply_chat_template
    available = bool(mx.metal.is_available())
    device = mx.device_info() if available else {}
    if available:
        import psutil
        device['memory_available'] = int(psutil.virtual_memory().available)
    supported = False
    if model_path:
        config = local_config(Path(model_path).resolve(strict=True))
        module, model_type = get_model_and_args(config)  # no checkpoint Python path
        supported = callable(getattr(module, 'Model', None)) and model_type in MODEL_CONFIG
    from mlx_vlm.generate.dispatch import _prepare_generation_inputs
    bypass = 'input_ids' in inspect.getsource(_prepare_generation_inputs)
    api = ('strict' in inspect.signature(load_model).parameters and
           'image' in inspect.signature(stream_generate).parameters and
           'images' in inspect.signature(prepare_inputs).parameters and
           'num_images' in inspect.signature(apply_chat_template).parameters and bypass and
           importlib.metadata.version('mlx-vlm') == '0.7.12')
    return {'available': available, 'device': device, 'api_supported': api,
            'model_supported': supported, 'vision_supported': supported,
            'backend': 'mlx-vlm', 'persistent_vision_cache': False}
