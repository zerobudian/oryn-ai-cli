"""Native vLLM MTP/AV configuration, without replacing its verifier or kernels."""
import ast
import importlib.metadata
import importlib.util
import os
from pathlib import Path


def _hybrid_attention(config):
    """Best-effort layer-type probe for the explicit override path."""
    try:
        from .model import json_object
        root = json_object(Path(config.repository.path, 'config.json').read_text())
    except (OSError, ValueError, TypeError):
        return False
    sources = [root]
    if isinstance(root.get('text_config'), dict):
        sources.append(root['text_config'])
    for source in sources:
        layer_types = source.get('layer_types')
        if isinstance(layer_types, list) and 'linear_attention' in layer_types:
            return True
    return False


def selection(config, environ=None):
    if config.mtp_enabled is not None:
        chosen = {'enabled': config.mtp_enabled, 'reason': 'explicit_override'}
        if config.mtp_enabled and config.mtp_adaptive_verification and _hybrid_attention(config):
            chosen['hybrid_attention'] = True
        return chosen
    from .backends import selected
    if selected(config) != 'vllm':
        return {'enabled': False, 'reason': 'backend_has_no_native_mtp'}
    env = os.environ if environ is None else environ
    if config.mtp_adaptive_verification and (config.enforce_eager or env.get('VLLM_USE_V2_MODEL_RUNNER', '1') != '1'):
        return {'enabled': False, 'reason': 'explicit_execution_override_incompatible_with_adaptive_mtp'}
    if not config.repository.path or not (Path(config.repository.path) / 'config.json').is_file():
        return {'enabled': False, 'reason': 'model_not_configured'}
    from .model import inspect_model
    try:
        report = inspect_model(config.repository.path, include_fingerprint=False)
    except (OSError, ValueError):
        return {'enabled': False, 'reason': 'model_metadata_unavailable'}
    if report['adapter_config'] is not None or report['unmerged_adapter_tensors']:
        return {'enabled': False, 'reason': 'merged_checkpoint_required'}
    text = report['text_config']
    family = report['model_type']
    if family not in ('qwen3_5', 'qwen3_5_text', 'qwen3_5_moe', 'qwen3_5_moe_text', 'qwen3_next'):
        return {'enabled': False, 'reason': 'model_family_not_audited_for_auto_mtp'}
    field = 'num_nextn_predict_layers' if family == 'qwen3_next' else 'mtp_num_hidden_layers'
    try:
        from .model import json_object
        root_config = json_object((Path(config.repository.path) / 'config.json').read_text())
    except (OSError, ValueError):
        return {'enabled': False, 'reason': 'model_metadata_unavailable'}
    layers = root_config.get(field)
    if layers is None:
        layers = text.get(field)
    if type(layers) is not int or not 1 <= layers <= 64:
        return {'enabled': False, 'reason': 'native_mtp_layer_count_not_declared'}
    prefixes = ['mtp.fc.', 'mtp.norm.', 'mtp.pre_fc_norm_hidden.', 'mtp.pre_fc_norm_embedding.']
    prefixes += [f'mtp.layers.{i}.{part}.' for i in range(layers) for part in ('self_attn', 'mlp')]
    weight_suffixes = ('.weight', '.qweight', '.weight_packed')
    if not all(any(name.startswith(prefix) and name.endswith(weight_suffixes)
                   for name in report['tensors']) for prefix in prefixes):
        return {'enabled': False, 'reason': 'native_mtp_weight_groups_missing'}
    if config.mtp_adaptive_verification and not installed_support():
        return {'enabled': False, 'reason': 'inspected_native_framework_support_unavailable'}
    if not installed_family_support(family):
        return {'enabled': False, 'reason': 'inspected_model_mtp_loader_unavailable'}
    # Hybrid models such as Qwen3.5 mix linear (GDN) and full attention. The
    # GDN backend rejects on-device adaptive-verification trimming, so the auto
    # plan keeps fixed-depth MTP for them.
    layer_types = text.get('layer_types')
    hybrid = isinstance(layer_types, list) and 'linear_attention' in layer_types
    return {'enabled': True, 'reason': 'declared_native_mtp_and_weight_groups',
            'layers': layers, 'hybrid_attention': hybrid,
            'evidence': 'structural_only_not_quality_or_speedup'}


def enabled(config):
    return selection(config)['enabled']


def plan(config, environ=None):
    config.validate()
    chosen = selection(config, environ)
    if not chosen['enabled']:
        result = {"speculative_config": None, "engine_options": {}, "environment": {}, "mode": "disabled"}
        if config.mtp_enabled is None:
            result['selection'] = chosen
        return result
    spec = {"method": "mtp", "num_speculative_tokens": config.mtp_draft_tokens}
    result = {"speculative_config": spec, "engine_options": {}, "environment": {}, "mode": "fixed"}
    if config.mtp_enabled is None:
        result['selection'] = chosen
    if not config.mtp_adaptive_verification:
        return result
    if chosen.get('hybrid_attention'):
        result['adaptive_disabled'] = 'hybrid_attention_backend'
        return result
    env = os.environ if environ is None else environ
    if env.get("VLLM_USE_V2_MODEL_RUNNER", "1") != "1":
        raise ValueError("adaptive MTP requires VLLM_USE_V2_MODEL_RUNNER=1; remove the override or disable adaptive verification")
    context = config.mtp_profile_context_len
    if context is None:
        inherited = env.get("VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN")
        try:
            context = int(inherited) if inherited is not None else min(8192, config.max_model_len)
        except (ValueError, TypeError):
            raise ValueError("adaptive MTP profile context must be an integer") from None
    if not 1 <= context <= config.max_model_len:
        raise ValueError("adaptive MTP profile context must fit max_model_len")
    spec["enable_adaptive_verification"] = True
    result.update(mode="adaptive", engine_options={"compilation_config": {"cudagraph_mode": "FULL_AND_PIECEWISE"}},
                  environment={"VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN": str(context)})
    if config.mtp_nonblocking_confidence_copy:
        result['environment']['ORYN_MTP_NONBLOCKING_D2H'] = '1'
    return result


def source_support(root):
    """Inspect source without importing CUDA. This is capability evidence, not a forward test."""
    root = Path(root)
    try:
        tree = ast.parse((root / "config/speculative.py").read_text())
        config = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SpeculativeConfig")
        has_flag = any(isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
                       and n.target.id == "enable_adaptive_verification" for n in config.body)
        speculator = (root / "v1/worker/gpu/spec_decode/speculator.py").read_text()
        return has_flag and "OnlineAcceptanceEstimator" in speculator and "self.use_acceptance_estimator = self.enable_adaptive_verification" in speculator and (
            root / "v1/worker/gpu/spec_decode/adaptive_verification.py").is_file()
    except (OSError, SyntaxError, StopIteration):
        return False


def source_family_support(root, family):
    """Check installed registry and loader definitions without executing vLLM."""
    names = {'qwen3_next': ('qwen3_next_mtp', 'Qwen3NextMTP'),
             'qwen3_5': ('qwen3_5_mtp', 'Qwen3_5MTP'),
             'qwen3_5_text': ('qwen3_5_mtp', 'Qwen3_5MTP'),
             'qwen3_5_moe': ('qwen3_5_mtp', 'Qwen3_5MoeMTP'),
             'qwen3_5_moe_text': ('qwen3_5_mtp', 'Qwen3_5MoeMTP')}
    if family not in names:
        return False
    module, classname = names[family]
    root = Path(root)
    try:
        registry = ast.parse((root / 'model_executor/models/registry.py').read_text())
        loader = ast.parse((root / f'model_executor/models/{module}.py').read_text())
        config = ast.parse((root / 'config/speculative.py').read_text())
        registration = any(isinstance(node, ast.Dict) and any(
            isinstance(key, ast.Constant) and key.value == classname and
            isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == 2 and
            all(isinstance(item, ast.Constant) for item in value.elts) and
            tuple(item.value for item in value.elts) == (module, classname)
            for key, value in zip(node.keys, node.values, strict=True))
            for node in ast.walk(registry))
        classes = {node.name for node in loader.body if isinstance(node, ast.ClassDef)}
        strings = {node.value for node in ast.walk(config) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        return registration and classname in classes and family in strings and classname in strings and 'mtp' in strings
    except (OSError, SyntaxError, ValueError):
        return False


def installed_family_support(family):
    roots = []
    try:
        roots.append(importlib.metadata.distribution('vllm').locate_file('vllm'))
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        spec = importlib.util.find_spec('vllm')
        if spec and spec.origin:
            roots.append(Path(spec.origin).parent)
    except (ValueError, ImportError, OSError):
        pass
    return any(source_family_support(root, family) for root in roots)


def installed_support():
    try:
        distribution = importlib.metadata.distribution("vllm")
    except importlib.metadata.PackageNotFoundError:
        return False
    if source_support(distribution.locate_file("vllm")):
        return True
    # PEP 660 editable installs may keep metadata in site-packages while the
    # actual package lives in a source checkout. Finding a top-level spec does
    # not execute vLLM's __init__ or import its CUDA dependencies.
    try:
        spec = importlib.util.find_spec("vllm")
        return bool(spec and spec.origin and source_support(Path(spec.origin).parent))
    except (ValueError, ImportError, OSError):
        return False
