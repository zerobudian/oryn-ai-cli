"""Native vLLM MTP/AV configuration, without replacing its verifier or kernels."""
import ast
import importlib.metadata
import importlib.util
import os
from pathlib import Path

# Checkpoint families that declare native MTP layers Oryn may mount in auto mode.
NATIVE_MTP_FAMILIES = ('qwen3_5', 'qwen3_5_text', 'qwen3_5_moe', 'qwen3_5_moe_text',
                       'qwen3_next', 'qwen4_moe', 'qwen4_moe_text')
# Qwen4 ships as the ``vllm/models/qwen4_exp`` package with the ``Qwen4ExpMTP``
# drafter (vLLM main 937ab38+), not as ``model_executor/models/qwen4_moe.py``.
QWEN4_FAMILIES = ('qwen4_moe', 'qwen4_moe_text')
# Qwen4/QSA adaptive verification is documented as applicable to MTP but the
# QSA combination is pending real-engine verification; keep it off by default.
QWEN4_ADAPTIVE_REASON = 'qsa_pending_verification'
# The old snapshot already ships the experimental ``qwen4_exp`` package and the
# ``Qwen4ExpMTP`` drafter, but it cannot load Qwen4-35B-A3B: it lacks the
# ``Qwen4MoeForConditionalGeneration`` architecture alias and the ``qwen4_moe``
# config adapter.  A package directory alone is therefore a false positive.
_QWEN4_REQUIRED_ALIASES = ('Qwen4MoeForConditionalGeneration',)
_QWEN4_MODULE_MARKER = 'qwen4_exp'

# family -> (loader module hint, drafter class).  The installed module string is
# read from the registry AST; the hint is only the last-resort relative module
# name and never proves support by itself.
_MTP_LOADERS = {
    'qwen3_next': ('qwen3_next_mtp', 'Qwen3NextMTP'),
    'qwen3_5': ('qwen3_5_mtp', 'Qwen3_5MTP'),
    'qwen3_5_text': ('qwen3_5_mtp', 'Qwen3_5MTP'),
    'qwen3_5_moe': ('qwen3_5_mtp', 'Qwen3_5MoeMTP'),
    'qwen3_5_moe_text': ('qwen3_5_mtp', 'Qwen3_5MoeMTP'),
    'qwen4_moe': ('qwen4_exp', 'Qwen4ExpMTP'),
    'qwen4_moe_text': ('qwen4_exp', 'Qwen4ExpMTP'),
}
# vLLM rewrites ``qwen4_moe`` checkpoints to the ``qwen4_exp`` config family
# before the speculative config is normalized, so the loader strings differ.
_MTP_REGISTRY_FAMILY_NAMES = {
    'qwen4_moe': ('qwen4_exp',),
    'qwen4_moe_text': ('qwen4_exp_text', 'qwen4_exp'),
}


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


def _declared_mtp_layers(root_config, text, family):
    """Declared MTP layer count; never inferred from tensor names or sizes."""
    field = 'num_nextn_predict_layers' if family == 'qwen3_next' else 'mtp_num_hidden_layers'
    layers = root_config.get(field)
    if layers is None:
        layers = text.get(field)
    if layers is None and field == 'mtp_num_hidden_layers':
        # vLLM reads ``text_config.mtp.num_hidden_layers`` as the nested
        # declaration fallback; accept it without inventing a value.
        for source in (text.get('mtp'), root_config.get('mtp')):
            if isinstance(source, dict) and source.get('num_hidden_layers') is not None:
                layers = source['num_hidden_layers']
                break
    return layers


def _configured_family(config):
    """Checkpoint family from config.json only; ``None`` when unavailable."""
    try:
        from .model import json_object
        root = json_object(Path(config.repository.path, 'config.json').read_text())
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(root, dict):
        return None
    text = root.get('text_config')
    text = text if isinstance(text, dict) else root
    return root.get('model_type') or text.get('model_type')


def _profile_speculative_defaults(config, family):
    """Upstream serving defaults for the family, if a declared profile exists."""
    from . import model_profile
    profile = model_profile.for_model_type(family)
    if profile is None and config.repository.repo_id:
        profile = model_profile.for_repo_id(config.repository.repo_id)
    engine = getattr(profile, 'engine', None)
    value = getattr(engine, 'speculative', None)
    return dict(value) if isinstance(value, dict) else {}


def selection(config, environ=None):
    if config.mtp_enabled is not None:
        chosen = {'enabled': config.mtp_enabled, 'reason': 'explicit_override'}
        if config.mtp_enabled and config.mtp_adaptive_verification and _hybrid_attention(config):
            chosen['hybrid_attention'] = True
        return chosen
    from .backends import selected
    if selected(config) != 'vllm':
        return {'enabled': False, 'reason': 'backend_has_no_native_mtp'}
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
    if family not in NATIVE_MTP_FAMILIES:
        return {'enabled': False, 'reason': 'model_family_not_audited_for_auto_mtp'}
    qwen4 = family in QWEN4_FAMILIES
    env = os.environ if environ is None else environ
    # Upstream removed Model Runner V1: V2 is now the only runner, so the old
    # env variable no longer gates support.  Only an explicit "0" (which the new
    # engine rejects as removed) is honored as an execution override.  Qwen4
    # keeps fixed-depth MTP regardless (its adaptive plan is guarded in
    # ``plan``), so an eager override does not disable MTP there.
    execution_override = config.enforce_eager or env.get('VLLM_USE_V2_MODEL_RUNNER') == '0'
    if config.mtp_adaptive_verification and not qwen4 and execution_override:
        return {'enabled': False, 'reason': 'explicit_execution_override_incompatible_with_adaptive_mtp'}
    try:
        from .model import json_object
        root_config = json_object((Path(config.repository.path) / 'config.json').read_text())
    except (OSError, ValueError):
        return {'enabled': False, 'reason': 'model_metadata_unavailable'}
    layers = _declared_mtp_layers(root_config, text, family)
    if type(layers) is not int or not 1 <= layers <= 64:
        return {'enabled': False, 'reason': 'native_mtp_layer_count_not_declared'}
    prefixes = ['mtp.fc.', 'mtp.norm.', 'mtp.pre_fc_norm_hidden.', 'mtp.pre_fc_norm_embedding.']
    prefixes += [f'mtp.layers.{i}.{part}.' for i in range(layers) for part in ('self_attn', 'mlp')]
    weight_suffixes = ('.weight', '.qweight', '.weight_packed')
    if not all(any(name.startswith(prefix) and name.endswith(weight_suffixes)
                   for name in report['tensors']) for prefix in prefixes):
        return {'enabled': False, 'reason': 'native_mtp_weight_groups_missing'}
    # The adaptive-verification framework probe only gates families whose
    # default plan actually enables adaptive verification.  Qwen4 defaults to
    # fixed-depth MTP, so a missing framework must not hide working MTP.
    if config.mtp_adaptive_verification and not qwen4 and not installed_support():
        return {'enabled': False, 'reason': 'inspected_native_framework_support_unavailable'}
    if not installed_family_support(family):
        return {'enabled': False, 'reason': 'inspected_model_mtp_loader_unavailable'}
    # Hybrid models such as Qwen3.5/Qwen4 mix linear (GDN) and full attention.
    # The GDN backend rejects on-device adaptive-verification trimming, so the
    # auto plan keeps fixed-depth MTP for them.
    layer_types = text.get('layer_types')
    hybrid = isinstance(layer_types, list) and 'linear_attention' in layer_types
    return {'enabled': True, 'reason': 'declared_native_mtp_and_weight_groups',
            'family': family, 'layers': layers, 'hybrid_attention': hybrid,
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
    family = chosen.get('family') or _configured_family(config)
    qwen4 = family in QWEN4_FAMILIES
    defaults = _profile_speculative_defaults(config, family) if qwen4 else {}
    # ``None`` keeps the model profile's declared upstream default; only the
    # target Qwen4 recipe declares 3 draft tokens, everything else stays at 1.
    tokens = getattr(config, 'mtp_draft_tokens', None)
    if tokens is None:
        tokens = defaults.get('num_speculative_tokens')
    if tokens is None:
        tokens = 1
    spec = {"method": "mtp", "num_speculative_tokens": tokens}
    if qwen4:
        share = getattr(config, 'mtp_index_share', None)
        if share is None:
            share = defaults.get('index_share_for_mtp_iteration')
        if share is not None:
            spec["index_share_for_mtp_iteration"] = bool(share)
    result = {"speculative_config": spec, "engine_options": {}, "environment": {}, "mode": "fixed"}
    if config.mtp_enabled is None:
        result['selection'] = chosen
    if not config.mtp_adaptive_verification:
        return result
    if qwen4:
        # Qwen4 does not participate in adaptive verification: QSA is hard-bound
        # to its own backend and only supports UNIFORM_BATCH CUDA graphs, and the
        # recipe never enables it (docs/qwen4-vllm-support.md §2.4).  Verify on
        # real hardware before this family can opt in; mtp_adaptive_verification
        # is not an opt-in for qwen4, so it never raises here either.
        result['adaptive_disabled'] = QWEN4_ADAPTIVE_REASON
        result['adaptive_note'] = 'qwen4_does_not_participate_in_adaptive_verification'
        return result
    if chosen.get('hybrid_attention'):
        result['adaptive_disabled'] = 'hybrid_attention_backend'
        return result
    env = os.environ if environ is None else environ
    # Model Runner V2 is now upstream's only runner: setting the removed env to
    # "1" is redundant and any other value is rejected by the engine.  Do not
    # require or emit it; an explicit "0" is a deliberate execution override
    # that disables adaptive verification instead of raising.
    if env.get("VLLM_USE_V2_MODEL_RUNNER") == "0":
        result['adaptive_disabled'] = 'explicit_execution_override_incompatible_with_adaptive_mtp'
        result['adaptive_note'] = 'model_runner_v1_removed_upstream'
        return result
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
                  environment={"VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN": str(context)})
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


def _registered_modules(registry_text, classname):
    """Module strings the installed registry maps to ``classname``."""
    try:
        tree = ast.parse(registry_text)
    except SyntaxError:
        return set()
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if (isinstance(key, ast.Constant) and key.value == classname
                        and isinstance(value, ast.Constant) and isinstance(value.value, str)):
                    modules.add(value.value)
        elif isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 2:
            module, klass = node.elts
            if (isinstance(module, ast.Constant) and isinstance(module.value, str)
                    and isinstance(klass, ast.Constant) and klass.value == classname):
                modules.add(module.value)
    return modules


def _module_locations(root, module):
    """Candidate paths for a registry module string.

    The registry mixes relative loader names (``qwen3_5_mtp`` under
    ``model_executor/models``) with absolute package strings
    (``vllm.models.qwen4_exp``); both module files and packages are valid.
    """
    parts = [part for part in module.split('.') if part]
    if parts and parts[0] == 'vllm':
        parts = parts[1:]
    if not parts:
        return []
    if len(parts) == 1:
        bases = (root / 'model_executor/models' / parts[0], root / 'models' / parts[0])
    else:
        bases = (root.joinpath(*parts),)
    locations = []
    for base in bases:
        # A package registers by directory name; the drafter class may live in a
        # platform submodule, so scan the whole package when it is a directory.
        locations.extend((base.with_suffix('.py'), base / '__init__.py', base))
    return locations


def _defines_class(path, classname):
    """Whether a module/package source file defines ``classname`` at top level."""
    if not path.exists():
        return False
    files = [path] if path.is_file() else sorted(path.rglob('*.py'))
    for file in files:
        try:
            tree = ast.parse(file.read_text())
        except (OSError, SyntaxError):
            continue
        if any(isinstance(node, ast.ClassDef) and node.name == classname for node in tree.body):
            return True
    return False


def _registry_mentions(registry_text, name):
    """Whether an architecture/class literal appears in the installed registry."""
    try:
        tree = ast.parse(registry_text)
    except SyntaxError:
        return False
    return any(isinstance(node, ast.Constant) and node.value == name for node in ast.walk(tree))


def source_family_support(root, family):
    """Check installed registry and loader definitions without executing vLLM."""
    loader = _MTP_LOADERS.get(family)
    if loader is None:
        return False
    module_hint, classname = loader
    root = Path(root)
    try:
        registry_text = (root / 'model_executor/models/registry.py').read_text()
    except OSError:
        return False
    modules = _registered_modules(registry_text, classname)
    if not modules:
        return False
    # Qwen4 support must include both the target module and the Qwen4-MoE
    # architecture alias; the pre-937ab38 snapshot has the experimental
    # qwen4_exp package but neither the alias nor the qwen4_moe adapter.
    if family in QWEN4_FAMILIES:
        if not any(_registry_mentions(registry_text, alias) for alias in _QWEN4_REQUIRED_ALIASES):
            return False
        if not any(_QWEN4_MODULE_MARKER in module for module in modules):
            return False
    if not any(any(_defines_class(path, classname) for path in _module_locations(root, module))
               for module in modules):
        return False
    try:
        config = ast.parse((root / 'config/speculative.py').read_text())
    except (OSError, SyntaxError):
        return False
    strings = {node.value for node in ast.walk(config)
               if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    family_names = _MTP_REGISTRY_FAMILY_NAMES.get(family, (family,))
    return (any(name in strings for name in family_names) and classname in strings
            and 'mtp' in strings)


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
