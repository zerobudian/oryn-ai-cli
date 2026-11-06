"""Native vLLM MTP/AV configuration, without replacing its verifier or kernels."""
import ast
import importlib.metadata
import importlib.util
import os
from pathlib import Path


def plan(config, environ=None):
    config.validate()
    if not config.mtp_enabled:
        return {"speculative_config": None, "engine_options": {}, "environment": {}, "mode": "disabled"}
    spec = {"method": "mtp", "num_speculative_tokens": config.mtp_draft_tokens}
    result = {"speculative_config": spec, "engine_options": {}, "environment": {}, "mode": "fixed"}
    if not config.mtp_adaptive_verification:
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
