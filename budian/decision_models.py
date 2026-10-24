"""Pinned, separate decision checkpoints; the user's main model remains 待配置."""
import importlib.metadata
from pathlib import Path

from .model import digest

CATALOGUE = {
    "openjev_06": {"repo_id": "IamBusy/OpenJev-0.6B", "revision": "b4bf78e7c053407b5d54a71bcc682ef5bbe59e72",
                   "base_repo_id": "Qwen/Qwen3-0.6B", "base_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
                   "sdk_repo": "IamBusy/OpenJev", "sdk_commit": "c3daafec4319a23a2c5a5e9b3c7d7da25cb283a3",
                   "sdk_package": "peft", "sdk_limit": "768 prefix tokens including overhead; Budian uses uncached reference-format PyTorch adapter; GPU parity unverified"},
    "decider_08": {"repo_id": "Mapika/decider-0.8b", "revision": "a0a01d6f8135298f400a8c856b355793012ae971",
                   "sdk_repo": "Mapika/decider", "sdk_commit": "91b6fa9b94ab6c4dc2c63d3b14d413243b4fffcc", "sdk_package": "decider-ai",
                   "sdk_limit": "model card English only; safety/Chinese quality must be evaluated"},
}


def local_manifest(config):
    if config.safety_backend == "disabled":
        return {"backend": "disabled"}
    spec = CATALOGUE[config.safety_backend]
    records = {}
    directories = {"model": Path(config.safety_model_path)}
    if config.safety_backend == "openjev_06":
        directories["base"] = Path(config.safety_base_path)
    for label, root in directories.items():
        if not root.is_dir():
            raise ValueError(f"decision {label} checkpoint missing: {root}")
        tensors = list(root.glob("*.safetensors"))
        if not tensors:
            raise ValueError(f"decision {label} safetensors missing")
        for p in sorted(root.iterdir()):
            if p.is_file() and p.suffix in {".safetensors", ".json", ".model", ".txt", ".jinja"}:
                records[label + "/" + p.name] = digest(p)
    try:
        version = importlib.metadata.version(spec["sdk_package"])
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {"backend": config.safety_backend, "catalogue": spec, "files": records, "sdk_version": version,
            "device": config.safety_device, "state_token_budget": config.safety_max_state_tokens,
            "deny_threshold": config.safety_deny_threshold, "timeout_seconds": config.safety_timeout_seconds,
            "timeout_action": config.safety_timeout_action}


def download(config):
    from huggingface_hub import snapshot_download
    if config.safety_backend == "disabled":
        raise ValueError("select safety_backend=openjev_06 or decider_08 before download")
    spec = CATALOGUE[config.safety_backend]
    patterns = ["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja", "*.md", "LICENSE*"]
    snapshot_download(repo_id=spec["repo_id"], revision=spec["revision"], local_dir=config.safety_model_path, allow_patterns=patterns)
    if config.safety_backend == "openjev_06":
        snapshot_download(repo_id=spec["base_repo_id"], revision=spec["base_revision"], local_dir=config.safety_base_path, allow_patterns=patterns)
    return local_manifest(config)
