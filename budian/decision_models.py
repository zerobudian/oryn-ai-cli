"""Pinned, separate decision checkpoints; the user's main model remains 待配置."""
import importlib.metadata
from pathlib import Path

from .model import digest

CATALOGUE = {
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
        raise ValueError("select safety_backend=decider_08 before download")
    spec = CATALOGUE[config.safety_backend]
    patterns = ["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja", "*.md", "LICENSE*"]
    snapshot_download(repo_id=spec["repo_id"], revision=spec["revision"], local_dir=config.safety_model_path, allow_patterns=patterns)
    return local_manifest(config)
