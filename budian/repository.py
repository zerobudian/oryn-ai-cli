import hashlib
from pathlib import Path
import shutil
from urllib.parse import urlparse

from .model import digest, inspect_model


def repo_id(value, provider):
    if not value or value == "待配置":
        raise ValueError("model repository is 待配置")
    if "://" in value:
        url = urlparse(value)
        expected = "huggingface.co" if provider == "huggingface" else "modelscope.cn"
        if url.scheme != "https" or url.hostname != expected or url.query or url.fragment:
            raise ValueError("use an HTTPS provider repository URL or owner/name")
        value = url.path.strip("/").removeprefix("models/")
    if len(value.split("/")) != 2 or any(x in {"", ".", ".."} for x in value.split("/")):
        raise ValueError("repository ID must be owner/name; revision is a separate field")
    return value


def fetch(config):
    repo = config.repository
    if repo.provider == "local":
        root = Path(repo.path)
    else:
        identifier = repo_id(repo.repo_id, repo.provider)
        if repo.revision in {"", "待配置", "main", "master"}:
            raise ValueError("set an immutable repository revision/commit for reproducibility")
        download_dir = Path(repo.download_dir)
        download_dir.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(download_dir).free < repo.min_free_gib * 2**30:
            raise ValueError("insufficient disk space for configured reserve")
        # Each revision gets its own destination; SDK caches resume partial downloads.
        suffix = hashlib.sha256((identifier + '@' + repo.revision).encode()).hexdigest()[:16]
        root = download_dir / (identifier.replace("/", "--") + "--" + suffix)
        if repo.provider == "huggingface":
            from huggingface_hub import HfApi, snapshot_download
            info = HfApi().model_info(identifier, revision=repo.revision)
            if info.sha != repo.revision:
                raise ValueError(f"use resolved immutable commit: {info.sha}")
            root = Path(snapshot_download(repo_id=identifier, revision=info.sha, local_dir=str(root)))
        else:
            from modelscope.hub.snapshot_download import snapshot_download
            # ModelScope revision semantics differ: require externally recorded checksums.
            if not repo.checksums:
                raise ValueError("ModelScope requires checksums for revision integrity")
            root = Path(snapshot_download(model_id=identifier, revision=repo.revision, local_dir=str(root)))
            required = {p.name for p in root.iterdir() if p.is_file() and p.suffix in {".safetensors", ".json", ".model", ".txt", ".jinja", ".tiktoken"}}
            if required - repo.checksums.keys():
                raise ValueError("ModelScope checksums must cover every weight, config and tokenizer file")
    for name, expected in repo.checksums.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"missing or invalid checksum path: {name}")
        if digest(path) != expected:
            raise ValueError(f"checksum mismatch: {name}")
    report = inspect_model(root, full_hash=True)
    return {"path": str(root.resolve()), "fingerprint": report["fingerprint"],
            "note": "set repository.path to this path; SDK download cache is resumable; header validation is not remote authenticity proof"}
