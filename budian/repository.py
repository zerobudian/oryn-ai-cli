import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import time
from urllib.parse import urlparse

import httpx

from .model import digest, inspect_model

PROVIDERS = {"huggingface": "https://huggingface.co/", "modelscope": "https://modelscope.cn/"}


def probe_connectivity(timeout=3.0, transport=None):
    """Bounded public-site probes, never geolocation or model accessibility proof.

    Stream headers only; do not download home pages or send model/auth data.
    The user's proxy environment remains supported.
    """
    def probe(item):
        provider, url = item
        started = time.monotonic()
        result = {"reachable": False}
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True, max_redirects=5,
                              transport=transport) as client:
                with client.stream("GET", url) as response:
                    result.update(reachable=200 <= response.status_code < 400,
                                  status_code=response.status_code)
        except httpx.HTTPError as exc:
            result["error"] = type(exc).__name__
        result["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
        return provider, result
    with ThreadPoolExecutor(max_workers=2) as pool:
        return dict(pool.map(probe, PROVIDERS.items()))


def network_failure(exc):
    """Retry a different configured source for transport/temporary server errors only."""
    if isinstance(exc, (httpx.TransportError, ConnectionError, TimeoutError)):
        return True
    # huggingface-hub <1 used requests; newer releases use httpx.
    try:
        from requests.exceptions import ConnectionError as RequestsConnectionError, Timeout
    except ImportError:
        pass
    else:
        if isinstance(exc, (RequestsConnectionError, Timeout)):
            return True
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return type(status) is int and (status == 429 or 500 <= status <= 599)


def repo_id(value, provider):
    if not isinstance(value, str) or not value.strip() or value == "待配置":
        raise ValueError("model repository URL/ID is empty (待配置); no default model is substituted")
    if "://" in value:
        url = urlparse(value)
        expected = "huggingface.co" if provider == "huggingface" else "modelscope.cn"
        if url.scheme != "https" or url.hostname != expected or url.query or url.fragment:
            raise ValueError("use an HTTPS provider repository URL or owner/name")
        value = url.path.strip("/").removeprefix("models/")
    if len(value.split("/")) != 2 or any(x in {"", ".", ".."} for x in value.split("/")):
        raise ValueError("repository ID must be owner/name; revision is a separate field")
    return value


def verify(root, checksums, require_coverage=False):
    if require_coverage:
        required = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and
                    ".cache" not in p.relative_to(root).parts and
                    p.suffix in {".safetensors", ".json", ".model", ".txt", ".jinja", ".tiktoken"}}
        if required - checksums.keys():
            raise ValueError("ModelScope checksums must cover every weight, config and tokenizer file")
    for name, expected in checksums.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"missing or invalid checksum path: {name}")
        if digest(path) != expected:
            raise ValueError(f"checksum mismatch: {name}")
    return inspect_model(root, full_hash=True)


def remote_download(repo, provider, identifier, revision, checksums):
    if provider == "huggingface":
        from huggingface_hub import HfApi, snapshot_download
        info = HfApi().model_info(identifier, revision=revision or None)
        resolved = info.sha
        if not isinstance(resolved, str) or not re.fullmatch(r"[0-9a-f]{40,64}", resolved):
            raise ValueError("HF did not return an immutable commit")
        if re.fullmatch(r"[0-9a-f]{40,64}", revision or "") and resolved != revision:
            raise ValueError("HF resolved commit does not match the requested pin")
    else:
        if revision in {"", "待配置", "main", "master"} or not checksums:
            raise ValueError("MC (ModelScope) requires its own pinned revision and file SHA256 checksums")
        from modelscope.hub.snapshot_download import snapshot_download
        resolved = revision
    download_dir = Path(repo.download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(download_dir).free < repo.min_free_gib * 2**30:
        raise ValueError("insufficient disk space for configured reserve")
    # Provider/revision-specific paths avoid cross-source partial-cache mixing.
    suffix = hashlib.sha256((provider + ':' + identifier + '@' + resolved).encode()).hexdigest()[:16]
    root = download_dir / (identifier.replace("/", "--") + "--" + suffix)
    if provider == "huggingface":
        root = Path(snapshot_download(repo_id=identifier, revision=resolved, local_dir=str(root)))
    else:
        root = Path(snapshot_download(model_id=identifier, revision=resolved, local_dir=str(root)))
    return root, resolved


def fetch(config):
    config.validate()
    repo = config.repository
    if repo.provider == "local":
        if not repo.path.strip():
            raise ValueError("local model path is empty (待配置)")
        root = Path(repo.path)
        report = verify(root, repo.checksums)
        return {"path": str(root.resolve()), "fingerprint": report["fingerprint"],
                "selected_provider": "local", "connectivity": {}}
    if not repo.repo_id.strip() and not (repo.provider == "auto" and repo.modelscope_repo_id.strip()):
        raise ValueError("model training is not complete; URL/Repo ID is empty (待配置), configure it before downloading")
    connectivity = probe_connectivity(repo.connectivity_timeout_seconds)
    candidates = ("huggingface", "modelscope") if repo.provider == "auto" else (repo.provider,)
    attempts = []
    for provider in candidates:
        if not connectivity[provider]["reachable"]:
            attempts.append({"provider": provider, "reason": "site unreachable"})
            continue
        if provider == "modelscope" and repo.provider == "auto":
            identifier, revision, checksums = repo.modelscope_repo_id, repo.modelscope_revision, repo.modelscope_checksums
            if not identifier.strip():
                attempts.append({"provider": provider, "reason": "MC mirror URL/Repo ID not configured; never inferred from HF"})
                continue
        else:
            identifier, revision, checksums = repo.repo_id, repo.revision, repo.checksums
        if not identifier.strip():
            attempts.append({"provider": provider, "reason": "repository not configured"})
            continue
        identifier = repo_id(identifier, provider)
        try:
            root, resolved = remote_download(repo, provider, identifier, revision, checksums)
        except Exception as exc:
            if network_failure(exc):
                if repo.provider == "auto" and provider == "huggingface":
                    attempts.append({"provider": provider, "reason": "download transport/temporary server failure", "error": type(exc).__name__})
                    continue
                raise ValueError(f"{provider} download unavailable: {type(exc).__name__}") from exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if type(status) is int:
                raise ValueError(f"{provider} model access failed (HTTP {status}); check authentication, repository and revision; no automatic model substitution") from exc
            raise
        # Integrity, format and authorization failures never silently switch models.
        report = verify(root, checksums, require_coverage=provider == "modelscope")
        repo.path = str(root.resolve())
        if provider == "huggingface":
            repo.revision = resolved
        return {"path": repo.path, "fingerprint": report["fingerprint"], "selected_provider": provider,
                "repo_id": identifier, "revision": resolved, "connectivity": connectivity, "fallback_attempts": attempts,
                "note": "HF preferred, MC only with configured mirror; reachability does not identify country or prove model access; SDK cache supports resumption"}
    raise ValueError("no configured model source reachable: " + "; ".join(f"{x['provider']}: {x['reason']}" for x in attempts))
