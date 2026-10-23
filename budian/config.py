from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.parse import urlparse


@dataclass
class Repository:
    provider: str = "local"
    repo_id: str = "待配置"
    revision: str = "待配置"
    path: str = "models/待配置"
    download_dir: str = "models"
    min_free_gib: float = 40
    checksums: dict[str, str] = field(default_factory=dict)


@dataclass
class Config:
    repository: Repository = field(default_factory=Repository)
    host: str = "127.0.0.1"
    port: int = 8000
    backend_port: int = 8001
    served_model_name: str = "budian"
    max_model_len: int = 32768
    max_num_seqs: int = 4
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.85
    kv_cache_dtype: str = "auto"
    retention: str = "zdr"
    cache_ttl_seconds: int = 900
    api_key_env: str = "BUDIAN_API_KEY"
    request_timeout_seconds: int = 3600
    max_body_bytes: int = 32 * 1024 * 1024
    max_output_tokens: int = 4096
    temperature: float = 0.6
    top_p: float = 0.95
    vision_enabled: bool = False
    mtp_enabled: bool = False
    mtp_draft_tokens: int = 1
    evidence_path: str = "evidence.json"
    state_dir: str = ".budian"
    safety_url: str | None = None
    safety_timeout_seconds: float = 0.25
    cache_reset_timeout_seconds: float = 10
    load_timeout_seconds: int = 1800
    shutdown_timeout_seconds: int = 30

    def validate(self):
        for obj, fields in ((self, ("host", "served_model_name", "api_key_env", "evidence_path", "state_dir", "retention", "kv_cache_dtype")),
                            (self.repository, ("provider", "repo_id", "revision", "path", "download_dir"))):
            for name in fields:
                if not isinstance(getattr(obj, name), str) or not getattr(obj, name):
                    raise ValueError(f"{name} must be a nonempty string")
        for obj, fields in ((self, ("gpu_memory_utilization", "temperature", "top_p", "safety_timeout_seconds", "cache_reset_timeout_seconds")),
                            (self.repository, ("min_free_gib",))):
            for name in fields:
                if type(getattr(obj, name)) not in {int, float}:
                    raise ValueError(f"{name} must be numeric")
        for name in ("port", "backend_port", "max_model_len", "max_num_seqs", "tensor_parallel_size",
                     "cache_ttl_seconds", "request_timeout_seconds", "max_body_bytes", "max_output_tokens",
                     "mtp_draft_tokens", "load_timeout_seconds", "shutdown_timeout_seconds"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        for name in ("vision_enabled", "mtp_enabled"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if not math.isfinite(self.repository.min_free_gib) or self.repository.min_free_gib < 0:
            raise ValueError("invalid disk reserve")
        if self.repository.provider not in {"local", "huggingface", "modelscope"}:
            raise ValueError("repository.provider: local / huggingface / modelscope")
        if not 1 <= self.max_model_len <= 131072:
            raise ValueError("max_model_len must be 1..131072")
        if not 1 <= self.max_num_seqs <= 64 or self.tensor_parallel_size < 1:
            raise ValueError("invalid concurrency / tensor parallel size")
        if not math.isfinite(self.gpu_memory_utilization) or not 0 < self.gpu_memory_utilization < 1:
            raise ValueError("gpu_memory_utilization must be between 0 and 1")
        if self.kv_cache_dtype not in {"auto", "fp8", "fp8_e4m3", "fp8_e5m2"}:
            raise ValueError("BF16 KV uses auto with --dtype bfloat16; MXFP8 is not FP8 KV")
        if self.retention not in {"zdr", "kv", "logs_and_kv"}:
            raise ValueError("retention: zdr / kv / logs_and_kv")
        if not 1 <= self.cache_ttl_seconds <= 3600:
            raise ValueError("cache TTL must be 1..3600 seconds")
        if not all(1 <= x <= 65535 for x in (self.port, self.backend_port)) or self.port == self.backend_port:
            raise ValueError("invalid or conflicting ports")
        if self.request_timeout_seconds < 1 or self.max_body_bytes < 1024 or self.max_output_tokens < 1:
            raise ValueError("invalid request limits")
        if not math.isfinite(self.temperature) or not math.isfinite(self.top_p) or not 0 <= self.temperature <= 2 or not 0 < self.top_p <= 1:
            raise ValueError("invalid sampling defaults")
        if self.safety_url:
            if not isinstance(self.safety_url, str):
                raise ValueError("safety_url must be a URL string or null")
            url = urlparse(self.safety_url)
            if (url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port
                    or url.username or url.password or url.fragment):
                raise ValueError("safety sidecar must use loopback HTTP without credentials")
        if (not math.isfinite(self.safety_timeout_seconds) or not 0 < self.safety_timeout_seconds <= 60
                or not math.isfinite(self.cache_reset_timeout_seconds) or not 0 < self.cache_reset_timeout_seconds <= 60
                or not 1 <= self.load_timeout_seconds <= 7200 or not 1 <= self.shutdown_timeout_seconds <= 120):
            raise ValueError("invalid operation timeout")
        if not self.api_key_env or not 1 <= self.mtp_draft_tokens <= 8:
            raise ValueError("invalid authentication or MTP settings")
        return self

    def save(self, path):
        target = Path(path)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile("w", dir=target.resolve().parent, delete=False, encoding="utf-8") as f:
                temporary = f.name
                f.write(json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, target)
        finally:
            if temporary and Path(temporary).exists():
                Path(temporary).unlink()


def load(path):
    p = Path(path).resolve()
    raw = json.loads(p.read_text())
    if not isinstance(raw, dict) or not isinstance(raw.get("repository", {}), dict):
        raise ValueError("config and repository must be JSON objects")
    raw["repository"] = Repository(**raw.get("repository", {}))
    config = Config(**raw).validate()
    # Every path is relative to the config, independent of shell working directory.
    for name in ("path", "download_dir"):
        setattr(config.repository, name, str((p.parent / getattr(config.repository, name)).resolve()))
    config.state_dir = str((p.parent / config.state_dir).resolve())
    config.evidence_path = str((p.parent / config.evidence_path).resolve())
    return config
