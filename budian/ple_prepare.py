"""Metadata-only preparation for packed Qwen4 PLE checkpoints."""
import json
import os
from pathlib import Path
import stat
import tempfile

from . import int4, ple_layout
from .model import json_object


def _write_atomic(path, data):
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o600
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=".oryn-ple-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.fchmod(stream.fileno(), mode)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare(checkpoint, apply=False):
    """Check or annotate a local checkpoint; never reads tensor payloads."""
    root = Path(checkpoint).resolve(strict=True)
    config_path = root / "config.json"
    if not config_path.is_file():
        raise ValueError("checkpoint has no config.json")
    original = config_path.read_bytes()
    config = json_object(original.decode("utf-8"))
    metadata = int4.declared(config)
    layout = ple_layout.inspect(root, config)
    patch_support = ple_layout.installed_patch_support()
    issues = ple_layout.preparation_issues(layout, patch_support=patch_support)
    report = {
        "checkpoint": str(root),
        "declared_quantization": metadata,
        "ple_layout": layout.as_dict(),
        "patch_support": patch_support,
        "issues": issues,
        "applied": False,
        "config_changed": False,
        "scope": ("metadata-only inspection; no tensor payloads read, no engine "
                  "run, no GPU validation"),
    }
    if not layout.present:
        report["status"] = "no_packed_ple"
        return report
    blocking = [item for item in issues if item["blocking"]
                and item["code"] != "qwen4_ple_embedding_dtype_missing"]
    if blocking:
        report["status"] = "refused"
        return report
    if not layout.needs_dtype_declaration:
        report["status"] = "already_prepared"
        return report
    if not apply:
        report["status"] = "needs_apply"
        report["action"] = "set text_config.ple_embedding_dtype = 'nvfp4'"
        return report
    text = config.get("text_config")
    if not isinstance(text, dict):
        text = {}
        config["text_config"] = text
    text["ple_embedding_dtype"] = "nvfp4"
    config["ple_embedding_dtype"] = "nvfp4"
    updated = (json.dumps(config, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    backup = root / "config.json.oryn-ple-backup"
    if not backup.exists():
        _write_atomic(backup, original)
    _write_atomic(config_path, updated)
    report.update(status="applied", applied=True, config_changed=True,
                  backup=str(backup.relative_to(root)))
    return report
