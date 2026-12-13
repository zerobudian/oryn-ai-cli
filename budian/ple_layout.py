"""Inspect packed Qwen4 PLE tables without loading weights or executing the engine.

Qwen4 PLE is a lookup table, not a normal linear module.  Community checkpoints
may store it as ``ngram_embedding.shard_<i>.weight_packed`` plus per-shard
scales instead of the names the pinned vLLM loader expects.  This module only
classifies metadata and tensor names; it never reads tensor payloads, rewrites
weights, or claims the engine can load the table.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

MAX_MANIFEST_BYTES = 4 * 1024 * 1024
PLE_MARKER = ".ngram_embedding.shard_"


@dataclass(frozen=True)
class PLELayout:
    present: bool
    shards: int = 0
    tensor_format: str | None = None
    manifest_format: str | None = None
    manifest_group_size: int | None = None
    format_mismatch: bool = False
    has_weight_packed: bool = False
    has_weight_scale: bool = False
    has_global_scale: bool = False
    has_vllm_names: bool = False
    needs_dtype_declaration: bool = False
    needs_name_map: bool = False
    needs_global_scale_map: bool = False
    int4_ple_unsupported: bool = False

    def as_dict(self):
        return asdict(self)


def _json_object(data):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("duplicate JSON key in PLE metadata")
            value[key] = item
        return value

    def constant(value):
        raise ValueError("nonfinite JSON constant in PLE metadata")

    try:
        value = json.loads(data, object_pairs_hook=pairs, parse_constant=constant)
    except RecursionError as exc:
        raise ValueError("PLE metadata nesting exceeds parser limits") from exc
    if not isinstance(value, dict):
        raise ValueError("PLE metadata must be a JSON object")
    return value


def _manifest(path):
    if not path.is_file():
        return None
    if path.stat().st_size > MAX_MANIFEST_BYTES:
        raise ValueError("PLE manifest exceeds inspection limit")
    value = _json_object(path.read_text())
    entries = [item for item in value.values() if isinstance(item, dict)]
    if not entries or len(entries) != len(value):
        raise ValueError("PLE manifest must map shard names to objects")
    groups = {item.get("group_size") for item in entries}
    group_size = next(iter(groups)) if len(groups) == 1 and type(next(iter(groups))) is int else None
    layouts = " ".join(str(item.get("layout", "")) for item in entries).lower()
    if "int4" in layouts or "bf16" in layouts:
        fmt = "int4"
    elif "fp4" in layouts or "e4m3" in layouts or "weight_global_scale" in layouts:
        fmt = "nvfp4"
    else:
        fmt = None
    return {"shards": len(entries), "format": fmt, "group_size": group_size}


def _tensor_names(directory, tensor_names=None):
    if tensor_names is not None:
        return list(tensor_names)
    index = Path(directory) / "model.safetensors.index.json"
    if not index.is_file():
        return []
    if index.stat().st_size > 128 * 1024 * 1024:
        raise ValueError("safetensors index exceeds inspection limit")
    document = _json_object(index.read_text())
    weight_map = document.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError("invalid safetensors weight_map")
    return list(weight_map)


def _configured_dtype(config):
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    value = text.get("ple_embedding_dtype", config.get("ple_embedding_dtype"))
    return value if isinstance(value, str) and value else None


def inspect(directory, config=None, tensor_names=None):
    """Classify a packed PLE table from manifest and index/tensor names."""
    root = Path(directory)
    if config is None:
        path = root / "config.json"
        if not path.is_file():
            return PLELayout(False)
        config = _json_object(path.read_text())
    names = [name for name in _tensor_names(root, tensor_names) if PLE_MARKER in name]
    manifest = _manifest(root / "ple_manifest.json")
    names = sorted(names)
    has_packed = any(name.endswith(".weight_packed") for name in names)
    has_scale = any(name.endswith(".weight_scale") for name in names)
    if not has_packed and manifest is None:
        return PLELayout(False)
    has_global = any(name.endswith(".weight_global_scale") for name in names)
    has_vllm = any(name.endswith(".weight") for name in names) and has_scale
    # The checkpoint's own quantization declaration is authoritative for the
    # PLE number format; a stale manifest must not silently redefine it.
    try:
        from . import int4
        declared = int4.declared(config) or {}
    except (ImportError, ValueError, TypeError):
        declared = {}
    checkpoint_format = declared.get("format")
    if checkpoint_format in ("INT4", "W4A16"):
        tensor_format = "int4"
    elif checkpoint_format in ("NVFP4", "MXFP4"):
        tensor_format = "nvfp4"
    elif has_global:
        tensor_format = "nvfp4"
    elif manifest is not None:
        tensor_format = manifest["format"]
    elif has_packed and has_scale:
        tensor_format = "int4"
    else:
        tensor_format = None
    manifest_format = manifest["format"] if manifest else None
    mismatch = bool(tensor_format and manifest_format and tensor_format != manifest_format)
    configured = _configured_dtype(config)
    return PLELayout(
        present=True,
        shards=manifest["shards"] if manifest else len({name.split(PLE_MARKER, 1)[1].split(".", 1)[0]
                                                         for name in names}),
        tensor_format=tensor_format,
        manifest_format=manifest_format,
        manifest_group_size=manifest["group_size"] if manifest else None,
        format_mismatch=mismatch,
        has_weight_packed=has_packed,
        has_weight_scale=has_scale,
        has_global_scale=has_global,
        has_vllm_names=has_vllm,
        needs_dtype_declaration=(tensor_format == "nvfp4" and configured != "nvfp4"),
        needs_name_map=(tensor_format == "nvfp4" and has_packed and not has_vllm),
        needs_global_scale_map=(tensor_format == "nvfp4" and has_global),
        int4_ple_unsupported=(tensor_format == "int4"),
    )


def _vllm_root():
    import importlib.util
    try:
        spec = importlib.util.find_spec("vllm")
    except (ImportError, ValueError, OSError):
        return None
    if spec is None or not spec.origin:
        return None
    return Path(spec.origin).parent.parent


def installed_patch_support(root=None):
    """True/False for the optional PLE compatibility patch, None when unknown."""
    root = _vllm_root() if root is None else Path(root)
    if root is None:
        return None
    source = root / "vllm/models/qwen4_exp/nvidia/ngram_embedding.py"
    if not source.is_file():
        return None
    text = source.read_text()
    return ("NVFP4 PLE weight_global_scale must be a scalar" in text
            and 'suffix == "weight_packed"' in text)


def preparation_issues(layout, *, patch_support=None):
    """Return blocking and advisory prepararation requirements for a layout."""
    if not layout.present:
        return []
    issues = []
    if layout.int4_ple_unsupported:
        issues.append({
            "code": "qwen4_int4_ple_loader_not_available", "blocking": True,
            "message": ("this checkpoint declares an INT4 PLE table, but the pinned "
                        "vLLM Qwen4 PLE loader only supports unquantized, FP8 and "
                        "NVFP4 tables; replace the PLE table with the source FP8 table "
                        "or convert it to NVFP4 before serving"),
        })
    if layout.format_mismatch:
        issues.append({
            "code": "qwen4_ple_manifest_format_mismatch", "blocking": True,
            "message": (f"PLE manifest declares {layout.manifest_format!r} but tensor "
                        f"names indicate {layout.tensor_format!r}; regenerate the "
                        "manifest instead of guessing the shard layout"),
        })
    if layout.tensor_format == "nvfp4":
        if layout.needs_dtype_declaration:
            issues.append({
                "code": "qwen4_ple_embedding_dtype_missing", "blocking": True,
                "message": ("packed NVFP4 PLE requires `ple_embedding_dtype: nvfp4` "
                            "in config.json (text_config); run "
                            "tools/prepare_qwen4_ple_checkpoint.py --apply"),
            })
        if layout.needs_name_map or layout.needs_global_scale_map:
            if patch_support is False:
                issues.append({
                    "code": "qwen4_ple_checkpoint_compat_patch_required", "blocking": True,
                    "message": ("this checkpoint uses weight_packed/weight_global_scale "
                                "PLE names; apply the optional "
                                "qwen4-ple-checkpoint-compat upstream patch and rebuild "
                                "the engine before serving"),
                })
            else:
                issues.append({
                    "code": "qwen4_ple_checkpoint_compat_pending", "blocking": False,
                    "message": ("checkpoint uses packed PLE names; the optional "
                                "qwen4-ple-checkpoint-compat patch is required and "
                                "remains pending_verification"),
                })
    return issues
