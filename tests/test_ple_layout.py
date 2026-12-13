"""Metadata-only tests for packed Qwen4 PLE checkpoints; no weights or GPU."""
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from budian import ple_layout
from budian.ple_prepare import prepare
from budian.upstream_patches import apply, manifest

NVFP4_QUANT = {
    "quant_method": "compressed-tensors",
    "format": "nvfp4-pack-quantized",
    "quantization_status": "compressed",
    "config_groups": {"group_0": {
        "targets": ["Linear"],
        "weights": {"num_bits": 4, "type": "float", "strategy": "tensor_group",
                    "group_size": 16, "symmetric": True},
        "input_activations": {"num_bits": 4, "type": "float", "strategy": "tensor_group",
                              "group_size": 16, "symmetric": True}}},
}
INT4_QUANT = {
    "quant_method": "compressed-tensors",
    "format": "pack-quantized",
    "quantization_status": "compressed",
    "config_groups": {"group_0": {
        "targets": ["Linear"],
        "weights": {"num_bits": 4, "type": "int", "strategy": "group",
                    "group_size": 128, "symmetric": True}}},
}
PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0"


def write_checkpoint(root, quant, suffixes, *, manifest_group=16, manifest_layout=None,
                     ple_dtype=None):
    root = Path(root)
    text = {"model_type": "qwen4_moe_text", "ple_layer_ids": [2]}
    if ple_dtype is not None:
        text["ple_embedding_dtype"] = ple_dtype
    config = {"model_type": "qwen4_moe", "text_config": text,
              "quantization_config": quant}
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 1},
        "weight_map": {f"{PREFIX}.{suffix}": "model-00001-of-00001.safetensors"
                       for suffix in suffixes},
    }))
    layout = manifest_layout
    if layout is None:
        layout = ("weight_packed[rows, cols/2] + weight_scale[rows, cols/16] "
                  "(e4m3) + weight_global_scale[1] (f32)")
    (root / "ple_manifest.json").write_text(json.dumps({
        PREFIX: {"rows": 1250028, "cols": 128, "group_size": manifest_group,
                 "layout": layout, "dequant": "fixture"},
    }))
    return root


class PLELayoutTests(unittest.TestCase):
    def test_nvfp4_packed_layout_requires_dtype_and_compat_patch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_checkpoint(directory, NVFP4_QUANT,
                                    ("weight_packed", "weight_scale", "weight_global_scale"))
            layout = ple_layout.inspect(root)
        self.assertTrue(layout.present)
        self.assertEqual(layout.tensor_format, "nvfp4")
        self.assertEqual(layout.manifest_format, "nvfp4")
        self.assertTrue(layout.needs_dtype_declaration)
        self.assertTrue(layout.needs_name_map)
        self.assertTrue(layout.needs_global_scale_map)
        codes = {item["code"] for item in ple_layout.preparation_issues(layout, patch_support=False)}
        self.assertIn("qwen4_ple_embedding_dtype_missing", codes)
        self.assertIn("qwen4_ple_checkpoint_compat_patch_required", codes)

    def test_int4_packed_layout_is_refused_without_reading_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_checkpoint(directory, INT4_QUANT,
                                    ("weight_packed", "weight_scale"),
                                    manifest_group=128,
                                    manifest_layout="weight_packed + weight_scale (bf16)")
            original = (root / "config.json").read_bytes()
            report = prepare(root, apply=True)
            self.assertEqual(report["status"], "refused")
            self.assertFalse(report["config_changed"])
            self.assertEqual((root / "config.json").read_bytes(), original)
            self.assertFalse((root / "config.json.oryn-ple-backup").exists())
        self.assertTrue(any(item["code"] == "qwen4_int4_ple_loader_not_available"
                            for item in report["issues"]))

    def test_manifest_mismatch_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_checkpoint(directory, INT4_QUANT,
                                    ("weight_packed", "weight_scale"),
                                    manifest_group=16,
                                    manifest_layout="weight_packed + weight_scale (e4m3) "
                                                    "+ weight_global_scale")
            report = prepare(root, apply=True)
        self.assertEqual(report["status"], "refused")
        self.assertTrue(report["ple_layout"]["format_mismatch"])
        self.assertTrue(any(item["code"] == "qwen4_ple_manifest_format_mismatch"
                            for item in report["issues"]))

    def test_apply_declares_nvfp4_dtype_with_atomic_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_checkpoint(directory, NVFP4_QUANT,
                                    ("weight_packed", "weight_scale", "weight_global_scale"))
            original = (root / "config.json").read_bytes()
            with patch("budian.ple_layout.installed_patch_support", return_value=True):
                report = prepare(root, apply=True)
            self.assertEqual(report["status"], "applied")
            document = json.loads((root / "config.json").read_text())
            self.assertEqual(document["text_config"]["ple_embedding_dtype"], "nvfp4")
            self.assertEqual(document["ple_embedding_dtype"], "nvfp4")
            backup = root / "config.json.oryn-ple-backup"
            self.assertEqual(backup.read_bytes(), original)
            self.assertEqual(backup.stat().st_mode & 0o777, 0o600)
            with patch("budian.ple_layout.installed_patch_support", return_value=True):
                again = prepare(root, apply=True)
            self.assertEqual(again["status"], "already_prepared")
            self.assertFalse(again["config_changed"])

    def test_no_packed_ple_is_a_noop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_checkpoint(directory, NVFP4_QUANT, ("weight",))
            (root / "ple_manifest.json").unlink()
            report = prepare(root, apply=True)
        self.assertEqual(report["status"], "no_packed_ple")
        self.assertFalse(report["config_changed"])

    def test_patch_support_controls_whether_name_mapping_is_blocking(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_checkpoint(directory, NVFP4_QUANT,
                                    ("weight_packed", "weight_scale", "weight_global_scale"))
            layout = ple_layout.inspect(root)
        required = {item["code"]: item for item in
                              ple_layout.preparation_issues(layout, patch_support=False)}
        pending = {item["code"]: item for item in
                   ple_layout.preparation_issues(layout, patch_support=True)}
        self.assertTrue(required["qwen4_ple_checkpoint_compat_patch_required"]["blocking"])
        self.assertNotIn("qwen4_ple_checkpoint_compat_patch_required", pending)
        self.assertFalse(pending["qwen4_ple_checkpoint_compat_pending"]["blocking"])

    def test_installed_patch_support_is_source_based(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "vllm/models/qwen4_exp/nvidia/ngram_embedding.py"
            source.parent.mkdir(parents=True)
            source.write_text('if suffix == "weight_packed":\n    pass\n')
            self.assertFalse(ple_layout.installed_patch_support(directory))
            source.write_text('if suffix == "weight_packed":\n    pass\n'
                              'raise ValueError("NVFP4 PLE weight_global_scale must be a scalar")\n')
            self.assertTrue(ple_layout.installed_patch_support(directory))


class PLEPatchTests(unittest.TestCase):
    def test_patch_manifest_applies_and_reverts_to_the_pinned_file(self):
        spec = manifest("qwen4-ple-checkpoint-compat")
        root = Path(__file__).resolve().parents[1]
        with tarfile.open(root / "upstream/archives/vllm-upstream.tar.gz") as archive:
            name = next(m.name for m in archive if m.name.endswith("/" + spec["path"]))
            original = archive.extractfile(name).read()
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / spec["path"]
            target.parent.mkdir(parents=True)
            target.write_bytes(original)
            self.assertEqual(apply(directory, "apply", "qwen4-ple-checkpoint-compat")["state"], "patched")
            patched = target.read_text()
            self.assertIn('suffix == "weight_packed"', patched)
            self.assertIn("1.0 / scale", patched)
            self.assertIn("shard_global_scales", patched)
            self.assertEqual(apply(directory, "revert", "qwen4-ple-checkpoint-compat")["state"], "original")
            self.assertEqual(target.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
