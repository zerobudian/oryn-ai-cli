"""Actual download selection and validation against isolated SDK/HTTP fixtures."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import httpx

from budian.cli import main
from budian.config import Config, load
from budian.repository import fetch, probe_connectivity
from test_core import fixture


class RepositoryTests(unittest.TestCase):
    def config(self, root):
        c = Config()
        c.repository.repo_id = "owner/base"
        c.repository.revision = "a" * 40
        c.repository.download_dir = str(root / "downloads")
        c.repository.min_free_gib = 0
        c.repository.modelscope_repo_id = "other/mirror"
        c.repository.modelscope_revision = "release-1"
        c.repository.modelscope_checksums = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()}
        return c

    def sites(self, hf=True, mc=True):
        return {"huggingface": {"reachable": hf}, "modelscope": {"reachable": mc}}

    def test_real_header_probes_are_bounded_and_do_not_send_model_or_auth(self):
        seen = []
        def handle(request):
            seen.append(request)
            if request.url.host == "huggingface.co":
                raise httpx.ConnectTimeout("synthetic blocked route", request=request)
            return httpx.Response(200)
        result = probe_connectivity(0.1, transport=httpx.MockTransport(handle))
        self.assertFalse(result["huggingface"]["reachable"])
        self.assertTrue(result["modelscope"]["reachable"])
        self.assertEqual(len(seen), 2)
        self.assertTrue(all("authorization" not in r.headers and r.url.path == "/" for r in seen))

    def test_empty_model_fields_stay_empty_and_do_not_probe_or_download(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "settings.json"
            Config().save(path)
            c = load(path)
            self.assertEqual(c.repository.repo_id, "")
            self.assertEqual(c.repository.revision, "")
            self.assertEqual(c.repository.path, "")
            self.assertEqual(c.repository.modelscope_repo_id, "")
            with patch("budian.repository.probe_connectivity") as probe:
                with self.assertRaisesRegex(ValueError, "URL/Repo ID is empty"):
                    fetch(c)
                probe.assert_not_called()

    def test_hf_is_preferred_even_when_both_sites_are_reachable(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            c = self.config(root)
            with patch("budian.repository.probe_connectivity", return_value=self.sites()), \
                 patch("budian.repository.remote_download", return_value=(root, "a"*40)) as download:
                result = fetch(c)
            self.assertEqual(result["selected_provider"], "huggingface")
            self.assertEqual(download.call_args.args[1:4], ("huggingface", "owner/base", "a"*40))
            self.assertEqual(download.call_count, 1)

    def test_blocked_hf_uses_explicit_mc_identity_revision_and_checksums(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            c = self.config(root)
            with patch("budian.repository.probe_connectivity", return_value=self.sites(hf=False)), \
                 patch("budian.repository.remote_download", return_value=(root, "release-1")) as download:
                result = fetch(c)
            self.assertEqual(result["selected_provider"], "modelscope")
            self.assertEqual(download.call_args.args[1:4], ("modelscope", "other/mirror", "release-1"))
            self.assertEqual(c.repository.revision, "a"*40)  # MC never replaces the HF pin.

    def test_missing_mirror_or_both_sites_blocked_never_guess_a_model(self):
        for sites in (self.sites(hf=False), self.sites(hf=False, mc=False)):
            with tempfile.TemporaryDirectory() as d:
                c = self.config(Path(d))
                c.repository.modelscope_repo_id = ""
                with patch("budian.repository.probe_connectivity", return_value=sites), \
                     patch("budian.repository.remote_download") as download:
                    with self.assertRaisesRegex(ValueError, "no configured model source reachable"):
                        fetch(c)
                    download.assert_not_called()

    def test_transport_failure_after_successful_probe_can_fall_back(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            c = self.config(root)
            with patch("budian.repository.probe_connectivity", return_value=self.sites()), \
                 patch("budian.repository.remote_download", side_effect=[httpx.ConnectError("route lost"), (root, "release-1")]) as download:
                result = fetch(c)
            self.assertEqual(result["selected_provider"], "modelscope")
            self.assertEqual(download.call_count, 2)

    def test_auth_not_found_and_corrupt_weights_do_not_trigger_fallback(self):
        for status in (401, 403, 404):
            request = httpx.Request("GET", "https://huggingface.co/api/models/owner/base")
            error = httpx.HTTPStatusError("synthetic access error", request=request, response=httpx.Response(status))
            with tempfile.TemporaryDirectory() as d:
                c = self.config(Path(d))
                with patch("budian.repository.probe_connectivity", return_value=self.sites()), \
                     patch("budian.repository.remote_download", side_effect=error) as download:
                    with self.assertRaisesRegex(ValueError, f"HTTP {status}"):
                        fetch(c)
                    self.assertEqual(download.call_count, 1)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            c = self.config(root)
            c.repository.checksums = {"config.json": "0"*64}
            with patch("budian.repository.probe_connectivity", return_value=self.sites()), \
                 patch("budian.repository.remote_download", return_value=(root, "a"*40)) as download:
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    fetch(c)
                self.assertEqual(download.call_count, 1)

    def test_mc_requires_manifest_and_checks_all_downloaded_weight_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            c = self.config(root)
            c.repository.modelscope_checksums.pop("model.safetensors")
            with patch("budian.repository.probe_connectivity", return_value=self.sites(hf=False)), \
                 patch("budian.repository.remote_download", return_value=(root, "release-1")):
                with self.assertRaisesRegex(ValueError, "cover every"):
                    fetch(c)
            c.repository.modelscope_checksums = {}
            with patch("budian.repository.probe_connectivity", return_value=self.sites(hf=False)):
                with self.assertRaisesRegex(ValueError, "pinned revision and file SHA256"):
                    fetch(c)

    def test_local_directory_never_needs_network(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            c = self.config(root)
            c.repository.provider = "local"
            c.repository.path = str(root)
            with patch("budian.repository.probe_connectivity") as probe:
                self.assertEqual(fetch(c)["selected_provider"], "local")
                probe.assert_not_called()

    def test_actual_hf_sdk_path_pins_commit_then_cli_persists_download(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            c = self.config(root)
            c.repository.revision = "main"
            path = root / "settings.json"
            c.save(path)
            calls = []
            class API:
                def model_info(self, identifier, revision):
                    calls.append((identifier, revision))
                    return types.SimpleNamespace(sha="b"*40)
            def snapshot_download(**kwargs):
                calls.append(kwargs)
                destination = Path(kwargs["local_dir"])
                destination.mkdir()
                fixture(destination)
                return str(destination)
            sdk = types.SimpleNamespace(HfApi=API, snapshot_download=snapshot_download)
            with patch.dict(sys.modules, {"huggingface_hub": sdk}), \
                 patch("budian.repository.probe_connectivity", return_value=self.sites()), \
                 patch("sys.argv", ["oryn", "--config", str(path), "download"]), patch("builtins.print"):
                main()
            saved = json.loads(path.read_text())["repository"]
            self.assertEqual(saved["revision"], "b"*40)
            self.assertTrue(Path(saved["path"]).is_dir())
            self.assertEqual(calls[1]["revision"], "b"*40)
            self.assertEqual(calls[0], ("owner/base", "main"))

    def test_actual_mc_sdk_path_and_explicit_source_override(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            c = self.config(root)
            c.repository.provider = "modelscope"
            c.repository.repo_id = "explicit/mc"
            c.repository.revision = "pinned-release"
            c.repository.checksums = c.repository.modelscope_checksums
            calls = []
            def snapshot_download(**kwargs):
                calls.append(kwargs)
                destination = Path(kwargs["local_dir"])
                destination.mkdir()
                fixture(destination)
                return str(destination)
            modules = {name: types.ModuleType(name) for name in
                       ("modelscope", "modelscope.hub", "modelscope.hub.snapshot_download")}
            modules["modelscope.hub.snapshot_download"].snapshot_download = snapshot_download
            with patch.dict(sys.modules, modules), \
                 patch("budian.repository.probe_connectivity", return_value=self.sites()):
                result = fetch(c)
            self.assertEqual(result["selected_provider"], "modelscope")
            self.assertEqual(calls[0]["model_id"], "explicit/mc")
            self.assertEqual(calls[0]["revision"], "pinned-release")
