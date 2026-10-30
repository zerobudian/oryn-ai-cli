import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.restore_sources import main


class RestoreSourceTests(unittest.TestCase):
    def fixture(self, root):
        value = b"synthetic source archive"
        part = root / "part.bin"
        part.write_bytes(value)
        digest = hashlib.sha256(value).hexdigest()
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({"sources": [{"archive": "source.tar.gz", "sha256": digest,
            "parts": [{"file": part.name, "bytes": len(value), "sha256": digest}]}]}))
        return manifest, value

    def test_restore_preserves_unrelated_temporary_files_and_refuses_changed_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, value = self.fixture(root)
            output = root / "restored"
            output.mkdir()
            unrelated = output / "source.tar.gz.restoring"
            unrelated.write_bytes(b"belongs to another operation")
            argv = ["restore_sources", "--manifest", str(manifest), "--output-dir", str(output)]
            with patch("sys.argv", argv), patch("builtins.print"):
                main()
                main()  # A matching output is idempotent.
                self.assertEqual((output / "source.tar.gz").read_bytes(), value)
                (output / "source.tar.gz").write_bytes(b"another source")
                with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                    main()
            self.assertEqual(unrelated.read_bytes(), b"belongs to another operation")
            self.assertEqual(list(output.glob(".oryn-restore-*")), [])

    def test_publication_race_never_overwrites_an_output_created_during_restore(self):
        import os
        real_link = os.link
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, _ = self.fixture(root)
            output = root / "restored"
            def race(source, target):
                target.write_bytes(b"created concurrently")
                real_link(source, target)
            argv = ["restore_sources", "--manifest", str(manifest), "--output-dir", str(output)]
            with patch("sys.argv", argv), patch("tools.restore_sources.os.link", side_effect=race):
                with self.assertRaises(FileExistsError):
                    main()
            self.assertEqual((output / "source.tar.gz").read_bytes(), b"created concurrently")
            self.assertEqual(list(output.glob(".oryn-restore-*")), [])
