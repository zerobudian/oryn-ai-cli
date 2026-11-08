import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile

from tools.delivery import package, verify
from tools.validate_installed import artifact_paths


class DeliveryTests(unittest.TestCase):
    def test_artifact_selection_is_explicit_and_never_hides_partial_dist(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            release = root/'delivery/1.0.0'
            release.mkdir(parents=True)
            names = ['oryn_ai_cli-1.0.0-py3-none-any.whl', 'oryn_ai_cli-1.0.0.tar.gz']
            for name in names:
                (release/name).write_bytes(b'fixture')
            self.assertEqual(artifact_paths(root, '1.0.0'), tuple(release/n for n in names))
            (root/'dist').mkdir()
            with self.assertRaises(ValueError):
                artifact_paths(root, '1.0.0')
            self.assertEqual(artifact_paths(root, '1.0.0', release), tuple(release/n for n in names))

    def fixture(self, root):
        repo = root/'repo'
        repo.mkdir()
        (repo/'pyproject.toml').write_text('[project]\nversion="1.0.0"\n')
        (repo/'LICENSE').write_text('fixture license')
        (repo/'upstream').mkdir()
        data = b'fixture upstream archive'
        (repo/'upstream/source.tar.gz').write_bytes(data)
        (repo/'upstream/SOURCES.json').write_text(json.dumps({'sources': [
            {'archive':'source.tar.gz', 'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}]}))
        for args in (['init','--quiet','--initial-branch=main'], ['add','.'],
                     ['-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','--quiet','-m','fixture']):
            subprocess.run(['git',*args],cwd=repo,check=True,capture_output=True,timeout=10)
        result = package(repo, root/'package')
        return repo, result, root/'package/oryn-ai-cli-1.0.0-complete.zip', root/'package/oryn-ai-cli-1.0.0-main.bundle'

    def test_real_git_bundle_and_zip_restore_without_overwriting_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, receipt, archive, bundle = self.fixture(root)
            result = verify(archive, bundle, root/'restored', receipt['source_commit'],
                            archive_sha=receipt['artifacts'][archive.name]['sha256'])
            self.assertEqual(result['verified_files'], 4)
            self.assertTrue(result['zip_and_git_tree_identical'])
            with self.assertRaises(FileExistsError):
                verify(archive, bundle, root/'restored')
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                verify(archive, bundle, root/'wrong-sha', archive_sha='0'*64)
            with self.assertRaisesRegex(ValueError, 'commit differ'):
                verify(archive, bundle, root/'wrong-commit', '0'*40)

    def test_zip_traversal_and_tampering_are_rejected_before_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, _, archive, bundle = self.fixture(root)
            evil = root/'evil.zip'
            with zipfile.ZipFile(evil, 'w') as z:
                z.writestr('../outside', b'bad')
            with self.assertRaisesRegex(ValueError, 'unsafe'):
                verify(evil, bundle, root/'evil-restore')
            self.assertFalse((root/'outside').exists())
            damaged = root/'damaged.zip'
            with zipfile.ZipFile(archive) as source, zipfile.ZipFile(damaged, 'w') as dest:
                for name in source.namelist():
                    dest.writestr(name, b'modified' if name.endswith('/LICENSE') else source.read(name))
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                verify(damaged, bundle, root/'damaged-restore')
