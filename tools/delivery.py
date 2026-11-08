"""Create or restore tracked source ZIP + full Git bundle; stdlib and Git only."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tomllib
import zipfile


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def git(repo, *args):
    return subprocess.check_output(['git', *args], cwd=repo, text=True, stderr=subprocess.PIPE, timeout=120).strip()


def safe_path(root, name):
    relative = PurePosixPath(name)
    if not name or relative.is_absolute() or '..' in relative.parts or '\\' in name:
        raise ValueError('unsafe delivery path')
    result = (root/name).resolve()
    if not result.is_relative_to(root):
        raise ValueError('delivery path escapes its directory')
    return result


def package(repo, output):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    if git(repo, 'diff', '--name-only') or git(repo, 'diff', '--cached', '--name-only'):
        raise ValueError('commit tracked changes before packaging')
    if git(repo, 'rev-parse', '--is-shallow-repository') != 'false':
        raise ValueError('full Git history required; fetch the complete history before packaging')
    commit = git(repo, 'rev-parse', 'HEAD')
    version = tomllib.loads((repo/'pyproject.toml').read_text())['project']['version']
    if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', version):
        raise ValueError('unsupported delivery version')
    output.mkdir(parents=True, exist_ok=False)
    prefix = f'oryn-ai-cli-{version}/'
    archive = output/f'oryn-ai-cli-{version}-complete.zip'
    git(repo, 'archive', '--format=zip', '--prefix='+prefix, '-o', str(archive), commit)
    with zipfile.ZipFile(archive, 'a', compression=zipfile.ZIP_DEFLATED) as stream:
        files = {entry.filename[len(prefix):]: {'bytes': entry.file_size,
                 'sha256': hashlib.sha256(stream.read(entry)).hexdigest()}
                 for entry in stream.infolist() if not entry.is_dir()}
        manifest = {'version': version, 'commit': commit, 'files': files,
                    'scope': 'Tracked source, original upstream archives and committed packages; no external model weights or native CUDA build.'}
        stream.writestr(prefix+'PACKAGE-MANIFEST.json', json.dumps(manifest, indent=2)+'\n')
    bundle = output/f'oryn-ai-cli-{version}-main.bundle'
    git(repo, 'bundle', 'create', str(bundle), '--all')
    git(repo, 'bundle', 'verify', str(bundle))
    receipt = {'version': version, 'source_commit': commit, 'artifacts': {}}
    for artifact in (archive, bundle):
        checksum = sha(artifact)
        artifact.with_name(artifact.name+'.sha256').write_text(checksum+'  '+artifact.name+'\n')
        receipt['artifacts'][artifact.name] = {'bytes': artifact.stat().st_size, 'sha256': checksum}
    return receipt


def verify(archive, bundle, work, expected_commit=None, git_ref='refs/heads/main', archive_sha=None, bundle_sha=None):
    archive, bundle, work = Path(archive).resolve(), Path(bundle).resolve(), Path(work).resolve()
    if expected_commit is not None and not re.fullmatch('[0-9a-f]{40}', expected_commit):
        raise ValueError('expected commit must be a complete SHA1 commit ID')
    for path, expected in ((archive, archive_sha), (bundle, bundle_sha)):
        if expected is not None and (not re.fullmatch('[0-9a-f]{64}', expected) or sha(path) != expected):
            raise ValueError('delivery artifact SHA256 mismatch')
    if not (git_ref == 'HEAD' or re.fullmatch(r'refs/heads/[A-Za-z0-9_./-]+', git_ref)):
        raise ValueError('only HEAD or an explicit branch ref can be restored')
    work.mkdir(parents=True, exist_ok=False)
    extracted = work/'zip'
    extracted.mkdir()
    with zipfile.ZipFile(archive) as stream:
        entries = stream.infolist()
        if len(entries) > 10000 or sum(e.file_size for e in entries) > 2 * 1024**3:
            raise ValueError('delivery archive exceeds bounded restore limits')
        names = [e.filename for e in entries]
        if len(names) != len(set(names)):
            raise ValueError('duplicate delivery archive entries')
        for entry in entries:
            safe_path(extracted, entry.filename)
            mode = entry.external_attr >> 16
            if stat.S_ISLNK(mode) or entry.file_size > 512 * 1024**2:
                raise ValueError('unsupported delivery archive entry')
        manifests = [n for n in names if n.endswith('/PACKAGE-MANIFEST.json')]
        if len(manifests) != 1 or len(PurePosixPath(manifests[0]).parts) != 2:
            raise ValueError('one top-level delivery manifest required')
        if stream.getinfo(manifests[0]).file_size > 8 * 1024**2:
            raise ValueError('delivery manifest exceeds bounded size')
        manifest = json.loads(stream.read(manifests[0]))
        prefix = manifests[0].removesuffix('PACKAGE-MANIFEST.json')
        files = manifest['files']
        if not isinstance(files, dict) or not files:
            raise ValueError('nonempty delivery file manifest required')
        if {n for n in names if not n.endswith('/')} != {prefix+n for n in files} | {manifests[0]}:
            raise ValueError('archive and manifest file lists differ')
        for name in files:
            safe_path(extracted/prefix, name)
            spec = files[name]
            if (not isinstance(spec, dict) or type(spec.get('bytes')) is not int or spec['bytes'] < 0
                    or not isinstance(spec.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', spec['sha256'])):
                raise ValueError('invalid delivery file metadata')
        for entry in entries:
            target = safe_path(extracted, entry.filename)
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with stream.open(entry) as source, target.open('xb') as dest:
                while chunk := source.read(1024 * 1024):
                    dest.write(chunk)
    source = extracted/prefix
    for name, spec in files.items():
        path = safe_path(source, name)
        if path.stat().st_size != spec['bytes'] or sha(path) != spec['sha256']:
            raise ValueError('restored file size/SHA256 mismatch')
    version = tomllib.loads((source/'pyproject.toml').read_text())['project']['version']
    if version != manifest['version'] or not re.fullmatch('[0-9a-f]{40}', manifest['commit']):
        raise ValueError('delivery version or commit mismatch')
    restored = work/'git'
    restored.mkdir()
    git(restored, 'init', '--quiet')
    git(restored, 'bundle', 'verify', str(bundle))
    git(restored, 'fetch', '--quiet', '--no-tags', str(bundle), git_ref)
    git(restored, 'checkout', '--quiet', '-b', 'restored', 'FETCH_HEAD')
    commit = git(restored, 'rev-parse', 'HEAD')
    if commit != manifest['commit'] or (expected_commit is not None and commit != expected_commit):
        raise ValueError('bundle ref and ZIP commit differ')
    git(restored, 'fsck', '--full', '--strict')
    tracked = set(git(restored, 'ls-files', '-z').rstrip('\0').split('\0'))
    if tracked != set(files) or any(safe_path(restored, n).read_bytes() != safe_path(source, n).read_bytes() for n in files):
        raise ValueError('restored Git tree differs from ZIP')
    upstream = json.loads((source/'upstream/SOURCES.json').read_text())['sources']
    for spec in upstream:
        path = safe_path(source/'upstream', spec['archive'])
        if path.stat().st_size != spec['bytes'] or sha(path) != spec['sha256']:
            raise ValueError('original upstream archive mismatch')
    return {'version': version, 'commit': commit, 'restored_git_ref': git_ref, 'verified_files': len(files),
            'original_upstream_archives': len(upstream), 'git_bundle_verified': True, 'git_fsck_passed': True,
            'zip_and_git_tree_identical': True, 'source_root': str(source),
            'artifact_sha256': {'zip': sha(archive), 'bundle': sha(bundle)},
            'scope': 'Source and history restoration on the current host; dependencies, models, GPU/CUDA/Metal execution and cloud byte verification are separate checks.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='JSON receipt path')
    subs = parser.add_subparsers(dest='command', required=True)
    pack = subs.add_parser('package')
    pack.add_argument('--repo', default=str(Path(__file__).resolve().parents[1]))
    pack.add_argument('--output-dir', required=True, help='New directory; never replaces an existing delivery')
    restore = subs.add_parser('verify')
    restore.add_argument('--zip', required=True)
    restore.add_argument('--bundle', required=True)
    restore.add_argument('--work-dir', required=True, help='New restore directory')
    restore.add_argument('--expected-commit')
    restore.add_argument('--git-ref', default='refs/heads/main')
    restore.add_argument('--zip-sha256')
    restore.add_argument('--bundle-sha256')
    args = parser.parse_args()
    try:
        result = package(args.repo, args.output_dir) if args.command == 'package' else verify(
            args.zip, args.bundle, args.work_dir, args.expected_commit, args.git_ref, args.zip_sha256, args.bundle_sha256)
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
        result = {'status': 'failed', 'error_type': type(exc).__name__, 'detail': str(exc)}
    output = Path(args.output)
    if output.is_symlink():
        parser.error('report output cannot be a symbolic link')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    if result.get('status') == 'failed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
