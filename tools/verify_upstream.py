"""Verify preserved upstream source against every regular file in the pinned archive."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    archive, root = Path(a.archive), Path(a.source).resolve()
    if sha_file(archive) != a.sha256:
        raise ValueError("upstream archive hash mismatch")
    checked, differences = 0, []
    with tarfile.open(archive) as t:
        for member in t:
            if not member.isfile():
                continue
            relative = PurePosixPath(*PurePosixPath(member.name).parts[1:])
            file = (root / str(relative)).resolve()
            if not file.is_relative_to(root):
                raise ValueError("unsafe archive path")
            checked += 1
            with t.extractfile(member) as stream:
                original = hashlib.sha256(stream.read()).hexdigest()
            if not file.is_file() or sha_file(file) != original:
                differences.append(str(relative))
    Path(a.output).write_text(json.dumps({"archive_sha256":a.sha256,"regular_files_checked":checked,
        "modified_or_missing_original_files":differences,"source_unchanged":not differences,
        "note":"untracked build caches are allowed; no original platform/kernel source file may change"},indent=2))
    if differences:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
