"""Reassemble source backup parts after SHA-256 verification; no network or dependencies."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(1024 * 1024):
            h.update(data)
    return h.hexdigest()


def filename(value):
    if Path(value).name != value or value in {"", ".", ".."}:
        raise ValueError("backup filenames must not contain paths")
    return value


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    manifest = Path(a.manifest).resolve()
    output = Path(a.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    restored = []
    for spec in json.loads(manifest.read_text())["sources"]:
        target = output / filename(spec["archive"])
        if target.exists():
            if digest(target) != spec["sha256"]:
                raise ValueError("existing output differs; refusing to overwrite")
            restored.append(str(target))
            continue
        parts = []
        for entry in spec["parts"]:
            part = manifest.parent / filename(entry["file"])
            if part.stat().st_size != entry["bytes"] or digest(part) != entry["sha256"]:
                raise ValueError("source part size/hash mismatch")
            parts.append(part)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile("wb", prefix=".oryn-restore-", dir=output, delete=False) as f:
                temporary = Path(f.name)
                for part in parts:
                    with part.open("rb") as source:
                        shutil.copyfileobj(source, f, 1024 * 1024)
                f.flush()
                os.fsync(f.fileno())
            if digest(temporary) != spec["sha256"]:
                raise ValueError("restored source archive hash mismatch")
            # Atomic no-replace publication: an output appearing during
            # reassembly belongs to its creator and must never be overwritten.
            os.link(temporary, target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        restored.append(str(target))
    print(json.dumps({"restored_archives": restored, "sha256_verified": True}, indent=2))


if __name__ == "__main__":
    main()
