"""Rebuild distribution files with installed setuptools; does not compile CUDA."""
from pathlib import Path
import compileall
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    if not compileall.compile_dir(root / "budian", quiet=1):
        raise SystemExit("bytecode compilation failed")
    subprocess.run([sys.executable, str(root / "tools/run_tests.py"),
                    "--summary", str(root / "dist/build-tests.json")], cwd=root, check=True)
    subprocess.run([sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "--no-build-isolation", "--wheel-dir", "dist"],
                   cwd=root, check=True)
    subprocess.run([sys.executable, "-c", "import setuptools.build_meta as b; b.build_sdist('dist')"], cwd=root, check=True)


if __name__ == "__main__":
    main()
