#!/usr/bin/env python3
"""Fetch the DeepFilterNet GGUF models from Hugging Face.

The artifacts are not tracked in git. They are published at
  https://huggingface.co/lainlives/deepfilternet-gguf

Strategy:
  1. if the files already exist locally (and are non-trivial), do nothing
     unless --force is given
  2. try the `hf` CLI (or `huggingface-cli`) on PATH
  3. otherwise create a throw-away virtualenv, install huggingface_hub there and
     use that (the venv is not added to the project)
"""

import argparse
import os
import shutil
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REPO = "lainlives/deepfilternet-gguf"
PANELS = ("dfn1", "dfn2", "dfn3")
QUANTS = ("f32", "f16", "bf16", "q8_0", "q4_1")
MIN_BYTES = 1_000_000  # anything smaller is a pointer/LFS stub


def expected_files():
    return [f"{p}-{q}.gguf" for p in PANELS for q in QUANTS]


def have_all(out_dir, files):
    missing = []
    for name in files:
        path = os.path.join(out_dir, name)
        if not os.path.exists(path) or os.path.getsize(path) < MIN_BYTES:
            missing.append(name)
    return missing


def run(cmd, **kwargs):
    print("  $ " + " ".join(cmd))
    return subprocess.run(cmd, check=False, **kwargs)


def hf_binary():
    for name in ("hf", "huggingface-cli"):
        path = shutil.which(name)
        if path:
            return path
    return None


def download_with(cli, repo, out_dir, files):
    os.makedirs(out_dir, exist_ok=True)
    cmd = [cli, "download", repo, "--local-dir", out_dir]
    for f in files:
        cmd += ["--include", f]
    return run(cmd).returncode == 0


def download_with_venv(repo, out_dir, files):
    venv = os.path.join(REPO_ROOT, ".venv-hf")
    py = os.path.join(venv, "bin", "python") if os.name != "nt" else os.path.join(venv, "Scripts", "python.exe")
    if not os.path.exists(py):
        print(f"  creating disposable venv at {venv}")
        if run([sys.executable, "-m", "venv", venv]).returncode != 0:
            return False
    if run([py, "-m", "pip", "install", "--quiet", "huggingface_hub"]).returncode != 0:
        return False
    os.makedirs(out_dir, exist_ok=True)
    code = (
        "import sys; from huggingface_hub import hf_hub_download; "
        "repo=sys.argv[1]; out=sys.argv[2]; "
        "[hf_hub_download(repo_id=repo, filename=f, local_dir=out) for f in sys.argv[3:]]"
    )
    return run([py, "-c", code, repo, out_dir, *files]).returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "model", "gguf"))
    ap.add_argument("--files", nargs="*", default=None, help="subset of files to fetch")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check", action="store_true", help="only report what is missing")
    args = ap.parse_args()

    files = args.files or expected_files()
    missing = files if args.force else have_all(args.out, files)
    if not missing:
        print(f"all {len(files)} files present in {args.out}")
        return 0
    if args.check:
        print(f"missing ({len(missing)}): " + ", ".join(missing))
        return 0

    print(f"fetching {len(missing)} file(s) from {args.repo} into {args.out}")
    cli = hf_binary()
    ok = False
    if cli:
        ok = download_with(cli, args.repo, args.out, missing)
    if not ok:
        print("  hf CLI unavailable or failed, trying a disposable venv")
        ok = download_with_venv(args.repo, args.out, missing)
    if not ok:
        print("ERROR: could not download the models; fetch them manually from")
        print(f"  https://huggingface.co/{args.repo}")
        return 1

    still = have_all(args.out, files)
    if still:
        print("ERROR: still missing: " + ", ".join(still))
        return 1
    print(f"ok: {len(files)} files in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())