"""Run provenance: git commit, dirty flag, full command line, torch version. Captured once per process; never raises.

git_dirty only looks at the code that can change a result (CODE_PATHS). Output / scratch / doc folders (results/, .scratch/,
.claude/, docs/, *.md) are NOT in the pathspec, so a runner writing its own results never makes the tree look dirty.
Untracked files inside CODE_PATHS do count (a new, uncommitted module is a code change); __pycache__ is git-ignored.
"""
import subprocess, sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_PATHS = ("dpm", "scripts", "tests", "data", "pyproject.toml")
META_KEYS = ("git_sha", "git_dirty", "argv", "torch_version")


def _git(*args):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip())
    return r.stdout


@lru_cache(maxsize=1)
def capture():
    """dict(git_sha, git_dirty, argv, torch_version); git fields are None when git / the repo is unavailable."""
    try:
        sha = _git("rev-parse", "HEAD").strip() or None
    except Exception:
        sha = None
    dirty = None
    if sha:
        try:
            dirty = bool(_git("status", "--porcelain", "--untracked-files=normal", "--", *CODE_PATHS).strip())
        except Exception:
            dirty = None
    try:
        import torch
        tv = str(torch.__version__)
    except Exception:
        tv = None
    return dict(git_sha=sha, git_dirty=dirty, argv=list(sys.argv), torch_version=tv)


def strip_meta(d):
    """Copy of a result row / summary without the provenance keys (for exact comparisons against golden values)."""
    return {k: v for k, v in d.items() if k not in META_KEYS}


def footer():
    """One-line HTML comment for markdown reports."""
    m = capture()
    return f"<!-- provenance: git_sha={m['git_sha']} git_dirty={m['git_dirty']} argv={' '.join(m['argv'])} torch={m['torch_version']} -->"
