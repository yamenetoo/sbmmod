"""Fetch a repository (GitHub URL or local path) into a work directory."""
from __future__ import annotations

import os
import re
import shutil
import subprocess


def parse_repo(spec: str):
    m = re.match(r"(?:https?://github\.com/|git@github\.com:)?([\w.-]+)/([\w.-]+?)(?:\.git)?/?$", spec)
    return (m.group(1), m.group(2)) if m else (None, None)


def fetch(spec: str, dest: str, ref: str | None = None, depth: int = 1) -> dict:
    """spec: local directory, or 'owner/repo', or a full git URL."""
    if os.path.isdir(spec):
        if os.path.exists(dest):
            shutil.rmtree(dest)
        shutil.copytree(spec, dest, ignore=shutil.ignore_patterns("build", ".git"))
        return dict(source="local", path=dest, commit=None)
    owner, repo = parse_repo(spec)
    url = spec if spec.startswith(("http", "git@")) else f"https://github.com/{owner}/{repo}.git"
    if os.path.exists(dest):
        shutil.rmtree(dest)
    cmd = ["git", "clone", "--depth", str(depth)] + (["--branch", ref] if ref else []) + [url, dest]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"git clone failed: {p.stderr.strip()[:500]}")
    sha = subprocess.run(["git", "-C", dest, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return dict(source="git", path=dest, commit=sha, url=url)
