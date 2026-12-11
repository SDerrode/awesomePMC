"""Public-export filter of ``scripts/publish_github.py`` (audit 2026-12 #4).

Runs git only in a throw-away repository under ``tmp_path``.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "publish_github", Path(__file__).resolve().parents[2] / "scripts" / "publish_github.py")
pg = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pg)

PRIVATE = ["AUDIT.md", "Audit_new.md", "report/AUDIT_SUB.md", "note/a.tex", "notes/draft.tex",
           "report/Notes/x.md", "docs/x.tex"]
PUBLIC = ["README.md", "apidoc/index.md", "report/run.py", "pmcprg/tests/test_audit_2026_12.py",
          "pmcprg/tests/test_quickstart_notebook.py", "examples/notebook.ipynb", "apidoc/docs/x.md"]


def test_leak_regex():
    assert [p for p in PRIVATE + PUBLIC if pg.is_private(p)] == PRIVATE
    assert pg.is_private("DOCS/y.tex") and pg.is_private("NOTE/z")


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_pathspecs_match_regex(tmp_path):
    def git(*a):
        return subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True,
                              text=True).stdout
    git("init", "-q")
    for p in PRIVATE + PUBLIC:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text("x")
    git("add", "-f", ".")
    hit = git("ls-files", "--", *pg.PRIVATE_PATHSPECS).split()
    assert sorted(hit) == sorted(PRIVATE)
