"""計算本体と可視化・解析が分離されていることの確認．"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def _modules_after(code: str) -> set[str]:
    out = subprocess.run([sys.executable, "-c", code + "\nimport sys; print(' '.join(sys.modules))"],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    return set(out.stdout.split())


def test_core_does_not_import_matplotlib():
    mods = _modules_after("import caevac.model, caevac.io, caevac.scan, caevac.cli")
    assert "matplotlib" not in mods


def test_analysis_does_not_import_core():
    pytest.importorskip("matplotlib")
    mods = _modules_after("import analysis.load, analysis.plots, analysis.animate")
    assert not any(m == "caevac" or m.startswith("caevac.") for m in mods)
