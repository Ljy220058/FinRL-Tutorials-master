import runpy
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_ENTRYPOINT = PROJECT_ROOT / "scripts" / "run_pipeline.py"


def test_legacy_run_pipeline_is_deprecation_guard(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(LEGACY_ENTRYPOINT)])
    modules_before = set(sys.modules)

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(str(LEGACY_ENTRYPOINT), run_name="__main__")

    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert "deprecated" in captured.err.lower() or "弃用" in captured.err
    assert "python scripts/run_experiment.py --config <config.yaml>" in captured.err

    newly_imported = set(sys.modules) - modules_before
    legacy_pipeline_modules = {"src.env", "src.models", "torch", "yaml"}
    assert newly_imported.isdisjoint(legacy_pipeline_modules)
