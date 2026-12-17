"""学習開始前の安全装置のテスト。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

TRAIN = Path(__file__).resolve().parents[1] / "train.py"


def _load_train():
    spec = importlib.util.spec_from_file_location("unsaid_train_script", TRAIN)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_dataset(data_dir: Path, report: dict | None) -> str:
    train_csv = data_dir / "train.csv"
    train_csv.write_text("instruction,response\n", encoding="utf-8")
    digest = hashlib.sha256(train_csv.read_bytes()).hexdigest()
    (data_dir / "manifest.json").write_text(
        json.dumps({"files": {"train": {"sha256": digest}}}), encoding="utf-8"
    )
    if report is not None:
        (data_dir / "validation_report.json").write_text(json.dumps(report), encoding="utf-8")
    return digest


def test_validate_training_data_accepts_clean_report(tmp_path: Path) -> None:
    module = _load_train()
    report = {
        "total": 1,
        "exact_duplicates": {"count": 0},
        "near_duplicates": {"cross_split_count": 0},
        "lineage_leaks": {"count": 0},
        "family_leaks": {"count": 0},
        "render_fidelity": {"violations": 0},
        "schema_invalid": {"count": 0},
        "missing_statuses": [],
    }
    digest = _write_dataset(tmp_path, report)
    assert module.validate_training_data(tmp_path) == digest


def test_validate_training_data_rejects_missing_or_fatal_report(tmp_path: Path) -> None:
    module = _load_train()
    _write_dataset(tmp_path, None)
    with pytest.raises(SystemExit, match="validation report missing"):
        module.validate_training_data(tmp_path)

    bad = {
        "total": 1,
        "exact_duplicates": {"count": 0},
        "near_duplicates": {"cross_split_count": 1},
        "lineage_leaks": {"count": 0},
        "family_leaks": {"count": 0},
        "render_fidelity": {"violations": 0},
        "schema_invalid": {"count": 0},
        "missing_statuses": [],
    }
    _write_dataset(tmp_path, bad)
    with pytest.raises(SystemExit, match="validation failed"):
        module.validate_training_data(tmp_path)


def test_build_dataset_exits_nonzero_on_fatal_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_dataset.py"
    spec = importlib.util.spec_from_file_location("unsaid_build_dataset_script", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    real_validate = module.validate

    def bad_validate(samples):
        report = real_validate(samples)
        report["exact_duplicates"]["count"] = 1
        return report

    monkeypatch.setattr(module, "validate", bad_validate)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--families", "1", "--out", str(tmp_path)])
    assert module.main() == 1
    assert (tmp_path / "validation_report.json").is_file()
