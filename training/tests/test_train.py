"""学習開始前の安全装置のテスト。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from unsaid_training.validate import dataset_digest

TRAIN = Path(__file__).resolve().parents[1] / "train.py"
VALID_ROW = 'instruction,response\n"{""action"": ""return""}","{""status"": ""OUT_OF_SCOPE""}"\n'


def _load_train():
    spec = importlib.util.spec_from_file_location("unsaid_train_script", TRAIN)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clean_report() -> dict:
    return {
        "total": 1,
        "by_split": {"train": {"OUT_OF_SCOPE": 1}},
        "by_lang": {"en": 1},
        "by_mutation": {"base": 1},
        "by_origin": {"bva": 1},
        "exact_duplicates": {"count": 0},
        "near_duplicates": {"count": 0, "cross_split_count": 0},
        "lineage_leaks": {"count": 0},
        "family_leaks": {"count": 0},
        "render_fidelity": {"violations": 0},
        "schema_invalid": {"count": 0},
        "label_balance": {"train": {"OUT_OF_SCOPE": 1.0}},
        "missing_statuses": [],
    }


def _write_dataset(
    data_dir: Path,
    report: dict | None,
    *,
    csv_text: str = VALID_ROW,
    attach_hash: bool = True,
) -> str:
    files = {}
    for split in ("train", "validation", "test"):
        split_csv = data_dir / f"{split}.csv"
        split_csv.write_text(csv_text if split == "train" else VALID_ROW, encoding="utf-8")
        files[split] = {"sha256": hashlib.sha256(split_csv.read_bytes()).hexdigest()}
    digest = files["train"]["sha256"]
    manifest = {"total": 1, "files": files}
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if report is not None:
        payload = dict(report)
        if attach_hash:
            payload.setdefault("dataset_sha256", dataset_digest(manifest))
        (data_dir / "validation_report.json").write_text(json.dumps(payload), encoding="utf-8")
    return digest


def test_validate_training_data_accepts_clean_report(tmp_path: Path) -> None:
    module = _load_train()
    digest = _write_dataset(tmp_path, _clean_report())
    assert module.validate_training_data(tmp_path) == digest


def test_validate_training_data_rejects_missing_or_fatal_report(tmp_path: Path) -> None:
    module = _load_train()
    _write_dataset(tmp_path, None)
    with pytest.raises(SystemExit, match="validation report missing"):
        module.validate_training_data(tmp_path)

    bad = _clean_report()
    bad["near_duplicates"]["cross_split_count"] = 1
    _write_dataset(tmp_path, bad)
    with pytest.raises(SystemExit, match="validation failed"):
        module.validate_training_data(tmp_path)


def test_validate_training_data_rejects_incomplete_or_stale_report(tmp_path: Path) -> None:
    module = _load_train()
    _write_dataset(tmp_path, {"total": 1}, attach_hash=False)
    with pytest.raises(SystemExit, match="validation failed"):
        module.validate_training_data(tmp_path)

    stale = _clean_report()
    stale["dataset_sha256"] = "wrong"
    _write_dataset(tmp_path, stale, attach_hash=False)
    with pytest.raises(SystemExit, match="does not match dataset manifest"):
        module.validate_training_data(tmp_path)


def test_validate_training_data_rejects_empty_csv(tmp_path: Path) -> None:
    module = _load_train()
    _write_dataset(tmp_path, _clean_report(), csv_text="instruction,response\n")
    with pytest.raises(SystemExit, match="Training data is empty"):
        module.validate_training_data(tmp_path)

    _write_dataset(tmp_path, _clean_report(), csv_text="instruction,response\n,\n")
    with pytest.raises(SystemExit, match="empty row"):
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
