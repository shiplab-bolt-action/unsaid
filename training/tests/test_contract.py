"""アプリ側 ``inference.py`` との契約テスト。

学習データとモデル出力が、アプリのバリデータを通ることを保証する。
片側だけ変更して壊れるのを防ぐためのテスト。
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import inference  # noqa: E402

from unsaid_training.build import BuildConfig, build_samples  # noqa: E402
from unsaid_training.prompts import APP_SUFFIX, APP_SYSTEM  # noqa: E402
from unsaid_training.schema import ModelOutput, validate_output  # noqa: E402


def test_system_prompt_matches_app():
    assert inference.SYSTEM == APP_SYSTEM


def test_optimized_suffix_matches_app():
    assert APP_SUFFIX in inspect.getsource(inference.infer)


def test_generated_outputs_pass_app_validator():
    samples = build_samples(
        BuildConfig(seed=3, families=8, scenarios_per_kb=4, mutations_per_kb=1)
    )
    assert samples
    for sample in samples:
        inference.validate(sample.output.model_dump(mode="json"), sample.input.policies)


def test_input_shape_matches_app_prompt():
    samples = build_samples(
        BuildConfig(seed=3, families=4, scenarios_per_kb=3, mutations_per_kb=1)
    )
    for sample in samples:
        payload = sample.input.model_dump(mode="json")
        assert set(payload) == {"action", "policies", "scope", "facts"}
        assert isinstance(payload["policies"], dict)
        assert all(isinstance(v, str) for v in payload["policies"].values())


def test_output_contract_rejections_match_app():
    policies = {"R1": "30日以内なら返品できる。"}
    base = {
        "status": "RESOLVED",
        "category": "",
        "related_policies": ["R1"],
        "missing_information": "",
        "clarification_question": "",
    }

    def app_rejects(payload: dict) -> bool:
        try:
            inference.validate(payload, policies)
        except ValueError:
            return True
        return False

    def eval_rejects(payload: dict) -> bool:
        try:
            validate_output(ModelOutput.model_validate(payload), policies)
        except Exception:  # noqa: BLE001 - 契約違反は例外の種類を問わない
            return True
        return False

    assert not app_rejects(base)
    assert not eval_rejects(base)
    cases = [
        {**base, "related_policies": ["R2"]},
        {**base, "related_policies": ["R1", "R1"]},
        {**base, "category": "x" * 501},
        {**base, "missing_information": "x" * 501},
        {**base, "clarification_question": "q" * 501},
    ]
    for payload in cases:
        assert app_rejects(payload), payload
        assert eval_rejects(payload), payload
