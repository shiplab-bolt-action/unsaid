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
