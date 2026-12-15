# Adaption プラットフォームの確認メモ

2026-12-14 時点で公式ドキュメントを確認した内容の要約です。
**仕様は変わるので、学習前に `client.autoscientist.list_models()` で実物を確認すること。**

参考:
- https://docs.adaptionlabs.ai/
- https://docs.adaptionlabs.ai/autoscientist-quickstart/
- https://docs.adaptionlabs.ai/autoscientist/supported-models/
- https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/
- https://docs.adaptionlabs.ai/autoscientist/download-the-model/

## 基本

- Python SDK のみ（`pip install "adaption>=0.7.0"`）。REST API も同じ形。
- 認証は `ADAPTION_API_KEY` 環境変数。API キーはアプリの Settings → API keys で発行。
- 2 つのプロダクトがある。
  - **Adaptive Data**: データを解析して completion を改善・拡張する
  - **AutoScientist**: データ拡張・学習・評価・ハイパーパラメータ調整を反復する

## 今回の使い方（重要）

- **Adaptive Data を経由しない。** `processing_mode="raw"` で instruction / response を直接投入する。
  Adaptive Data は completion を書き換えるため、プログラムで計算した正解ラベルが壊れる。
- `column_mapping={"prompt": "instruction", "completion": "response"}` を指定する。

```python
dataset = client.datasets.upload_file(
    "train.jsonl", processing_mode="raw",
    column_mapping={"prompt": "instruction", "completion": "response"},
)
# 取り込みは非同期。datasets.get_status() で row_count が出るまで待つ
```

## データ量の要件

| 項目 | 値 |
|---|---|
| SFT（instruction）の最低行数 | **1,000** |
| 品質目標として推奨される行数 | **20,000** |
| 汎用データの混合比率（推奨） | **40%**（catastrophic forgetting 対策） |
| alignment（DPO）の最低ペア数 | 12,000 |

汎用データは `augmentation_general_rows` で足せる。ドメイン行数 D に対して
`general = ceil(0.4 * D / 0.6)` が 40% になる（`scripts/train_adaption.py` で自動計算）。

## ベースモデル（SFT 対応・抜粋）

| model ID | サイズ | 最低行数 | reasoning 学習 |
|---|---|---|---|
| `Qwen/Qwen3.5-0.8B` | 0.8B | 1,000 | – |
| `Qwen/Qwen3.5-4B` | 4B | 1,000 | 可 |
| `Qwen/Qwen3.5-9B` | 9B | 1,000 | – |
| `google/gemma-3-4b-it` | 4B | 1,000 | – |
| `meta-llama/Llama-3.2-3B-Instruct` | 3B | 1,000 | – |
| `openai/gpt-oss-20b` | 20B | 1,000 | 可 |
| `google/gemma-4-31B-it` | 31B | 10,000 | 可 |

- モデルを省略すると AutoScientist が自動選択する。実物は `list_models()` で確認。
- `batch_size` はモデルごとに 1 つの値しか許されない。`"max"`（既定）のまま触らない。
- 31B 以上・Qwen 35B 以上・NVIDIA 系は最低 10,000 行。

## 実行

```python
run = client.autoscientist.create(
    dataset_id=dataset_id,
    model="Qwen/Qwen3.5-4B",
    training_method="instruction",
    max_iterations=2,          # 1〜5
    augmentation_general_rows=general,
    idempotency_key="...",
)
run = client.autoscientist.wait_for_completion(run.id)  # 既定タイムアウト 4 時間
print(run.best_win_rate, run.iterations_completed)
```

- ループは `target_win_rate` に到達するか `max_iterations` を使い切ると止まる。
- `succeeded` はどちらの理由でも返るので、`best_win_rate` を確認する。
- `wait_for_completion` のタイムアウトは待つのをやめるだけで、学習は止まらない。

## 学習結果の受け取り

- `run.download_available` が true なら `client.autoscientist.with_streaming_response.download(run_id)` で
  **tar アーカイブ**が落ちてくる。拡張子は `.tgz` だが中身は **zstd 圧縮**だった（2026-12-15 実測）。
  `tar xf` なら自動判定できるが、Python の `tarfile` はそのままでは開けない。中身は LoRA の場合
  `adapter_config.json` / `adapter_model.safetensors` / `tokenizer.json` / `trainer_state.json`。
- ベストイテレーションのチェックポイントであり、最終イテレーションとは限らない。
- **学習済みモデルをホストしてくれる API はドキュメント上見当たらない。** 配信は自前
  （vLLM で `--enable-lora`、または llama.cpp などでアダプタをマージ）になる。
  Colab T4 の実測では `--enable-lora` は初期化に失敗したので、`colab/merge_lora.py` で
  ベースにマージして `--enforce-eager` 付きで配信した。詳細は `results/README.md`。
- Inference Stacks / Responses API のモデル一覧にファインチューニング済みモデルは載っていない。

## 評価と賞

- `best_win_rate` は **プラットフォーム内部の holdout でベースモデルに勝った割合**。
  データセット由来の評価なので、Unsaid Bench の実測値とは別物。混ぜて表示しない。
- リーダーボードの勝率と独自ベンチマークの結果は、別々に記録して別々に説明する。

## 未確認・注意

- **クレジット消費量の見積り API が AutoScientist には見当たらない。**
  Adaptive Data は `datasets.adapt(..., estimate=True)` で見積もれるが、AutoScientist は
  小さなデータで 1 回回して実測するのが確実。追加課金は事前に合意する。
- 無料枠の上限、同時実行数、キュー待ち時間は未確認。
- モデル一覧は API キーによって異なる可能性がある。
