# results

Unsaid Bench の評価結果を置く。**実際に測定した値だけを入れる。**

現時点（2026-12-14）でモデルの学習・推論はまだ実施していないため、数値ファイルは存在しない。
推測値や仮の数値を置かないこと。

## ファイル

| ファイル | 内容 |
|---|---|
| `baseline.json` | ベースモデル（`Qwen/Qwen3.5-4B`）の実測 |
| `baseline-prompted.json` | プロンプトを調整したベースモデルの実測 |
| `finetuned.json` | Adaption で SFT したモデルの実測 |
| `frontier.json` | 高性能な汎用 LLM の実測（比較用） |
| `adaption-run.json` | AutoScientist の run 情報（`best_win_rate` など） |

## 作り方

```bash
uv run python scripts/predict.py \
    --input data/test.full.jsonl \
    --output results/pred-finetuned.jsonl \
    --base-url http://localhost:8000/v1 \
    --model unsaid

uv run python scripts/evaluate.py \
    --gold data/test.full.jsonl \
    --predictions results/pred-finetuned.jsonl \
    --out results/finetuned.json \
    --model "Qwen3.5-4B + Unsaid LoRA"
```

## 注意

- `best_win_rate`（AutoScientist のリーダーボード指標）と `finetuned.json` の
  Accuracy / Macro-F1 は**別の指標**。同じ表に並べない。
- 評価していないモデルの欄は空欄にする。推定値で埋めない。
