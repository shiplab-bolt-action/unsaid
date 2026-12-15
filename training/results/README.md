# results

Unsaid Bench の評価結果を置く。**実際に測定した値だけを入れる。**

## 測定済み（2026-12-15）

`gemma-4-31b-it`（Adaption ホステッド、比較用の高性能 LLM）をテスト 2,502 件で測定。

| 指標 | 値 |
|---|---:|
| Accuracy | 0.6563 |
| Macro-F1 | 0.5602 |
| Gap Detection Recall | 0.6090 |
| False Positive Rate | 0.1241 |
| Evidence Accuracy | 0.6392 |
| Unsupported Decision Rate | 0.0000 |
| Structured Output Validity | 0.9460 |
| Latency (mean / p95) | 1973 ms / 3186 ms |

クラス別 F1: RESOLVED 0.796 / OUT_OF_SCOPE 0.716 / MISSING 0.577 / CONFLICT 0.406 / AMBIGUOUS 0.306。

学習済みモデル（`Qwen3.5-4B` + Unsaid LoRA）は未測定。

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
