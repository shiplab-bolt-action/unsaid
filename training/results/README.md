# results

Unsaid Bench の評価結果を置く。**実際に測定した値だけを入れる。**

## 3 モデル比較（2026-12-17 更新、同一 600 行）

2026-12-17 に Ground Truth Engine を修正してデータセットを再生成し、
`(言語, 正解ラベル)` で層化抽出した 600 行（`data/test.sub600.jsonl`、ja/en 各 300）で
3 モデルを比べた。Qwen は vLLM（Colab T4）で再推論、gemma は全件の推論結果から
新しいサブセットの行を抜き出して再採点した。プロンプト・温度・最大トークンは共通。

| 指標 | gemma-4-31b-it | Qwen3.5-4B (base) | Qwen3.5-4B + Unsaid LoRA |
|---|---:|---:|---:|
| Accuracy | **0.6450** | 0.2400 | 0.2400 |
| Macro-F1 | **0.5633** | 0.1784 | 0.1757 |
| Weighted-F1 | **0.6590** | 0.2572 | 0.2576 |
| Gap Detection Recall | 0.5833 | 0.7183 | 0.7222 |
| Gap False Positive Rate | **0.1449** | 0.5507 | 0.5435 |
| Evidence Accuracy（全件） | **0.6050** | 0.1550 | 0.1533 |
| Evidence Precision（全件） | **0.6986** | 0.4047 | 0.4050 |
| Evidence Recall（全件） | 0.8611 | 0.9288 | 0.9288 |
| Evidence Accuracy（有効な予測のみ） | **0.6436** | 0.1629 | 0.1608 |
| Unsupported Decision Rate | 0.0000 | 0.0000 | 0.0000 |
| Structured Output Validity | 0.9400 | 0.9517 | **0.9533** |
| Parse Error Rate | 0.0600 | 0.0483 | 0.0467 |

クラス別 F1（RESOLVED / MISSING / CONFLICT / AMBIGUOUS / OUT_OF_SCOPE）

| モデル | RESOLVED | MISSING | CONFLICT | AMBIGUOUS | OUT_OF_SCOPE |
|---|---:|---:|---:|---:|---:|
| gemma-4-31b-it | 0.7876 | 0.5597 | 0.4048 | 0.3810 | 0.6833 |
| Qwen3.5-4B (base) | 0.4743 | 0.0518 | 0.2500 | 0.1157 | 0.0000 |
| Qwen3.5-4B + Unsaid LoRA | 0.4777 | 0.0518 | 0.2340 | 0.1151 | 0.0000 |

### 読み取れること

- **4B は 5 分類が成立していない。** 予測の約 55%（base 331/600、LoRA 333/600）が
  AMBIGUOUS に寄り、OUT_OF_SCOPE は 1 件も出さない。そのため gap_detection_recall は
  高い（0.72）のに gap_false_positive_rate も高い（0.54）。「迷ったら AMBIGUOUS」に
  collapse している。
- **SFT（1 iteration / 100 step）は挙動を変えていない。** Accuracy は同じ 0.2400、
  Macro-F1 は −0.0027、予測分布もほぼ同じ。Adaption 側の `best_win_rate` 0.3032
  （ベースに勝った割合）と整合する。この run のアダプタはベースを上回っていない。
- **gemma-4-31b-it（31B）は別次元。** 5 クラスすべてを出し分け、根拠の一致率（有効な
  予測のみ）も 0.64。根拠なしの断定は 0 件。
- 構造化出力の遵守率は 4B がやや上（0.95 vs 0.94）。**JSON は書けるが判断ができない**、
  という切り分けになる。
- 無効な予測は Accuracy・Evidence Accuracy（全件）・Evidence Recall（全件）で誤り /
  欠落として数える。有効な予測だけに限定した値は `evidence_*_valid_only` に分けて
  保存している。

### 配信時の注意（実測で踏んだ罠）

- `--enable-lora` は T4 で `EngineCore initialization failed` になる。LoRA は
  `colab/merge_lora.py` でベースに畳み込んでから配信した。
- `--enforce-eager` を付けないと CUDA Graph の確保で OOM。
- 再起動前に残った `VLLM::EngineCore` を落とさないと、次の起動が OOM で落ちる。
- **`chat_template_kwargs: {"enable_thinking": false}` が必須。** 既定（thinking 有効）だと
  600/600 件が `Thinking Process: ...` の途中で `max_tokens` に達し、JSON が 1 件も出ない。
  評価クライアントは `--extra-body` でリクエストごとに渡し、**アプリ（`inference.py`）は
  `chat_template_kwargs` を送らないので、サーバ側で
  `--default-chat-template-kwargs '{"enable_thinking": false}'` を付ける**（vLLM 0.35 で確認）。
  この設定で `inference.infer` からマージ済みモデルへ 3 件推論し、アプリ側バリデータを
  通ることを確認済み。
- 失敗した thinking 有効時の予測は `results/` に残していない（測定値として扱わない）。

### latency について

`qwen3.5-4b-*.sub600.json` の `latency_ms`（mean 28〜35 秒）は、T4 1 枚で
同時 64 リクエストを捌いたときの**キュー待ち込み**の値。ホステッド API の
gemma（mean 1.9 秒）とは同じ土俵ではないので、表に出していない。

## 参考: gemma-4-31b-it の全 2,502 行

再生成したテストセット（2,502 行）で採点し直した値。

| 指標 | 値 |
|---|---:|
| Accuracy | 0.6559 |
| Macro-F1 | 0.5582 |
| Gap Detection Recall | 0.6114 |
| False Positive Rate | 0.1351 |
| Evidence Accuracy（全件） | 0.6075 |
| Evidence Accuracy（有効な予測のみ） | 0.6422 |
| Unsupported Decision Rate | 0.0000 |
| Structured Output Validity | 0.9460 |
| Parse Error Rate | 0.0540 |
| Latency (mean / p95) | 1973 ms / 3186 ms |

600 行の値（0.6450 / 0.5633）とほぼ一致するので、サブセットは全件の代用として使える。

## ファイル

| ファイル | 内容 |
|---|---|
| `gemma-4-31b-it.json` | gemma-4-31b-it、テスト全 2,502 行 |
| `gemma-4-31b-it.sub600.json` | 同上、層化サブセット 600 行（全件予測から抽出） |
| `qwen3.5-4b-base.sub600.json` | Qwen3.5-4B（学習前）、600 行 |
| `qwen3.5-4b-unsaid.sub600.json` | Qwen3.5-4B + Unsaid LoRA、600 行 |
| `../adaption/run.json` | AutoScientist の run（`best_win_rate` など） |

## 作り方

```bash
# 1. データセットと層化サブセットを作る（id の sha256 順なので何度でも同じ行）
uv run python scripts/build_dataset.py
uv run python scripts/make_eval_subset.py

# 2. 同じサーバで推論する（学習後は --model /content/merged など、配信名を変える）
uv run python scripts/predict.py \
    --input data/test.sub600.jsonl \
    --output results/pred-unsaid600.jsonl \
    --base-url http://localhost:8000/v1 \
    --model /content/merged --concurrency 64 \
    --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'

# 3. 採点（失敗率が 20% を超えたら結果を書かず終了コード 3）
uv run python scripts/evaluate.py \
    --gold data/test.sub600.jsonl \
    --predictions results/pred-unsaid600.jsonl \
    --out results/qwen3.5-4b-unsaid.sub600.json \
    --model "Qwen3.5-4B + Unsaid LoRA"
```

## 注意

- `best_win_rate`（AutoScientist のリーダーボード指標）とここの Accuracy / Macro-F1 は
  **別の指標**。同じ表に並べない。
- 評価していないモデルの欄は空欄にする。推定値で埋めない。
- T4 では 600 行で 1 モデル約 5 分（thinking 無効時）。全 2,502 行なら約 20〜25 分。
