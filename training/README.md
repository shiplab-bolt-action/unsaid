# Unsaid — training

Unsaid の **Phase 2（データセット構築 / モデル学習 / 初期評価 / 推論提供）** を担当するディレクトリです。

アプリケーション本体（Policy Parser / Policy Engine / UI）とは独立して動きます。
接続点は [docs/model-contract.md](docs/model-contract.md) の入出力仕様だけです。

```
training/
├── src/unsaid_training/
│   ├── schema.py          # データモデル（Policy / Scenario / Label / 入出力）
│   ├── domain.py          # 6 業務ドメインの属性スキーマと言い回し
│   ├── generate/          # Policy Generator / Mutator / Scenario Generator
│   ├── ground_truth.py    # 決定的な正解計算（3 値論理）
│   ├── render.py          # 自然文レンダラー（ja / en、複数文型）
│   ├── build.py           # パイプラインと学習/評価分割
│   ├── validate.py        # 重複・リーク・分布・自然文の忠実性チェック
│   ├── prompts.py         # システムプロンプトと SFT 用の直列化
│   ├── export.py          # prompt / completion への書き出し
│   └── evaluation/        # Unsaid Bench の指標
├── scripts/
│   ├── build_dataset.py   # データセット生成
│   ├── train_adaption.py  # Adaption AutoScientist で SFT
│   ├── predict.py         # OpenAI 互換エンドポイントで推論
│   └── evaluate.py        # 指標の計算と保存
├── data/              # 生成物（.jsonl は git 管理外）
├── results/               # 評価結果（実測したものだけを置く）
└── docs/                  # 入出力仕様・データセットカード・Adaption メモ
```

## セットアップ

```bash
cd training
uv sync
uv run pytest          # 22 tests
uv run ruff check src tests scripts
uv run mypy             # strict
```

## 1. データセットを生成する

```bash
uv run python scripts/build_dataset.py                       # 300 知識ベース / 約 18,000 行
uv run python scripts/build_dataset.py --families 400        # 約 24,000 行（20,000 行推奨に余裕を持たせる場合）
uv run python scripts/build_dataset.py --families 20         # 動作確認用
```

同じ `--seed` からは常に同じデータセットが出ます。

出力は `data/` に:

| ファイル | 用途 |
|---|---|
| `train.jsonl` / `validation.jsonl` / `test.jsonl` | `prompt` と `completion` の 2 列。Adaption にそのまま投入 |
| `*.full.jsonl` | 入力・期待出力・生成メタデータ。評価とデバッグ用 |
| `manifest.json` | 生成条件と件数 |
| `validation_report.json` | 重複・リーク・分布・自然文の検証結果 |
| `sample.jsonl` | 目視確認用の 20 行 |

### ラベルの作り方

正解ラベルは LLM ではなく **プログラムが計算** します。

1. 架空の業務ルール（形式規則）を生成する
2. 規則を削除・変更・矛盾の挿入・曖昧表現の追加で壊す
3. シナリオを境界値分析・同値分割・2 因子組み合わせで生成する
4. 壊した後の規則集合に対して、3 値論理の Rule Engine で期待ラベルを計算する
5. 形式規則を自然文に変換する（ja / en、複数の文型）

詳しくは [docs/dataset-card.md](docs/dataset-card.md)。

## 2. Adaption で学習する

```bash
# 設定の確認（API キー不要・クレジット消費なし）
uv run python scripts/train_adaption.py --dry-run

# 学習（クレジットを消費するので --yes が必要）
export ADAPTION_API_KEY="..."
uv run python scripts/train_adaption.py \
    --dataset data/train.jsonl \
    --model Qwen/Qwen3.5-4B \
    --max-iterations 2 \
    --yes
```

- 生データは `processing_mode="raw"` で投入します。Adaptive Data は completion を書き換えるため、
  プログラムで計算した正解が壊れます。
- 学習時に **汎用データを 40%** 混ぜます（catastrophic forgetting 対策）。行数は自動計算されます。
- 学習結果は **LoRA アダプタの tar** として `adaption/artifacts/` に落ちます。ホスティングされた
  推論 API は提供されないので、配信は自前（vLLM など）になります。
- 中断した run は `--resume <run_id>` で監視・ダウンロードだけ再開できます。

プラットフォームの仕様は [docs/adaption-notes.md](docs/adaption-notes.md) にまとめてあります。

## 3. 推論して評価する

```bash
# ベースモデル（vLLM など OpenAI 互換サーバ）
uv run python scripts/predict.py \
    --input data/test.full.jsonl \
    --output results/pred-base.jsonl \
    --base-url http://localhost:8000/v1 \
    --model Qwen/Qwen3.5-4B

uv run python scripts/evaluate.py \
    --gold data/test.full.jsonl \
    --predictions results/pred-base.jsonl \
    --out results/baseline.json \
    --model Qwen/Qwen3.5-4B
```

指標: Accuracy / Macro-F1 / Precision / Recall / Gap Detection Recall / False Positive Rate /
Evidence Accuracy / Unsupported Decision Rate / Structured Output Validity / Latency。

> `results/` には **実際に測った値しか置きません**。現時点でモデルは未学習なので、数値はまだありません。
> AutoScientist の `best_win_rate`（プラットフォーム内部の holdout 比較）と Unsaid Bench の
> 実測値は別物として記録します。

## 4. 推論エンドポイント（アプリ側との接続）

学習済みモデルは LoRA アダプタなので、ベースモデルに載せて配信します。

### Google Colab（推奨）

この Mac は 8GB なので、GPU のある Colab で配信・評価するのが現実的です。

1. ローカルでバンドルを作る

   ```bash
   uv run python scripts/make_colab_bundle.py   # → colab/unsaid-colab.zip
   ```

2. `colab/unsaid-colab.zip` を Google Drive の `MyDrive/unsaid/` に置く
3. [colab/unsaid_bench.ipynb](colab/unsaid_bench.ipynb) を Colab で開き、GPU (T4) を選んで上から実行

ノートブックがやること:

- vLLM で `Qwen/Qwen3.5-4B` + LoRA を配信（ベースと学習後が同時に見える）
- テストセットで両方を推論して採点
- 結果を `MyDrive/unsaid/results/` に保存
- 任意で cloudflared の一時 URL を発行（アプリから叩く用）

所要の目安: モデル取得 5 分 + 評価 20〜40 分。

### ローカル（llama.cpp）

GPU が無い環境での代替。アダプタを GGUF に変換してベースモデルに載せます。

```bash
# 1. ベースモデルの GGUF を取得（q4 で約 2.4GB）
# 2. PEFT LoRA を GGUF に変換
python llama.cpp/convert_lora_to_gguf.py /path/to/adapter --base /path/to/base --outtype q8
# 3. 配信
llama-server -m base-q4.gguf --lora adapter.gguf --port 8000
```

アプリ側は `http://localhost:8000/v1/chat/completions` に `model: "unsaid"` で POST します。
詳細とエラー時の扱いは [docs/model-contract.md](docs/model-contract.md)。

## 現状

- [x] データセット生成パイプライン（seed 再現可能）
- [x] 決定的な Ground Truth Engine（5 分類 + 根拠）
- [x] データセット検証（重複・リーク・分布・自然文の忠実性）
- [x] SFT 用データセット（ja / en 各 9,000 行以上）
- [x] Unsaid Bench の指標と評価スクリプト
- [x] Adaption 学習スクリプト
- [ ] Adaption での実学習（API キーとクレジットが必要）
- [ ] ベースモデル / 学習後モデルの実測比較
- [ ] 推論サーバの配信とアプリへの接続確認

## ライセンス

未定です。LICENSE などは作成していません。
