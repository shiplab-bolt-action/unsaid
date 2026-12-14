# Unsaid の学習と独立評価

## 公式仕様と選定

[対応モデル表](https://docs.adaptionlabs.ai/autoscientist/supported-models/) には Qwen 3.5 の 0.8B / 4B / 9B、Qwen 3.6 35B、Gemma、Llama、Mistral、GPT-OSS などが掲載されています。今回は [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) を第一候補にしました。日英の構造化出力を比較しやすい多言語モデルで、9B より小さく、SFT と LoRA に対応します。日本語での精度、速度、費用対効果は未測定です。時点・契約により異なるため check で一覧を再取得します。

[AutoScientist](https://docs.adaptionlabs.ai/autoscientist/running-autoscientist/) の instruction は通常 1,000 実効行、対象の大型モデルは 10,000 行、alignment は 12,000 実効選好ペアが最低条件です。実効行数は元データと拡張分の合計です。今回は既知の正解を保持するため自動拡張を指定せず、[raw CSV](https://docs.adaptionlabs.ai/autoscientist/run-on-non-adapted-data/) の instruction を prompt、response を completion に割り当てます。

## 実行手順

1. ルートで uv run --locked python dataset.py 2026 を実行。training/data/manifest.json と CSV を確認します。訓練には架空規則だけを使い、テスト CSV と実文書をアップロードしません。
2. uv の training グループで SDK を使用します。ADAPTION_API_KEY をシェルのシークレット管理から渡します。.env.example は変数の一覧です。アプリは .env を自動読込しません。

```sh
uv run --locked --group training python training/train.py check
```

3. [注文画面の手順](https://docs.adaptionlabs.ai/runbooks/autoscientist-app-walkthrough/) に沿って、学習、ドメイン拡張、多様性拡張の必要クレジットと残高を照合します。API の create に見積もりモードはなく、正確な消費量は未確認です。予算が確定しない場合は開始しないでください。画面で注文を確定した場合は SDK で重複起動しません。
4. SDK で発注する場合のみ次を実行します。launch は実際にアップロードして最大 1 イテレーションの有料ジョブを開始します。コスト上限を強制する機能はありません。返された run ID を控えてください。

```sh
uv run --locked --group training python training/train.py launch --approve-cost
uv run --locked --group training python training/train.py download --run-id "$RUN_ID"
```

5. download は状態と best_win_rate を表示し、成功してダウンロード可能なら [最良のチェックポイント](https://docs.adaptionlabs.ai/autoscientist/download-the-model/) を training/Unsaid.tgz に保存します。[学習勝率](https://docs.adaptionlabs.ai/autoscientist/interpreting-results/) は投入データ由来の比較で適応モデルが勝った比率です。[公開ランキング](https://adaptionlabs.ai/auto-scientist-leaderboard) は領域別の提出結果で、ハッカソンの独立賞の提出処理や同点処理までは確認していません。
6. [Adaption の推論機能](https://docs.adaptionlabs.ai/inference-stacks/models/) が任意の学習済み run ID をそのまま受け付けることは未確認です。LoRA なら展開して adapter_config.json、元モデルと rank を確認し、対応する推論環境で読み込みます。以下は [vLLM の LoRA 配信](https://docs.vllm.ai/en/stable/features/lora/) に対応した GPU 環境用の例です。モデルとアダプターの互換性を実環境で検証してください。

```sh
mkdir -p training/checkpoint
tar xf training/Unsaid.tgz -C training/checkpoint
vllm serve Qwen/Qwen3.5-4B --host 127.0.0.1 --enable-lora --max-lora-rank 64 --lora-modules Unsaid=training/checkpoint
```

7. 別シェルで接続します。MODEL_URL は chat completions の完全な URL です。外部の場合は HTTPS と信頼できるホストを使い、必要な場合のみ MODEL_KEY を渡します。MODEL_KIND は設定者の申告であり、配信モデルが一致することを確認してください。

```sh
export MODEL_URL=http://127.0.0.1:8000/v1/chat/completions
export MODEL_KIND=adaption
export MODEL_ID=Unsaid
uv run --locked python app.py
```

Documents のモデル下書きは未解釈行を送信します。ケース詳細の Analyze は当該文書の全規則の原文、ID、業務、範囲と入力を送信します。Generate edge case は同じ情報でケースを生成し、検証後に追加の判定を依頼します。既定の実行は外部通信を伴いません。学習対象は欠落検出なので、同じモデルでの抽出とケース生成は精度未検証です。モデルの質問と根拠を確認し、提案を人間が編集して承認します。

## Unsaid Bench

dataset.py と procedures.py は 2026 を基に分割別の乱数列を作り、境界、例外、競合、優先順位、範囲変更、代替手続きの有無を生成します。training/data に学習 5,000 件（うち手続き系 480 件）、検証 500 件、独立評価 500 件を出力します。返品・参加・購買・在庫と手続き系は学習、施設・教育は検証、IT と返金は独立評価に固定。文型も分離しています。比較演算などの基本構造は共通です。別の比較式でラベルを照合し、数値・用語・例外の検査、スキーマ、重複、SHA-256 を確認します。自然な言い換えの意味の完全な一致は保証できません。

曖昧さは人手確認用に分離し、自動正解には含めません。独立評価は合成の数値条件中心で、実業務への汎化や代替手続き全般の性能は測れません。検証用データを調整に使い、テスト用データは固定してください。

```sh
uv run --locked python bench.py --control
MODEL_KIND=base MODEL_ID=Qwen/Qwen3.5-4B uv run --locked python bench.py --plain
MODEL_KIND=base MODEL_ID=Qwen/Qwen3.5-4B uv run --locked python bench.py
MODEL_KIND=adaption MODEL_ID=Unsaid uv run --locked python bench.py
MODEL_KIND=general MODEL_ID="$GENERAL_MODEL" MODEL_URL="$GENERAL_URL" uv run --locked python bench.py
```

control は標準ライブラリの多項ナイーブベイズで、単語・文字と隣接ペアからラベルと根拠 ID の組を分類します。質問は定型文です。benchmarks/control.json に保存します。その他は実行ごとに 500 リクエストを送るので利用料金に注意してください。benchmarks/results に入力ハッシュ、モデル情報、個別出力、測定値を保存します。最初の 5 件が連続無効なら打ち切ります。

正解サポートのあるクラスの F1 を単純平均し、クラス別 Precision / Recall も保存します。Gap Recall は不足・競合・曖昧のいずれかを検出した割合、FPR は判断可能・対象外を欠落とした割合。Unsupported Decision Rate は判断可能と出力したうち正解が異なる割合です。根拠は ID 集合の完全一致、Validity は出力検証通過率、Latency は逐次推論時間の算術平均。無効出力は誤りに含め、分母ゼロは null です。

質問の人手評価では各モデルの同一 20 件を固定抽出し、モデル名を隠して担当者 2 名が「原文に忠実」「回答で規則を確定できる」「誘導や不要な確認がない」を各 0–2 点で採点します。不一致は原文と照合し、根拠とともに記録します。実際の担当者評価は未実施です。
