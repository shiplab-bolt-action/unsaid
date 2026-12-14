# 実装順と合格条件
1. Python 3.12 標準ライブラリでローカル専用 API、SQLite の追記型スナップショット、静的 JS。学習器とアプリで同じ評価器を使い、別サービスへのルール移植を避ける。
2. 合成規則 → 変更 → 境界入力 → 判定 → 日英レンダリング → 逆検証。系統分割、重複ゼロ、分布を確認。課金は別工程。
3. [OPA](https://www.openpolicyagent.org/docs/policy-language) の未定義、[DMN](https://docs.camunda.io/docs/components/modeler/dmn/decision-table-hit-policy/) の複数一致を参考に最高優先度で合意を確認。[SNLI](https://nlp.stanford.edu/projects/snli/) の中立と矛盾の区別を意味判定にも反映。[fast-check](https://fast-check.dev/docs/introduction/why-property-based/) の再現可能な入力生成と [Stryker](https://stryker-mutator.io/) の変異検出を採用。
4–5. 版管理 API と6画面。原文から承認、再実行、回帰まで確認。
6. モデル出力の検証、独立評価。未測定値は非表示。
7–8. 自動テスト、ブラウザ操作、配布手順、3分デモ。
