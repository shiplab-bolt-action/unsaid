# コミット規約

- すべてのコミットメッセージは Conventional Commits に従い、`type: subject` または `type(scope): subject` の形式で書く。
- サブジェクト行のみとし、本文、フッター、トレーラーは付けない。
- メッセージ全体で英字は小文字のみを使う。型、スコープ、固有名詞、略語も対象とする。
- 接頭辞、記号、空白を含めた 1 行全体を 20 文字以上 55 文字以下にする。

例　`feat: add knowledge testing and review workflows`

## コミット前の確認

コミットの作成・修正前に、リポジトリのルートでuv を使って以下をローカルで実行する。

```sh
make check test e2e build
git diff --cached --check
```

リンター、型チェック、構文チェック、単体・結合テスト、E2E テスト、ビルド、ステージ済み差分のチェックがすべて通ってからコミットする。失敗した場合は修正し、再実行する。
