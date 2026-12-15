#!/usr/bin/env python3
"""Colab 用のバンドルを作る。

学習済みアダプタ・評価スクリプト・テストデータを 1 つの zip にまとめる。
Colab ではこれを Google Drive に置いて解凍するだけで、ローカルと同じ
`predict.py` / `evaluate.py` がそのまま動く。

    uv run python scripts/make_colab_bundle.py
    # → colab/unsaid-colab.zip

アダプタがまだ無い場合はスクリプトとデータだけを固める（配信の事前確認用）。
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _add_tree(zf: zipfile.ZipFile, base: Path, arc_prefix: str) -> int:
    count = 0
    for path in sorted(base.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        zf.write(path, f"{arc_prefix}/{path.relative_to(base)}")
        count += 1
    return count


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "colab" / "unsaid-colab.zip")
    ap.add_argument(
        "--adapter",
        type=Path,
        default=ROOT / "Unsaid.tgz",
        help="AutoScientist が出力した .tgz（training/Unsaid.tgz）",
    )
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.adapter.is_file():
        tgzs = [args.adapter]
    elif args.adapter.is_dir():
        tgzs = sorted(args.adapter.glob("*.tgz"))
    else:
        tgzs = []

    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zf:
        n_src = _add_tree(zf, ROOT / "src", "src")
        n_scripts = _add_tree(zf, ROOT / "scripts", "scripts")
        test_file = ROOT / "data" / "test.full.jsonl"
        if test_file.is_file():
            zf.write(test_file, "data/test.full.jsonl")
        else:
            print(f"warning: {test_file} がありません（先に build_dataset.py を実行）")

        notebook = ROOT / "colab" / "unsaid_bench.ipynb"
        if notebook.is_file():
            zf.write(notebook, "unsaid_bench.ipynb")

        # T4 では --enable-lora が通らないので、ノートブックはこのスクリプトで
        # LoRA をベースに畳み込んでから配信する。
        merge_script = ROOT / "colab" / "merge_lora.py"
        if merge_script.is_file():
            zf.write(merge_script, "merge_lora.py")

        if tgzs:
            source = tgzs[-1]
            print(f"adapter: {source.name} を展開して同梱")
            import subprocess
            import tempfile

            with tempfile.TemporaryDirectory() as tmp:
                # 拡張子は .tgz だが中身は zstd 圧縮のことがある。tar に任せて自動判定させる。
                subprocess.run(["tar", "-xf", str(source), "-C", tmp], check=True)
                _add_tree(zf, Path(tmp), "adaption/adapter")
        else:
            print(f"note: {args.adapter} に .tgz がありません。アダプタ抜きで作ります")

    size_mb = args.out.stat().st_size / 1_048_576
    print(f"wrote {args.out} ({size_mb:.1f} MB)  src={n_src} scripts={n_scripts}")
    print("→ 50MB 以下の分割ファイルにして Colab のセッション ストレージに置いてください")
    print("→ ノートブックは zip 内の unsaid_bench.ipynb を Colab にアップロードして開く")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
