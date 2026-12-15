#!/usr/bin/env bash
# Colab の新規ランタイムで、評価に必要な一式を組み立てる。
#   bash setup.sh   （nohup で回して /content/setup.log を見る）
set -eux

cd /content

cat unsaid-colab.zip.aa unsaid-colab.zip.ab > unsaid-colab.zip
rm -rf unsaid
mkdir -p unsaid
unzip -oq unsaid-colab.zip -d unsaid
ls unsaid | head

pip install -q "vllm>=0.35" peft 2>&1 | tail -3
python -c 'import vllm; print("vllm", vllm.__version__)'

# LoRA をマージした通常モデルを作る（--enable-lora は T4 で初期化に失敗した）
python merge_lora.py
ls -l /content/merged
echo SETUP_DONE
