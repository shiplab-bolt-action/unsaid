"""LoRA をベースモデルにマージして、LoRA 無しの通常モデルとして保存する。

vLLM の --enable-lora は T4 で Triton カーネルのコンパイルにはまり込み、
起動しないことがある（2026-12-15 実測）。マージしておけば通常の配信で済む。
"""

import torch
from peft import PeftModel
from transformers import AutoTokenizer

BASE = "Qwen/Qwen3.5-4B"
ADAPTER = "/content/unsaid/adaption/adapter"
OUT = "/content/merged"

model = None
last_error = None
for name in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModel"):
    try:
        import transformers

        cls = getattr(transformers, name)
        print("loading with", name, flush=True)
        model = cls.from_pretrained(BASE, torch_dtype=torch.float16)
        break
    except Exception as exc:  # noqa: BLE001
        last_error = exc
        print(name, "failed:", type(exc).__name__, exc, flush=True)

if model is None:
    raise SystemExit(f"could not load base model: {last_error}")

if torch.cuda.is_available():
    model = model.to("cuda")
    print("on gpu", torch.cuda.memory_allocated() // 2**20, "MiB", flush=True)

model = PeftModel.from_pretrained(model, ADAPTER)
model = model.merge_and_unload()
print("merged weights", flush=True)

model.save_pretrained(OUT, safe_serialization=True)
AutoTokenizer.from_pretrained(ADAPTER).save_pretrained(OUT)
print("merged ->", OUT, flush=True)
