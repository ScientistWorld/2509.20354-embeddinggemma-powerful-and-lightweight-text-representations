"""The paper's method as an evaluable embedding-model spec.

EmbeddingGemma (paper 2509.20354) is a 308M-parameter encoder: bidirectional Gemma-3 transformer,
mean pooling, then the 768->3072->768 linear projection head, evaluated (Section 4.2) with the task
prompts of its model card and a 512-token context. Re-training it (encoder-decoder initialisation,
~2.1T tokens, Gemini Embedding distillation, spread-out regulariser, MRL, model souping) is far
outside this environment's budget, so the reproduced method is the released checkpoint itself, run
the way the paper evaluates it:

* weights: the public ``ggml-org/embeddinggemma-300M-GGUF`` Q8_0 conversion (transformer, mean
  pooling flag and the dense_2/dense_3 projection head are all inside the GGUF). Q8_0 is int8
  per-block quantization, the paper's Table 1 "int8 per-block" setting; the bf16 safetensors are
  gated.
* prompts: the model card's "task: sentence similarity | query: " for STS and
  "task: classification | query: " for classification;
* pooling: the model's own (mean) pooling; context 512 tokens (fixed by the evaluator).

The method's output is ``outputs/<name>/model.json``; the evaluators run the model themselves.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "data/downloads/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf"
MODEL_CARD_PROMPTS = {
    "sts": "task: sentence similarity | query: ",
    "classification": "task: classification | query: ",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", default="embeddinggemma_gguf", help="Method directory name under outputs/.")
    p.add_argument("--model", default=DEFAULT_MODEL, help="GGUF path (workspace-relative or absolute).")
    p.add_argument("--pooling", default="model", choices=["model", "mean", "cls", "last"])
    p.add_argument("--no-prompts", action="store_true", help="Ablation: embed raw text without task prompts.")
    p.add_argument("--outputs-root", default=str(ROOT / "outputs"))
    return p.parse_args()


def main() -> None:
    a = parse_args()
    model_path = ROOT / a.model if not Path(a.model).is_absolute() else Path(a.model)
    if not model_path.is_file():
        raise SystemExit(f"model file not found: {model_path} (run scripts/download.sh)")
    spec = {
        "backend": "gguf",
        "model": a.model,
        "pooling": a.pooling,
        "prompts": {} if a.no_prompts else dict(MODEL_CARD_PROMPTS),
        "_description": "EmbeddingGemma-300M (released checkpoint, Q8_0 GGUF) with the paper's model-card task prompts",
    }
    out_dir = Path(a.outputs_root) / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / 'model.json'}")


if __name__ == "__main__":
    main()
