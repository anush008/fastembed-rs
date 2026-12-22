#!/usr/bin/env python3
"""Regenerate full-vector golden embeddings for `tests/embeddinggemma2.rs`.

Loads `google/embeddinggemma-2` with sentence-transformers in fp32 on CPU
and encodes the deterministic inputs used by the Rust golden tests, writing
`goldens.json` next to this script. The Rust tests load that file with
`include_str!` and assert full-vector max abs diff (TOL = 1e-5) against
these values.

Environment (see README.md next to this script):

    uv venv /tmp/eg2-ref-fastembed --python 3.13
    uv pip install --python /tmp/eg2-ref-fastembed/bin/python \
        "transformers==5.27.1" "sentence-transformers==6.3.0" \
        "torch==2.16.0" "tokenizers==0.23.3" "numpy==2.5.5" \
        "torchvision==0.29.2" "Pillow==13.0.0" \
        "huggingface-hub==2.8.0" "scipy==1.18.1"

Run from anywhere:

    /tmp/eg2-ref-fastembed/bin/python \
        tests/assets/embeddinggemma2/generate_goldens.py

The script loads the checkpoint from the repo-local `./.fastembed_cache`
snapshot (the Rust tests download it on first run) when present, and
falls back to `google/embeddinggemma-2` on the Hub otherwise. The Rust
loader fetches only the files it needs, so a local snapshot may lack
small config files (`preprocessor_config.json`, …); those are fetched
from the Hub on demand — the weights are never re-downloaded.
"""

import json
import os
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

MODEL = "google/embeddinggemma-2"
# Pinned checkpoint revision (Hub HEAD when the goldens were generated).
# Regenerating against a different revision would silently change the
# reference values, so the pin is enforced below and recorded in
# goldens.json; bump it deliberately when regenerating on purpose.
MODEL_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
HERE = Path(__file__).resolve().parent
OUT = HERE / "goldens.json"

BASE = (
    "The quick brown fox jumps over the lazy dog near the river bank "
    "on a bright summer morning."
)


def passage(units: int) -> str:
    """Byte-identical to `long_passage` / `long_context_passage` in
    tests/embeddinggemma2.rs."""
    return " ".join(
        f"{BASE} Sentence number {i} adds more context about the river and its banks."
        for i in range(units)
    )


def _local_snapshot() -> str:
    """The pinned repo-local snapshot dir, if the Rust tests downloaded it.

    Only the exact pinned revision qualifies: taking the first cached
    snapshot by directory order could silently pick an older checkpoint
    than the one the goldens are supposed to describe.
    """
    cache = Path(os.environ.get("FASTEMBED_CACHE_DIR", ".fastembed_cache"))
    pinned = cache / "models--google--embeddinggemma-2" / "snapshots" / MODEL_REVISION
    if pinned.is_dir():
        return str(pinned)
    return MODEL


def main() -> None:
    source = _local_snapshot()
    model = SentenceTransformer(
        source,
        device="cpu",
        # A local snapshot is already the pinned revision; the Hub
        # fallback must be pinned explicitly rather than floating.
        revision=MODEL_REVISION if source == MODEL else None,
        model_kwargs={"torch_dtype": torch.float32},
    )

    embeddings: dict[str, list[float]] = {}

    # Unprompted: encoded as a batch of two, as the Rust test does.
    short = model.encode(
        ["Hello, world!", "I am a rust programmer now"],
        normalize_embeddings=True,
    )
    embeddings["short_hello"] = short[0].tolist()
    embeddings["short_rust"] = short[1].tolist()

    # Unprompted long inputs (672 and 2032 tokens).
    embeddings["long_672"] = model.encode(
        [passage(20)], normalize_embeddings=True
    )[0].tolist()
    embeddings["long_2032"] = model.encode(
        [passage(60)], normalize_embeddings=True
    )[0].tolist()

    # Prompted pair: encoded separately, as the Rust test does.
    embeddings["prompted_query"] = model.encode(
        ["What causes the northern lights?"],
        prompt_name="SearchQuery",
        normalize_embeddings=True,
    )[0].tolist()
    embeddings["prompted_doc"] = model.encode(
        ["The northern lights are caused by charged particles from the sun."],
        prompt_name="Document",
        normalize_embeddings=True,
    )[0].tolist()

    for key, vec in embeddings.items():
        assert len(vec) == 768, f"{key}: {len(vec)} dims"
        norm = sum(x * x for x in vec) ** 0.5
        assert abs(norm - 1.0) < 1e-5, f"{key}: norm {norm}"
        print(f"{key}: first 6 = {[round(x, 8) for x in vec[:6]]}")

    payload = {
        "model": MODEL,
        "revision": MODEL_REVISION,
        "pins": {
            "transformers": "5.27.1",
            "sentence-transformers": "6.3.0",
            "torch": "2.16.0",
            "torchvision": "0.29.2",
            "tokenizers": "0.23.3",
            "numpy": "2.5.5",
            "pillow": "13.0.0",
            "huggingface-hub": "2.8.0",
            "scipy": "1.18.1",
            "python": "3.13",
        },
        "dtype": "fp32",
        "device": "cpu",
        "inputs": {
            "short_hello": "Hello, world! (no prompt)",
            "short_rust": "I am a rust programmer now (no prompt)",
            "long_672": "passage(20) — 672 tokens, no prompt",
            "long_2032": "passage(60) — 2032 tokens, no prompt",
            "prompted_query": "'What causes the northern lights?' with SearchQuery prompt",
            "prompted_doc": "'The northern lights are caused by charged particles from the sun.' with Document prompt",
        },
        "embeddings": embeddings,
    }
    with OUT.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
