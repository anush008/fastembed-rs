#!/usr/bin/env python3
"""Prints the `BASELINE` table of `tests/embeddinggemma2.rs`. See README.md."""

import os
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

MODEL = "google/embeddinggemma-2"
REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
BASE = (
    "The quick brown fox jumps over the lazy dog near the river bank "
    "on a bright summer morning."
)


def passage(units: int) -> str:
    """Byte-identical to `passage` in tests/embeddinggemma2.rs."""
    return " ".join(
        f"{BASE} Sentence number {i} adds more context about the river and its banks."
        for i in range(units)
    )


def source() -> tuple[str, str | None]:
    """The pinned snapshot the Rust tests downloaded, if present, so its weights are reused."""
    cache = Path(os.environ.get("FASTEMBED_CACHE_DIR", ".fastembed_cache"))
    snapshot = cache / "models--google--embeddinggemma-2" / "snapshots" / REVISION
    return (str(snapshot), None) if snapshot.is_dir() else (MODEL, REVISION)


def main() -> None:
    path, revision = source()
    model = SentenceTransformer(
        path,
        revision=revision,
        device="cpu",
        model_kwargs={"torch_dtype": torch.float32},
    )

    def encode(texts, prompt_name=None):
        return model.encode(texts, prompt_name=prompt_name, normalize_embeddings=True)

    short = encode(["Hello, world!", "I am a rust programmer now"])
    embeddings = {
        "short_hello": short[0],
        "short_rust": short[1],
        "long_672": encode([passage(20)])[0],
        "long_2032": encode([passage(60)])[0],
        "prompted_query": encode(["What causes the northern lights?"], "SearchQuery")[0],
        "prompted_doc": encode(
            ["The northern lights are caused by charged particles from the sun."],
            "Document",
        )[0],
    }

    print(f"const BASELINE: [(&str, [f32; 8]); {len(embeddings)}] = [")
    for key, vec in embeddings.items():
        print(f'    ("{key}", [')
        for value in vec[:8]:
            print(f"        {format(value, '.8g')},")
        print("    ]),")
    print("];")


if __name__ == "__main__":
    main()
