# EmbeddingGemma 2 golden references

`goldens.json` holds full 768-component reference embeddings for the
golden tests in `tests/embeddinggemma2.rs`. The tests load it with
`include_str!` and assert full-vector max abs diff (TOL = 1e-5). Do not
hand-edit the JSON — regenerate it with `generate_goldens.py` (below)
whenever the pins or the inputs change.

## How the values were created

`generate_goldens.py` loads `google/embeddinggemma-2` with
sentence-transformers in **fp32 on CPU** and encodes the deterministic
inputs used by the Rust tests:

| Key | Input | Encoding |
| --- | --- | --- |
| `short_hello` | `Hello, world!` | no prompt, batch of two |
| `short_rust` | `I am a rust programmer now` | no prompt, batch of two |
| `long_672` | 20-unit passage (672 tokens) | no prompt |
| `long_2032` | 60-unit passage (2032 tokens) | no prompt |
| `prompted_query` | `What causes the northern lights?` | `SearchQuery` prompt |
| `prompted_doc` | `The northern lights are caused by charged particles from the sun.` | `Document` prompt |

The Rust model is loaded with BF16 weights cast to F32, matching the
fp32 reference within ~1e-7 observed max abs diff (tolerance 1e-5
leaves >100× headroom). The passage recipes are byte-identical to
`long_passage` / `long_context_passage` in `tests/embeddinggemma2.rs`.

## Environment

Isolated venv (not the system Python), Python 3.13:

```sh
uv venv /tmp/eg2-ref-fastembed --python 3.13
uv pip install --python /tmp/eg2-ref-fastembed/bin/python \
    "transformers==5.27.1" "sentence-transformers==6.3.0" \
    "torch==2.16.0" "tokenizers==0.23.3" "numpy==2.5.5" \
    "torchvision==0.29.2" "Pillow==13.0.0" \
    "huggingface-hub==2.8.0" "scipy==1.18.1"
```

`Pillow` and `torchvision` are only needed because the checkpoint's
multimodal config makes sentence-transformers try to build the image /
video processors; they do not affect the text embeddings.

Resolved on 2026-12-21 (aarch64-apple-darwin): `torch==2.16.0`,
`torchvision==0.29.2`, `pillow==13.0.0`, `huggingface-hub==2.8.0`,
`scipy==1.18.1`.

## Regenerating

```sh
/tmp/eg2-ref-fastembed/bin/python \
    tests/assets/embeddinggemma2/generate_goldens.py
```

The script loads the checkpoint pinned to revision
`f9972ac22e696a105c482202646979e33e4b5a1e` (recorded in `goldens.json`
under `revision`), from the repo-local `./.fastembed_cache` snapshot
(the Rust tests download it on first run) when present, and falls back
to that pinned revision on the Hub otherwise. The Rust loader itself
loads the latest Hub revision, so golden failures after an upstream
checkpoint change are expected until the goldens are deliberately
regenerated against a new pin. It
fetches only the files it needs, so a local snapshot may lack
small config files (`preprocessor_config.json`, `modules.json`, …);
those are fetched from the Hub on demand — the weights are never
re-downloaded.

After regenerating, confirm the first 6 components still match the
values previously hardcoded in the tests (they should agree to ~1e-7),
then re-run the goldens:

```sh
cargo test --release --no-default-features --features embeddinggemma-2 \
    --test embeddinggemma2
cargo test --release --no-default-features --features embeddinggemma-2,metal \
    --test embeddinggemma2
```
