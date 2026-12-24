# EmbeddingGemma 2 references

`BASELINE` in `tests/embeddinggemma2.rs` holds the first 8 values of each reference embedding,
from sentence-transformers in fp32 on CPU at checkpoint revision
`f9972ac22e696a105c482202646979e33e4b5a1e`. The Rust loader takes the latest revision, so a new
upstream checkpoint needs new baselines.

To regenerate, print the table and paste it over `BASELINE`:

```sh
uv venv /tmp/eg2-ref --python 3.13
uv pip install --python /tmp/eg2-ref/bin/python \
    "transformers==5.27.1" "sentence-transformers==6.3.0" "torch==2.16.0" \
    "torchvision==0.29.2" "Pillow==13.0.0"
/tmp/eg2-ref/bin/python tests/assets/embeddinggemma2/generate_goldens.py
```

Run it from the repo root to reuse the weights the Rust tests put in `.fastembed_cache`.
torchvision and Pillow are only there because sentence-transformers builds the checkpoint's
image processor.
