# Released checkpoints

Three sparse autoencoders, one per dataset, in the main configuration of the paper (the
SAE of the table "Grounding and retrieval on public benchmarks", seed 0).

| Dataset | Backbone | SAE | Seed | File | Size |
|---|---|---|---|---|---|
| TSP6K | CLIP ViT-L/14, block 22, 224 px | TopK, 16,384 atoms, k = 32 | 0 | `citypedia-sae-tsp6k-clip_vitl14-topk-m16384-k32-s0.safetensors` | 134 MB |
| Cityscapes | same | same | 0 | `citypedia-sae-cityscapes-clip_vitl14-topk-m16384-k32-s0.safetensors` | 134 MB |
| BDD100K | same | same | 0 | `citypedia-sae-bdd100k-clip_vitl14-topk-m16384-k32-s0.safetensors` | 134 MB |

Each file holds four float32 tensors: `W_enc.weight` (16384 x 1024), `W_enc.bias`,
`W_dec.weight` (1024 x 16384) and `W_dec.bias`. A `.yaml` file of the same name holds the
config that rebuilds the module. SHA-256 values are in `checksums/checkpoints.sha256`.

The files are on Hugging Face, in the model repository
[`ai4ce/CityPedia-SAE`](https://huggingface.co/ai4ce/CityPedia-SAE).
`download` reads them from there (option `checkpoints_url`) and checks the SHA-256 values.
The checkpoints are released under the CC BY-NC 4.0 licence.

```bash
uv run python -m citypedia.run.download dataset=tsp6k
```

```python
from pathlib import Path
from citypedia.sae import load_sae

sae = load_sae(Path("outputs/tsp6k/clip_vitl14/topk-m16384-k32-s0"))
```

An SAE encodes tokens of the backbone it was trained on, with unit L2 norm per token:
`z = topk(W_enc (x - b_dec) + b_enc)`. See `citypedia/sae/encode.py`.

Every other SAE of the paper (seeds 1 and 2, other backbones, BatchTopK, Matryoshka, other
k) is produced by `train`; see `REPRODUCE.md`.

No patch tokens, sparse codes or heads are released. They are computed from a checkpoint
and the user's copy of the dataset (`extract`, `encode`, `fit`).
