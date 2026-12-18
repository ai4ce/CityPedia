# Reproducing the results

Common setup: `uv sync`, the datasets under `$CITYPEDIA_DATA` (see `DATA.md`), an output
folder in `$CITYPEDIA_OUT`. Stages skip work whose product exists; `force=true` redoes it.
`-m` runs a sweep; `+experiment=<name>` fixes the settings of one table.

## What "reproduce" means here

- **From a released checkpoint.** Three SAEs are released: CLIP ViT-L/14, TopK, k = 32,
  seed 0, one per dataset. Every stage after `extract` is deterministic on the CPU, so the
  results are a function of the patch tokens.
- **Patch tokens depend on the GPU model.** `extract` is bit-reproducible on the same GPU
  model. On another model the tokens differ in floating point, which is common for GPU
  inference. No tokens and no sparse codes are released, so a user extracts them on their
  own hardware. What we measured:
  - CLIP, TSP6K, NVIDIA A100 against NVIDIA H100 (fp32): cosine per token at least
    0.9999995, relative L2 difference at most 0.001. With the released checkpoint, every
    printed cell of the TSP6K main table is the same; the unrounded values differ by at
    most 1e-5.
  - PE-Core and Qwen3-VL-Embedding run in bfloat16 and differ more between the same two
    GPU models: median cosine per token 0.9998 and 0.9996, with 2% and 5% of the tokens
    below 0.99 (first 200 test images of TSP6K). The effect on their table rows was not
    measured; their zero-shot values moved by at most 0.0003.
- **By training.** `train` is a function of the tokens, the config and the seed, and
  bit-reproducible on the same GPU model: retraining on the tokens and the GPU model of the
  paper runs gave weights identical to the released TSP6K checkpoint. Tokens from another GPU model
  or training on other hardware give a different SAE of the same quality; in the case we
  measured (the DN-CBM-style row on TSP6K) the values moved by up to 0.001 between two GPU
  models and by up to 0.002 between GPU and CPU training. Everything outside the three released SAEs is
  reproduced by training: seeds 1 and 2, the other backbones, the other SAE families.
- The paper runs used NVIDIA H100 (TSP6K) and L40S (Cityscapes, BDD100K) for the CLIP
  tokens and NVIDIA H200 for the three released SAEs.
- The tables of the paper that this version covers print means over SAE seeds 0, 1, 2. The
  released checkpoints and the presets give the seed-0 values, which differ from the means
  in the third digit.

## Main table, seed 0, one dataset, from the released checkpoint

```bash
uv run python -m citypedia.run.prepare dataset=tsp6k
```
```bash
uv run python -m citypedia.run.download dataset=tsp6k
```
```bash
uv run python -m citypedia.run.extract dataset=tsp6k
```
```bash
uv run python -m citypedia.run.encode dataset=tsp6k device=cpu
```
```bash
uv run python -m citypedia.run.fit -m dataset=tsp6k head=sparse,graph
```
```bash
uv run python -m citypedia.run.evaluate -m dataset=tsp6k head=sparse,graph
```
```bash
uv run python -m citypedia.run.baseline -m dataset=tsp6k baseline=random,gt_patch,zero_shot,dncbm,best_atom,argmax
```
```bash
uv run python -m citypedia.run.table +experiment=table1 "table.datasets=[tsp6k]"
```

`extract` needs a GPU; `dncbm` trains a small SAE and is faster on one. The other stages run
on the CPU. Without `dataset=tsp6k` and with `+experiment=table1`, the sweeps cover the three
datasets.

## The three-seed means of the main table

```bash
uv run python -m citypedia.run.train -m +experiment=table1 seed=1,2 head=graph
```

then `encode`, `fit`, `evaluate` and `baseline` with `seed=0,1,2`, and

```bash
uv run python -m citypedia.run.table +experiment=table1 "table.seeds=[0,1,2]"
```

## The backbone table and the SAE-family table

Both are reproduced by training (`uv sync --extra qwen --extra pe` for all backbones). The
PE-Core backbone also needs a clone of its source, see "PE-Core" in `docs/PIPELINE.md`.

```bash
uv run python -m citypedia.run.extract -m +experiment=backbones
uv run python -m citypedia.run.train -m +experiment=backbones
uv run python -m citypedia.run.encode -m +experiment=backbones
uv run python -m citypedia.run.fit -m +experiment=backbones
uv run python -m citypedia.run.evaluate -m +experiment=backbones
uv run python -m citypedia.run.baseline -m +experiment=backbones baseline=zero_shot
```

The header of `conf/experiment/backbones.yaml` and of `sae_families.yaml` gives the `table`
command. The SAE-family preset trains and fits in the same way with
`+experiment=sae_families`. Both presets run seed 0; for the three-seed means of the paper,
add `seed=0,1,2` to the stages and `"table.seeds=[0,1,2]"` to `table`.

## Experiment presets

This version has three presets, one file each in `conf/experiment/`. A preset fixes the
parameters of one table and names its sweep; the header of the file gives the commands.
`+experiment=<name>` loads it, `-m` runs the sweep. Tables are named by the title of their
caption in the paper. Each preset runs SAE seed 0, and the paper prints the mean of seeds
0, 1, 2 in all three tables.

| Preset | Table of the paper | Rows and columns it reproduces | Checked by us against the paper |
|---|---|---|---|
| `table1` | "Grounding and retrieval on public benchmarks": CLIP, TopK, k = 32, B = 10 | every row and column | the three-seed means, every cell, three datasets |
| `backbones` | "Retrieval and grounding favor different backbones": four backbones, TopK, k = 32, B = 30 | every row and column | CLIP rows: the three-seed means on the three datasets. SigLIP, PE-Core, Qwen3-VL-Emb rows: seed 0 on TSP6K, against the seed-0 values that the paper printed before it changed to means; zero-shot cells on TSP6K within 0.001 |
| `sae_families` | "SAE families on four backbones": three families, k = 4, B = 30 | the rows "CityPedia without the graph adaptor", columns IoU, Recall, Single, Composite | seed 0, CLIP, TSP6K, three families, against the saved seed-0 results; no three-seed mean was computed with this repository |

Not in this version:

- "SAE families on four backbones": the rows "CityPedia" (with the graph adaptor) are not
  run by the preset, which fixes `head=sparse`, and the rows "SAE reconstruction on the
  test set" (FVU, MSE) are not computed by any stage. Its zero-shot rows are the zero-shot
  columns of the `backbones` preset.
- "SAE families at k = 32 on CLIP": no preset. The TopK row without FVU and MSE equals the
  CLIP row of the `backbones` preset. The BatchTopK and Matryoshka rows and all FVU and MSE
  values are not in this version.
- "Grounding and retrieval with 30 masked exemplars": no preset. Its CityPedia row equals
  the CLIP row of the `backbones` preset; the other rows were not run at B = 30 for a check.
- Every other table and figure of the paper, among them the ablation study, the exemplar
  sweep and the comparisons of patch grids at 448 px. The code here does not contain the
  head with an l2 penalty or the 448 px input that they use.

The table "Backbone settings" of the paper lists the layer, input size, dimension and
token count of each backbone; the files in `conf/backbone/` hold the same values.

## Rules that the code keeps

- Every choice (path point per class, graph strength) is made on the validation role inside
  `fit`. Only `evaluate` and `baseline` read the test role.
- Exemplar images are the first B images of an exemplar order; results are means over the
  three orders.
