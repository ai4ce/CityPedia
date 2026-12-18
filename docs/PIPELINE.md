# Pipeline and configuration

The stages of the pipeline one by one, the baselines, the options and the rules for adding
to the repository. The README has the short form of the same commands.

## Train and test

The default configuration is the main setting of the paper: TSP6K, CLIP ViT-L/14 at 224 px
(patch tokens of block 22), a TopK SAE with 16,384 atoms and k = 32, seed 0, the graph head
and B = 10 exemplar images. With the dataset in place, no option is needed.

Train an SAE and test it:

```bash
uv run python -m citypedia.run.prepare    # check the dataset, build splits and patch targets
uv run python -m citypedia.run.extract    # patch tokens of the backbone (GPU)
uv run python -m citypedia.run.train      # the SAE (GPU)
uv run python -m citypedia.run.encode     # sparse codes
uv run python -m citypedia.run.fit        # heads from the exemplars, selected on validation
uv run python -m citypedia.run.evaluate   # grounding and retrieval on the test split
```

Test a released checkpoint: the same chain with `download` in the place of `train`.

```bash
uv run python -m citypedia.run.download
```

Every stage reads the same config and skips work whose product exists. To change the
setting, give the same options to every stage, for example
`dataset=cityscapes sae=batchtopk sae.k=16 seed=1`. The options are listed under
[Configuration](#configuration); the sections below describe the stages one by one.

## Data

No image and no label is redistributed here. Download each dataset from its official source
under its own terms and unpack it under `$CITYPEDIA_DATA/<dataset>/`; the expected layout is
in `conf/dataset/<dataset>.yaml`. Then run, once per dataset:

```bash
uv run python -m citypedia.run.prepare dataset=tsp6k
```

`prepare` hashes every image and label and compares them with `checksums/`, builds the
train, validation and test roles and the exemplar orders and compares them with `splits/`,
and writes the patch-level targets. A copy of a dataset that differs from the one used for
the paper stops at this step. The official validation part is the test role; the official
training part is split by groups (scene, video) into training and validation.

## Patch tokens

```bash
uv run python -m citypedia.run.extract dataset=tsp6k backbone=clip_vitl14
```

`extract` writes, per role, the raw patch tokens of the configured block and the output
embeddings of the backbone. It needs a GPU for a whole dataset. Tokens are bit-reproducible
on the same GPU model and differ slightly on another one; `docs/REPRODUCE.md` gives the
measured size of the difference. No tokens and no sparse codes are released.

### PE-Core

The PE-Core backbone (`backbone=pe_core_l14`) uses the model code of Meta's
[perception_models](https://github.com/facebookresearch/perception_models). That code is
not part of this repository and is not a Python dependency: clone it, check out the commit
that we used, and name the clone in `CITYPEDIA_PE_SOURCE`.

```bash
git clone https://github.com/facebookresearch/perception_models.git
```

```bash
git -C perception_models checkout 3e352cca660658d4b5c90f42a7808b11469e4c66
```

```bash
export CITYPEDIA_PE_SOURCE="$PWD/perception_models"
```

```bash
uv sync --extra pe
```

The clone can be in any folder; inside this repository, `perception_models/` is ignored by
git. Do not install the clone with pip; our code reads `core/vision_encoder/` from the folder,
and `uv sync --extra pe` installs the few packages those files import. The model weights
come from the Hugging Face Hub (`facebook/PE-Core-L14-336`, revision pinned in
`conf/backbone/pe_core_l14.yaml`) on first use. The other backbones and the default
commands do not need this step. Without the variable, a stage run with
`backbone=pe_core_l14` stops with a message that names it.

## SAE training

```bash
uv run python -m citypedia.run.train dataset=tsp6k sae=topk sae.k=32 seed=0
```

`train` fits the SAE of one unit on the training tokens: Adam, 16 whole images per step, ten
passes, decoder columns renormalised after every step (`train:` in `conf/config.yaml`). A
run is a function of the tokens, the config and the seed. `sae=batchtopk` and
`sae=matryoshka` also calibrate their inference threshold. Needs a GPU.

## Sparse codes

```bash
uv run python -m citypedia.run.encode dataset=tsp6k
```

`encode` reads the patch tokens of a backbone and the SAE of the configured unit and writes
the active atoms of every token (indices and values). An SAE is stored as `sae.safetensors`
with a `config.yaml` that rebuilds the module; `citypedia.sae.load_sae(folder)` loads it.
Codes computed with `device=cpu` are bit-reproducible.

## Heads and scores

```bash
uv run python -m citypedia.run.fit dataset=tsp6k head=graph budget=10
```

```bash
uv run python -m citypedia.run.evaluate dataset=tsp6k head=graph budget=10
```

`fit` takes the first `budget` images of each exemplar order, fits one L1 path per class on
their patch codes and selects, on the validation role, one head per class for grounding (by
IoU) and one for retrieval (by AP). `head=sparse` is the plain sparse head. `head=graph`
adds the co-occurrence graph penalty and keeps, per task, the strength `rho` with the best
validation value over the orders. `evaluate` scores the selected heads on the test role:
macro IoU, pixel recall, mAP over the classes and mAP over the composite queries per order,
and their means. A composite query "a next to b" is true for an image in which a patch
holds a and its 3 x 3 patch neighbourhood holds b; the pairs are listed in the dataset config. Only `evaluate` reads the test
role. Both stages run on the CPU.

## Baselines

```bash
uv run python -m citypedia.run.baseline -m dataset=tsp6k baseline=random,gt_patch,zero_shot,dncbm,best_atom,argmax
```

| Baseline | What it is |
|---|---|
| `random` | the class prevalence, which is the expected AP of a random ranking |
| `zero_shot` | cosine of the output embeddings of the backbone with one text prompt per query |
| `gt_patch` | per class the best patch mask given the ground truth: an upper bound on IoU |
| `dncbm` | our implementation of a DN-CBM-style probe: an SAE on the output embeddings, one L1 head per class on image labels |
| `best_atom` | no head; per class the atom that ranks the exemplar patches best |
| `argmax` | each patch goes to the class whose sparse head scores highest (run `fit head=sparse` first) |

## Configuration

Configuration is managed with [Hydra](https://hydra.cc); `conf/config.yaml` holds the
defaults. These are the options a user changes. Give the same values to every stage.

| Option | Default | Values |
|---|---|---|
| `dataset` | `tsp6k` | `tsp6k`, `cityscapes`, `bdd100k` |
| `backbone` | `clip_vitl14` | `clip_vitl14`, `siglip_so400m`, `pe_core_l14`, `qwen3_vl_emb_2b` |
| `sae` | `topk` | `topk`, `batchtopk`, `matryoshka` |
| `sae.k` | `32` | active atoms per token, a positive integer |
| `sae.dictionary_size` | `16384` | number of atoms M |
| `seed` | `0` | SAE training seed |
| `head` | `graph` | `graph` (with the co-occurrence graph penalty), `sparse` (without) |
| `budget` | `10` | number of masked exemplar images B, at most the size of an exemplar order |
| `device` | `cuda` | `cuda`, `cpu` (read by `extract`, `train`, `encode`, `baseline`) |
| `force` | `false` | `true` redoes a stage whose product exists |
| `baseline` | none | for the `baseline` stage: `random`, `gt_patch`, `zero_shot`, `dncbm`, `best_atom`, `argmax` |
| `checkpoints_url` | none | for the `download` stage: the address of the released checkpoints |

The input size belongs to the backbone: each file in `conf/backbone/` fixes the image size,
the patch grid and the block whose tokens are read. The training recipe is the `train:`
block of `conf/config.yaml`, and the solver settings of the heads are in `conf/head/`; the
paper uses the values given there. `+experiment=<name>` loads the settings of one table
(`conf/experiment/`: `table1`, `backbones`, `sae_families`), and `-m` runs a sweep over
comma-separated values.

Every output location is derived from the options in `src/citypedia/paths.py`:

```
$CITYPEDIA_OUT/<dataset>/<backbone>/<sae>-m<M>-k<k>-s<seed>/
```

## Adding to the repository

- A backbone or an SAE family is one Python file and one YAML file in the matching group.
  The YAML names the class by `_target_`; no existing code is edited.
- An experiment is one file `conf/experiment/<name>.yaml` that fixes its settings and names
  its sweep. It needs a new module only if it needs a new computation; that module goes
  beside `graph.py`, `head.py` and `score.py` and gets a test.

## Checks

```bash
uv run pytest
```

```bash
uv run ruff check . && uv run ruff format --check .
```
