# CityPedia: Mask-Grounded Concept Acquisition for Urban Visual Analysis

### TL;DR: CityPedia encodes each frame of an urban camera archive once into sparse, spatially resolved codes of a frozen vision-language model's patch tokens, so that a new concept is grounded and retrieved from a few masked exemplar images without running the image encoder again.

<a href='https://arxiv.org/abs/2612.00548'><img src='https://img.shields.io/badge/Paper-arXiv-b31b1b?logo=arxiv&logoColor=white'></a> <a href='https://arxiv.org/pdf/2612.00548'><img src='https://img.shields.io/badge/Paper-PDF-red?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI%2BPHBhdGggZmlsbD0id2hpdGUiIGQ9Ik02IDJoOGw2IDZ2MTJhMiAyIDAgMCAxLTIgMkg2YTIgMiAwIDAgMS0yLTJWNGEyIDIgMCAwIDEgMi0yem03IDEuNVY5aDUuNUwxMyAzLjV6TTcgMTN2MS41aDEwVjEzSDd6bTAgM3YxLjVoMTBWMTZIN3ptMC02djEuNWg0VjEwSDd6Ii8%2BPC9zdmc%2B&logoColor=white'></a> <a href='https://ai4ce.github.io/CityPedia/'><img src='https://img.shields.io/badge/Project-Page-green?logo=googlechrome&logoColor=white'></a> <a href='https://huggingface.co/collections/ai4ce/citypedia'><img src='https://img.shields.io/badge/Hugging%20Face-Models-ffcc4d?logo=huggingface&logoColor=black'></a>

[Ruixuan Zhang](https://ruixuanz.com), [Juexiao Zhang](https://juexzz.github.io/), [Zerun Liu](https://engineering.nyu.edu/student/zerun-liu), [Kaan Ozbay](https://engineering.nyu.edu/faculty/kaan-ozbay)✉, [Chen Feng](https://engineering.nyu.edu/faculty/chen-feng)✉

New York University. ✉ Corresponding authors.

![Teaser figure of CityPedia](assets/teaser.gif)

Every stage of the pipeline is in place for four backbones and three SAE families. Three
SAE checkpoints are released (`docs/MODEL_ZOO.md`); `docs/REPRODUCE.md` lists the commands
and says what "reproduce" means on different hardware. This version reproduces the main
results of the paper on the three public datasets (TSP6K, Cityscapes and BDD100K), the
comparison of the four backbones, and part of the comparison of SAE families. The other
experiments of the paper are not in this version.

## Getting Started

The default configuration is the main setting of the paper: TSP6K, CLIP ViT-L/14 at 224 px
(patch tokens of block 22), a TopK SAE with 16,384 atoms and k = 32, seed 0, the graph head
and B = 10 exemplar images. With the dataset in place, no option is needed.
[`docs/PIPELINE.md`](docs/PIPELINE.md) describes the stages one by one, the baselines and
the options; [`docs/REPRODUCE.md`](docs/REPRODUCE.md) has the commands per table.

### Installation

The environment is managed with [uv](https://docs.astral.sh/uv/). No container is needed.

```bash
uv sync
```

```bash
uv sync --extra qwen --extra pe
```

The extras add the packages that the Qwen3-VL-Embedding and PE-Core backbones need. Two
environment variables name the locations: `CITYPEDIA_DATA` (the downloaded datasets) and
`CITYPEDIA_OUT` (all products, default `./outputs`). The PE-Core backbone also needs a clone
of its model code, see ["PE-Core" in `docs/PIPELINE.md`](docs/PIPELINE.md#pe-core).

### Data Preparation

No image and no label is redistributed here. Download each dataset from its official source
under its own terms and unpack it under `$CITYPEDIA_DATA/<dataset>/`
([`docs/DATA.md`](docs/DATA.md)). Then run, once per dataset:

```bash
uv run python -m citypedia.run.prepare dataset=tsp6k    # check the dataset, build splits and patch targets
```

### Training

```bash
uv run python -m citypedia.run.extract    # patch tokens of the backbone (GPU)
uv run python -m citypedia.run.train      # the SAE (GPU)
```

### Evaluation

```bash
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
`dataset=cityscapes sae=batchtopk sae.k=16 seed=1`. The options, the baselines and the
rules for adding a backbone, an SAE family or an experiment are in
[`docs/PIPELINE.md`](docs/PIPELINE.md).

## Model Zoo

Three SAE checkpoints, one per dataset: CLIP ViT-L/14, TopK, 16,384 atoms, k = 32, seed 0.
[`docs/MODEL_ZOO.md`](docs/MODEL_ZOO.md) describes the file format and how to load one.

| Checkpoint | Size | Download |
|---|---|---|
| CityPedia-SAE-TSP6K | 134 MB | [Hugging Face](https://huggingface.co/ai4ce/CityPedia-SAE/blob/main/citypedia-sae-tsp6k-clip_vitl14-topk-m16384-k32-s0.safetensors) |
| CityPedia-SAE-Cityscapes | 134 MB | [Hugging Face](https://huggingface.co/ai4ce/CityPedia-SAE/blob/main/citypedia-sae-cityscapes-clip_vitl14-topk-m16384-k32-s0.safetensors) |
| CityPedia-SAE-BDD100K | 134 MB | [Hugging Face](https://huggingface.co/ai4ce/CityPedia-SAE/blob/main/citypedia-sae-bdd100k-clip_vitl14-topk-m16384-k32-s0.safetensors) |

## Citation

If you find this project useful, please consider citing our paper:

```bibtex
@article{zhang2026citypedia,
  title={CityPedia: Mask-Grounded Concept Acquisition for Urban Visual Analysis},
  author={Zhang, Ruixuan and Zhang, Juexiao and Liu, Zerun and Ozbay, Kaan and Feng, Chen},
  journal={arXiv preprint arXiv:2612.00548},
  year={2026}
}
```

## Licence

Code: Apache-2.0, see `LICENSE`.

Checkpoints: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Acknowledgment

This work was inspired by the amazing works
[PatchSAE](https://github.com/dynamical-inference/patchsae),
[DN-CBM](https://github.com/neuroexplicit-saar/Discover-then-Name) and
[Visual Chronicles](https://boyangdeng.com/visual-chronicles/). We also thank the authors of
the tools that this work uses: CLIP and SigLIP through
[OpenCLIP](https://github.com/mlfoundations/open_clip),
[Qwen3-VL-Embedding](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B),
[PE-Core](https://github.com/facebookresearch/perception_models) and
[SAM 3](https://github.com/facebookresearch/sam3).

This work was supported in part by NSF grants 2514030 and 2238968, by C2SMART, a Tier 1
University Transportation Center at New York University, and through the NYU IT High Performance
Computing resources, services, and staff expertise. The contents of this paper reflect only the
views of the authors, who are responsible for the facts, and do not represent the official views
of any sponsoring agency.
