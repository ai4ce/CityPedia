# Data

This repository redistributes no image and no label. It holds image-id lists (`splits/`)
and SHA-256 lists of the dataset files (`checksums/`), and it checks what you downloaded.

Set `CITYPEDIA_DATA` to a folder and unpack each dataset into `$CITYPEDIA_DATA/<dataset>/`.

| Dataset | Folder | Files to get | Terms |
|---|---|---|---|
| Cityscapes | `cityscapes/` | `leftImg8bit_trainvaltest.zip`, `gtFine_trainvaltest.zip` from the Cityscapes site (registration needed) | the Cityscapes licence: non-commercial use, no redistribution |
| BDD100K | `bdd100k/` | the 10K images and the semantic segmentation labels of the BDD100K release (`images/10k`, `labels/sem_seg/masks`) | the BDD100K licence |
| TSP6K | `tsp6k/` | `TSP6K_release.zip` from the link on the dataset's project page | as stated by the dataset authors |

Expected layout after unpacking (see `conf/dataset/<dataset>.yaml`):

```
cityscapes/leftImg8bit/{train,val}/<city>/<id>_leftImg8bit.png
cityscapes/gtFine/{train,val}/<city>/<id>_gtFine_labelIds.png
bdd100k/images/10k/{train,val}/<id>.jpg
bdd100k/labels/sem_seg/masks/{train,val}/<id>.png
tsp6k/image/<id>.jpg
tsp6k/label_trainval/<id>_sem.png
tsp6k/split/{train,val}.txt
```

Then, once per dataset:

```bash
uv run python -m citypedia.run.prepare dataset=cityscapes
```

`prepare` does four things, all deterministic:

1. It hashes every image and label and compares them with `checksums/<dataset>.sha256`. A
   mismatch stops the run. Several copies of BDD100K circulate with different label files;
   this step tells you whether yours is the one the paper used.
2. It builds three roles. The official validation part is the **test** role. The official
   training part is split by groups into **training** and **validation** (about 10 % of the
   images). A group is a city and sequence (Cityscapes), a source video (BDD100K) or a
   single image (TSP6K, whose file names carry no scene).
3. It builds three exemplar orders (seeds 41, 42, 43). A budget of B exemplar images is the
   first B images of an order, so budgets are nested. An order takes one image from every
   group before a second image from any group.
4. It writes, per role, fractional patch targets on the patch grid and per-patch pixel
   counts. Roles and orders are compared with the lists in `splits/`.

Classes: the 19 evaluated classes for Cityscapes and BDD100K, 21 classes for TSP6K.
