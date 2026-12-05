# Dataset catalogue

Raw datasets are **not** committed. This page records provenance, licences
and how to obtain each dataset lawfully. "Unknown" means the information was
not available from the official source; nothing here is guessed.

## In use

### CAUCAFall

| Field | Value |
| --- | --- |
| Official source | Mendeley Data — https://data.mendeley.com/datasets/7w7fccy7ky/4 |
| DOI | 10.17632/7w7fccy7ky.4 (version 4, published 12 July 2022) |
| Authors | Jose Camilo Eraso, Elena Muñoz, Mariela Muñoz, Jesus Pinto (Universidad del Cauca; Universidad de la Amazonia) |
| Licence | **CC BY 4.0** — redistribution and commercial use permitted with attribution |
| Access | Public download, no login. Full archive ≈ 8.3 GB, mostly per-frame PNGs |
| Content | 10 subjects × 10 activities = 100 videos. Falls: forward, backward, left, right, from sitting. ADLs: walk, hop, pick up object, sit down, kneel |
| Labels | Per-frame YOLO-format box files `class cx cy w h`, `classes.txt` = `nofall`, `fall`; labelled manually by the authors |
| Recording | Staged by volunteers in a home-like indoor room, single fixed camera. The dataset page states a HIKVISION IR camera at 23 fps / 1080×960; **the AVI files we probed are 720×480 at 20 fps** — we use the probed values |
| Restrictions on demos / derived models | None beyond CC BY 4.0 attribution |

**Citation**

> Eraso, J. C.; Muñoz, E.; Muñoz, M.; Pinto, J. (2022). *Dataset CAUCAFall*.
> Mendeley Data, V4. https://doi.org/10.17632/7w7fccy7ky.4

**How to obtain**

```bash
python scripts/fetch_caucafall.py --out data/raw/caucafall
```

The script uses HTTP range requests to extract only the 100 `.avi` files,
the per-frame label `.txt` files and `Dataset details.xlsx` from the remote
archive (≈ 135 MB instead of 8.3 GB).

**Label mapping**

| Folder | `activity_label` |
| --- | --- |
| Fall backwards / forward / left / right / sitting | `Fall` |
| Hop, Kneel, Pick up object, Sit down, Walk | `Non-fall` |

The folder → label mapping is documented by the dataset. Annotated fall
start/end times come from the per-frame labels (first/last frame labelled
`fall`, frame *k* → `(k-1)/fps` seconds), never from filenames. Rows whose
labels are inconsistent are listed in [dataset-summary.md](dataset-summary.md).

## Evaluated but not used (yet)

### Kaggle — "Fall Detection Dataset" (uttejkumarkandagatla)

- URL: https://www.kaggle.com/datasets/uttejkumarkandagatla/fall-detection-dataset
- Licence (Kaggle metadata): "Database: Open Database, Contents: © Original Authors"
  — contents rights stay with the original authors; check before redistribution.
- **Images, not video** (374 train / 111 val images with boxes; classes Fall
  Detected / Walking / Sitting). Unsuitable for the temporal classifier;
  could be used for a single-frame posture sanity check only.
- Requires a Kaggle account to download.

### Kaggle — "Fall Video Dataset" (payutch)

- URL: https://www.kaggle.com/datasets/payutch/fall-video-dataset
- Licence declared by uploader: CC0. It is a **compilation** of upstream
  datasets (Fall Vision — Harvard Dataverse doi:10.7910/DVN/75QPKK; a Figshare
  dataset of 29 subjects; the Université de Montréal Multiple Cameras Fall
  dataset). The upstream licences were not verified, so the CC0 label should
  not be relied on until they are.
- ≈ 16.5 GB; label definitions not documented in the Kaggle metadata.
- Candidate for **cross-dataset evaluation** once downloaded (requires a
  Kaggle account) and upstream terms are checked.

### Le2i Fall Detection Dataset

- The official page (imvia.u-bourgogne.fr → imvia.ube.fr) returned HTTP 404
  when checked on 2026-12-06. Licence and access terms are therefore Unknown.
  Unofficial mirrors exist but were not used because their redistribution
  rights are unclear.

## Splits

`scripts/create_splits.py` assigns whole **subjects** to train / validation /
test (seeded, deterministic), so no person appears in more than one split.
With a single dataset there is no cross-dataset test yet; that is a known
limitation (see [model-evaluation.md](model-evaluation.md)).
