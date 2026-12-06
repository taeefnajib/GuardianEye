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

### UR Fall Detection Dataset (URFD)

| Field | Value |
| --- | --- |
| Source | https://fenix.ur.edu.pl/~mkepski/ds/uf.html |
| Citation | B. Kwolek, M. Kepski, "Human fall detection on embedded platform using depth maps and wireless accelerometer", *Computer Methods and Programs in Biomedicine* 117(3), 2014, 489–501 |
| Licence | CC BY-NC-SA 4.0, "intended for non-commercial academic use" (dataset page). Contact the authors for commercial use. Derived models and demos must stay non-commercial with attribution |
| Access | Direct download, no registration (`scripts/fetch_urfd.py`, ~90 MB for what we use) |
| Used | Camera 0 only (Kinect parallel to the floor): 30 fall + 40 ADL sequences, 30 fps |
| Format | MP4 with depth (left) and RGB (right) side by side; we keep the RGB half, 320×240 (`scripts/build_urfd_manifest.py`) |
| Labels | Per-frame posture labels (−1 not lying, 0 falling, 1 lying on the ground) in `urfall-cam0-falls.csv` / `urfall-cam0-adls.csv`, one row per video frame. Fall interval = first "falling" frame to end of clip (same convention as CAUCAFall) |
| Subjects | Not published per sequence → `subject_id = Unknown` |
| Notes | Staged in an office/lab. Several ADL sequences include intentional lying down (lying frames present in the labels): useful hard negatives. ADL activity types are not given per sequence, so the catalogue does not name them |

**Role (v4): training + held-out test.** Without subject IDs, URFD is split
by sequence number in contiguous blocks: fall-21–30 and adl-31–40 form the
test set; the remaining 50 clips form 4 cross-validation blocks (`cv_group`
URFD-B0..B3). The same person may appear in train and test. (v3 used all 70
clips as a pure external test; those results are kept in
`artifacts/metrics/evaluation_urfd_all_caucafall_only.json`.)

**Scene confound:** all falls are recorded in one office, while daily
activities span a living room (adl-01–11), a dark room (12–23), the office
(24–29 crouching; 31–35 deliberate floor activity) and a bedroom (30, 36–40).
A model can partly learn the room instead of the motion; see
model-evaluation.md.

## Evaluated but not used (yet)

Also surveyed on 2026-12-06: *Fall Vision* (Harvard Dataverse, CC0, but about
50 GB with folder-level labels only); *GMDCSA-24* (1.1 GB, but its MIT and
CC BY 4.0 licence statements conflict and the record has no description);
a Figshare video set of 2,017 recordings (no licence stated, so not usable);
the Multiple Cameras Fall Dataset (page blocked automated access).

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
URFD clips are added to `train.csv` / `test.csv` by `scripts/build_urfd_manifest.py`
(contiguous sequence blocks; see above). Re-run it after `create_splits.py`.
