# Anime Style Representation

Code release for anime artist-style representation, benchmark evaluation, and
Miku+ dataset construction. This repository contains the non-AIGC part of the
project: representation learning code, ASRD/Miku+ evaluation scripts, Pixiv
dataset construction utilities, metadata snapshots, and a dataset display demo.

## Scope

Included:

- ResNet50 + GeM + BNNeck style representation training/evaluation scripts.
- ASRD/LSASRD-style Section 6 evaluation helpers.
- Miku+ evaluation, reranking, ablation, and visualization scripts.
- Miku+ metadata snapshot. Full images are not included.
- Pixiv collection and manifest-rebuild scripts for reconstructing datasets.
- Dataset display web demo.
- Result summaries for the non-AIGC benchmark route.

Excluded:

- AIGC generation pipelines and generation demos.
- `ASR-main` source code.
- Full image datasets and generated thumbnails.
- Large checkpoints and third-party model weights.
- Remote credentials, Pixiv refresh tokens, and local machine configuration.

## Directory Layout

```text
animestyle/
  README.md
  MANIFEST.md
  requirements.txt
  checkpoints/
  data/
    miku_metadata/
  results/
  src/
    model/
    evaluation/
      asrd/
      miku/
    dataset/
  web_demo/
    dataset_display/
```

## Installation

Python environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The dataset display demo additionally requires Node.js:

```powershell
cd web_demo\dataset_display
npm install
```

## Data

This repository includes metadata only:

```text
data/miku_metadata/artists.json
data/miku_metadata/image.txt
data/miku_metadata/metadata.csv
```

The full Pixiv image files are excluded. To rebuild local images, use the
scripts under `src/dataset/` with your own Pixiv refresh token supplied through
an environment variable.

```powershell
$env:PIXIV_REFRESH_TOKEN = "<your-refresh-token>"
python src\dataset\collect_pixiv_artist_recent_expansion.py `
  --user-id-file path\to\artist_ids.txt `
  --output-dir data\pixiv_artist_recent_expansion `
  --limit-per-user 80
```

## Main Entry Points

Model / representation:

```text
src/model/section6_train_eval.py
src/model/train_style_repr_minimal.py
src/model/train_miku_module_ablation.py
```

ASRD / LSASRD evaluation:

```text
src/evaluation/asrd/build_asrd_protocol_manifest.py
src/evaluation/asrd/asrd_section6_smoke.py
src/evaluation/asrd/asrd_failure_audit.py
```

Miku+ evaluation:

```text
src/evaluation/miku/build_miku_finetune.py
src/evaluation/miku/build_miku_inference_eval.py
src/evaluation/miku/train_miku_m3_recipe_resnet_control.py
src/evaluation/miku/prepare_miku_retrieval_frontend_assets.py
src/evaluation/miku/render_miku_tsne_mosaic.py
```

Dataset construction:

```text
src/dataset/audit_miku_dataset.py
src/dataset/collect_pixiv_user_top_bookmarks.py
src/dataset/collect_pixiv_artist_recent_expansion.py
src/dataset/rebuild_pixiv_expansion_manifest_from_files.py
```

## Quick Checks

```powershell
python src\evaluation\asrd\asrd_section6_smoke.py --help
python src\model\section6_train_eval.py --help
python src\dataset\audit_miku_dataset.py --dataset-dir data\miku_metadata
```

Dataset display demo:

```powershell
cd web_demo\dataset_display
npm install
npm run dev
```

## Checkpoints

Large checkpoints are not included. See `checkpoints/README.md` for expected
placement.

## License

License has not been selected yet.
