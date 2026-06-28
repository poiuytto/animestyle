# Repository Manifest

Date: 2026-06-28

## Included Code

### Model

| File | Purpose |
| --- | --- |
| `src/model/section6_train_eval.py` | ResNet50 + GeM + BNNeck training/evaluation script for Section 6-style protocol. |
| `src/model/train_style_repr_minimal.py` | Compact representation-learning harness used for style representation experiments. |
| `src/model/train_miku_module_ablation.py` | GeM / BNNeck / baseline ablation on Miku+. |

### ASRD / LSASRD Evaluation

| File | Purpose |
| --- | --- |
| `src/evaluation/asrd/build_asrd_protocol_manifest.py` | Build author2021-style protocol manifests. |
| `src/evaluation/asrd/asrd_section6_smoke.py` | Smoke checks for Section 6 data/protocol assets. |
| `src/evaluation/asrd/asrd_failure_audit.py` | Failure-audit tooling for ASRD-style retrieval. |

No `ASR-main` source code is included.

### Miku+ Evaluation

| File | Purpose |
| --- | --- |
| `src/evaluation/miku/build_miku_finetune.py` | Generate Miku+ fine-tuning notebook. |
| `src/evaluation/miku/build_miku_inference_eval.py` | Generate Miku+ inference/reranking evaluation notebook. |
| `src/evaluation/miku/train_miku_m3_recipe_resnet_control.py` | Same-recipe ResNet50 control. |
| `src/evaluation/miku/prepare_miku_retrieval_frontend_assets.py` | Build frontend JSON and thumbnails from a local dataset copy. |
| `src/evaluation/miku/render_miku_tsne_mosaic.py` | Render t-SNE/mosaic assets for inspection. |

### Dataset Construction

| File | Purpose |
| --- | --- |
| `src/dataset/audit_miku_dataset.py` | Miku+ metadata and image-quality audit. |
| `src/dataset/collect_pixiv_user_top_bookmarks.py` | Pixiv user bookmark collector. |
| `src/dataset/collect_pixiv_artist_recent_expansion.py` | Pixiv recent-works collector for artist expansion. |
| `src/dataset/rebuild_pixiv_expansion_manifest_from_files.py` | Rebuild manifest metadata from existing files. |

### Web Demo

| Path | Purpose |
| --- | --- |
| `web_demo/dataset_display/` | Miku+ dataset and retrieval frontend source. |

## Included Metadata And Results

| Path | Purpose |
| --- | --- |
| `data/miku_metadata/` | Miku+ metadata snapshot only; no images. |
| `results/asrd_section6_results.md` | ASRD Section 6 result summary. |
| `results/miku_benchmark_summary.md` | Miku+ benchmark summary. |
| `results/style_repr_minimal_result_analysis.md` | Minimal representation result analysis. |

## Excluded

- AIGC pipeline code and AI generation demo.
- `ASR-main/`.
- ASRD images and `repro/asrd_section6/data_root/`.
- `data/miku_dataset/images/`.
- `data/pixiv_artist_recent_expansion*/images/`.
- `web_demo/**/node_modules/`.
- `web_demo/**/dist/`.
- `web_demo/**/thumbs/`.
- `models/**/*.pt`, `*.pth`, `*.safetensors`, `*.bin`.
- `remote.txt` and remote credentials.
- Pixiv tokens or token files.

## Rebuild Policy

This repository is intended to be reproducible from code plus metadata. Large
assets should be reconstructed or downloaded separately:

- Dataset images: rebuild via `src/dataset/` scripts, subject to Pixiv access
  and usage constraints.
- Checkpoints: place externally downloaded or trained weights under
  `checkpoints/`.
- Frontend thumbnails: regenerate with
  `src/evaluation/miku/prepare_miku_retrieval_frontend_assets.py`.
