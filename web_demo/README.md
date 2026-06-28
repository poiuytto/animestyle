# Web Demo

This repository includes the dataset display demo only.

## Dataset Display Demo

Path:

```text
web_demo/dataset_display/
```

Purpose:

- Inspect Miku+ dataset metadata.
- Browse retrieval examples and failure cases.
- Display t-SNE/map data when generated assets are available.

Run:

```powershell
cd web_demo\dataset_display
npm install
npm run dev
```

The repository includes JSON metadata in `public/data/`, but full image
thumbnails are excluded. Regenerate thumbnails from a local dataset image copy
with:

```powershell
python ..\..\src\evaluation\miku\prepare_miku_retrieval_frontend_assets.py
```
