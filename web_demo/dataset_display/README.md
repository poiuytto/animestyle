# Miku Dataset Retrieval App

Interactive frontend for inspecting the Miku-centered Pixiv dataset and the
current ASRSE M3 retrieval results.

## Views

- `Retrieval`: inspect one query and its current top matches.
- `Dataset Map`: pan/zoom over the t-SNE coordinate map. Low zoom uses light
  point rendering; high zoom loads sharper thumbnails dynamically.
- `Failures`: inspect low-AP misses, wrong top-1 examples, and correct top-1
  examples.

The UI intentionally does not expose retrieval-strategy comparisons.

## Data Assets

Regenerate static assets from the repository root:

```powershell
python .\scripts\prepare_miku_retrieval_frontend_assets.py
```

The query JSONL is used only to recover the query split. `Top matches`,
`Correct artist ranks`, AP, and Hit@1 are recomputed from the local ASRSE M3
embedding cache so all retrieval fields share the same ranking source. Per-query
visual duplicates are removed from the gallery with a lightweight perceptual
hash before ranking.

This writes:

```text
web_demo/miku_retrieval_app/public/data/
web_demo/miku_retrieval_app/public/thumbs/
```

## Run

```powershell
cd .\web_demo\miku_retrieval_app
npm install
npm run dev
```

Open:

```text
http://127.0.0.1:5174
```

## Build

```powershell
npm run build
```
