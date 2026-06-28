# Data Assets

This repository includes metadata only.

## Miku+ Metadata

```text
miku_metadata/artists.json
miku_metadata/image.txt
miku_metadata/metadata.csv
```

The original image files are excluded. To rebuild a local image copy, use the
Pixiv collection scripts in `../src/dataset/` with your own Pixiv refresh token.

Example:

```powershell
$env:PIXIV_REFRESH_TOKEN = "<your-refresh-token>"
python ..\src\dataset\collect_pixiv_artist_recent_expansion.py `
  --user-id-file artist_ids.txt `
  --output-dir pixiv_artist_recent_expansion `
  --limit-per-user 80
```

For a bookmark-based single-user reference scrape:

```powershell
$env:PIXIV_REFRESH_TOKEN = "<your-refresh-token>"
python ..\src\dataset\collect_pixiv_user_top_bookmarks.py `
  --user-id 61513 `
  --limit 40 `
  --output-dir pixiv_user_61513_recent_40
```

Audit a local rebuilt dataset:

```powershell
python ..\src\dataset\audit_miku_dataset.py --dataset-dir miku_dataset
```
