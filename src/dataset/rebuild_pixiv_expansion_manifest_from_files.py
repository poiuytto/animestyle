"""Rebuild an expansion metadata manifest from downloaded Pixiv image files.

This is a recovery utility for interrupted collection runs. It scans
`images/artist_<id>/recent_rank_<rank>_illust_<illust_id>_p<page>.*`, fetches
Pixiv `illust_detail` metadata when a refresh token is available, and rewrites
the dataset manifests.

The Pixiv token is read from --token or PIXIV_REFRESH_TOKEN and is never saved.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from pixivpy3 import AppPixivAPI
except Exception:
    AppPixivAPI = None  # type: ignore[assignment]


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "data" / "pixiv_artist_recent_expansion_v1_batch2"
DEFAULT_MIKU_DATASET_DIR = ROOT / "data" / "miku_dataset"

RECENT_RE = re.compile(r"recent_rank_(?P<rank>\d+)_illust_(?P<illust_id>\d+)_p(?P<page>\d+)\.[^.]+$")
MIKU_RE = re.compile(r"miku_dataset_(?P<role>miku|other)_(?P<illust_id>\d+)\.[^.]+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--miku-dataset-dir", type=Path, default=DEFAULT_MIKU_DATASET_DIR)
    parser.add_argument("--token", default=None)
    parser.add_argument("--token-file", type=Path, default=None)
    parser.add_argument("--token-env", default="PIXIV_REFRESH_TOKEN")
    parser.add_argument("--sleep", type=float, default=0.35)
    parser.add_argument("--no-pixiv-detail", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=50)
    return parser.parse_args()


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(str(value).strip()))
    except Exception:
        return default


def auth(token: str) -> Any:
    if AppPixivAPI is None:
        raise RuntimeError("pixivpy3 is not installed. Run `python -m pip install pixivpy3`.")
    api = AppPixivAPI()
    api.set_accept_language("en-US")
    api.auth(refresh_token=token)
    print(f"Authenticated as Pixiv user {api.user_id}")
    return api


def read_token(args: argparse.Namespace) -> str | None:
    if args.token:
        return args.token
    if args.token_file:
        return args.token_file.read_text(encoding="utf-8").strip()
    return os.environ.get(args.token_env)


def tags_of(illust: Any) -> list[str]:
    tags = []
    for tag in getattr(illust, "tags", []) or []:
        tags.append(str(getattr(tag, "name", tag)))
    return tags


def infer_is_miku(title: str, tags: str) -> bool:
    text = f"{title} {tags}".lower()
    return "miku" in text or "hatsune" in text


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_miku_metadata(miku_dir: Path) -> dict[int, dict[str, Any]]:
    path = miku_dir / "metadata.csv"
    rows: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows[safe_int(row.get("image_id"))] = row
    return rows


def artist_id_from_path(path: Path) -> int:
    for part in path.parts:
        if part.startswith("artist_"):
            return safe_int(part.removeprefix("artist_"))
    return 0


def file_row_without_detail(path: Path, output_dir: Path) -> dict[str, Any] | None:
    artist_id = artist_id_from_path(path)
    match = RECENT_RE.match(path.name)
    if not match:
        return None
    illust_id = safe_int(match.group("illust_id"))
    rank = safe_int(match.group("rank"))
    page_idx = safe_int(match.group("page"))
    rel = str(path.relative_to(output_dir)).replace("\\", "/")
    return {
        "source_dataset": "pixiv_recent",
        "source_kind": "recent_download",
        "artist_id": artist_id,
        "artist_name": "",
        "illust_id": illust_id,
        "page_index": page_idx,
        "rank_within_artist": rank,
        "title": "",
        "is_miku": False,
        "role": "other",
        "bookmarks": "",
        "total_view": "",
        "type": "",
        "x_restrict": "",
        "illust_ai_type": "",
        "width": "",
        "height": "",
        "page_count": "",
        "downloaded_pages": 1,
        "create_date": "",
        "tags": "",
        "pixiv_url": f"https://www.pixiv.net/artworks/{illust_id}",
        "file_path": rel,
        "original_file_path": "",
        "status": "exists",
        "metadata_status": "filename_only",
    }


def row_from_detail(base: dict[str, Any], illust: Any) -> dict[str, Any]:
    user = getattr(illust, "user", None)
    tags = "|".join(tags_of(illust))
    title = str(getattr(illust, "title", "") or "")
    is_miku = infer_is_miku(title, tags)
    row = dict(base)
    row.update(
        {
            "artist_id": safe_int(getattr(user, "id", 0), safe_int(base.get("artist_id"))) or safe_int(base.get("artist_id")),
            "artist_name": str(getattr(user, "name", "")),
            "title": title,
            "is_miku": is_miku,
            "role": "miku" if is_miku else "other",
            "bookmarks": safe_int(getattr(illust, "total_bookmarks", 0)),
            "total_view": safe_int(getattr(illust, "total_view", 0)),
            "type": str(getattr(illust, "type", "")),
            "x_restrict": safe_int(getattr(illust, "x_restrict", 0)),
            "illust_ai_type": safe_int(getattr(illust, "illust_ai_type", 0)),
            "width": safe_int(getattr(illust, "width", 0)),
            "height": safe_int(getattr(illust, "height", 0)),
            "page_count": safe_int(getattr(illust, "page_count", 1), 1),
            "create_date": str(getattr(illust, "create_date", "") or ""),
            "tags": tags,
            "metadata_status": "pixiv_detail",
        }
    )
    return row


def miku_overlap_row(path: Path, output_dir: Path, miku_rows: dict[int, dict[str, Any]]) -> dict[str, Any] | None:
    artist_id = artist_id_from_path(path)
    match = MIKU_RE.match(path.name)
    if not match:
        return None
    illust_id = safe_int(match.group("illust_id"))
    src = miku_rows.get(illust_id, {})
    role = match.group("role")
    rel = str(path.relative_to(output_dir)).replace("\\", "/")
    return {
        "source_dataset": "miku_dataset",
        "source_kind": "existing_overlap",
        "artist_id": artist_id,
        "artist_name": src.get("artist_name", ""),
        "illust_id": illust_id,
        "page_index": 0,
        "rank_within_artist": "",
        "title": src.get("title", ""),
        "is_miku": role == "miku",
        "role": role,
        "bookmarks": safe_int(src.get("bookmarks")),
        "total_view": "",
        "type": "illust",
        "x_restrict": "",
        "illust_ai_type": "",
        "width": safe_int(src.get("width")),
        "height": safe_int(src.get("height")),
        "page_count": 1,
        "downloaded_pages": 1,
        "create_date": "",
        "tags": src.get("tags", ""),
        "pixiv_url": f"https://www.pixiv.net/artworks/{illust_id}",
        "file_path": rel,
        "original_file_path": "",
        "status": "exists",
        "metadata_status": "miku_dataset_metadata" if src else "filename_only",
    }


def artist_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_artist: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_artist[safe_int(row.get("artist_id"))].append(row)
    out = []
    for artist_id, artist_rows in sorted(by_artist.items()):
        source_counts = Counter(str(r.get("source_dataset", "")) for r in artist_rows)
        role_counts = Counter(str(r.get("role", "")) for r in artist_rows)
        names = [str(r.get("artist_name", "")) for r in artist_rows if r.get("artist_name")]
        dates = [str(r.get("create_date", "")) for r in artist_rows if r.get("create_date")]
        out.append(
            {
                "artist_id": artist_id,
                "artist_name": names[0] if names else "",
                "total": len(artist_rows),
                "pixiv_recent": source_counts["pixiv_recent"],
                "miku_dataset": source_counts["miku_dataset"],
                "miku": role_counts["miku"],
                "other": role_counts["other"],
                "earliest_recent_date": min(dates) if dates else "",
                "latest_recent_date": max(dates) if dates else "",
            }
        )
    return out


def save_outputs(output_dir: Path, rows: list[dict[str, Any]], failures: list[dict[str, Any]], suffix: str = "") -> None:
    stem = f".{suffix}" if suffix else ""
    recent_rows = [r for r in rows if r.get("source_dataset") == "pixiv_recent"]
    miku_rows = [r for r in rows if r.get("source_dataset") == "miku_dataset"]
    write_csv(output_dir / f"metadata{stem}.csv", rows)
    write_json(output_dir / f"metadata{stem}.json", rows)
    write_csv(output_dir / f"recent_manifest{stem}.csv", recent_rows)
    write_json(output_dir / f"recent_manifest{stem}.json", recent_rows)
    write_csv(output_dir / f"miku_overlap_manifest{stem}.csv", miku_rows)
    write_json(output_dir / f"miku_overlap_manifest{stem}.json", miku_rows)
    write_csv(output_dir / f"artist_summary{stem}.csv", artist_summary(rows))
    write_json(output_dir / f"failures{stem}.json", failures)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    image_root = output_dir / "images"
    if not image_root.exists():
        raise FileNotFoundError(f"Missing image directory: {image_root}")

    api = None
    if not args.no_pixiv_detail:
        token = read_token(args)
        if not token:
            raise RuntimeError(
                f"Missing Pixiv token. Set {args.token_env}, pass --token, "
                "pass --token-file, or use --no-pixiv-detail."
            )
        api = auth(token)

    miku_meta = load_miku_metadata(args.miku_dataset_dir)
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    detail_cache: dict[int, Any] = {}

    paths = sorted(image_root.glob("artist_*/*"))
    for idx, path in enumerate(paths, start=1):
        if not path.is_file():
            continue
        miku_row = miku_overlap_row(path, output_dir, miku_meta)
        if miku_row is not None:
            rows.append(miku_row)
            continue

        base = file_row_without_detail(path, output_dir)
        if base is None:
            failures.append({"file_path": str(path), "reason": "unrecognized_filename"})
            continue

        illust_id = safe_int(base.get("illust_id"))
        if api is None:
            rows.append(base)
        else:
            try:
                if illust_id not in detail_cache:
                    result = api.illust_detail(illust_id)
                    detail_cache[illust_id] = getattr(result, "illust", None)
                    time.sleep(args.sleep)
                illust = detail_cache[illust_id]
                if illust is None:
                    raise RuntimeError("illust_detail returned no illust")
                rows.append(row_from_detail(base, illust))
            except Exception as exc:
                row = dict(base)
                row["metadata_status"] = "detail_failed"
                rows.append(row)
                failures.append({"file_path": str(path), "illust_id": illust_id, "reason": str(exc)})

        if args.checkpoint_every > 0 and idx % args.checkpoint_every == 0:
            save_outputs(output_dir, rows, failures, suffix="rebuilt_partial")
            print(f"Processed {idx}/{len(paths)} files; rows={len(rows)} failures={len(failures)}")

    rows = sorted(
        rows,
        key=lambda row: (
            safe_int(row.get("artist_id")),
            str(row.get("source_dataset")),
            safe_int(row.get("rank_within_artist")),
            safe_int(row.get("illust_id")),
            safe_int(row.get("page_index")),
        ),
    )
    save_outputs(output_dir, rows, failures)
    write_json(
        output_dir / "rebuild_audit.json",
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "output_dir": str(output_dir),
            "image_files": len(paths),
            "rows": len(rows),
            "recent_rows": sum(1 for r in rows if r.get("source_dataset") == "pixiv_recent"),
            "miku_overlap_rows": sum(1 for r in rows if r.get("source_dataset") == "miku_dataset"),
            "failures": len(failures),
            "metadata_status_counts": dict(Counter(str(r.get("metadata_status", "")) for r in rows)),
        },
    )
    print(f"Saved rebuilt metadata: {output_dir / 'metadata.csv'}")
    print(f"Rows: {len(rows)} | failures: {len(failures)}")


if __name__ == "__main__":
    main()
