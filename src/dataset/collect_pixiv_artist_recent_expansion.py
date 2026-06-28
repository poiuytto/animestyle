"""Build the first Pixiv artist-recent expansion dataset.

The script collects recent Pixiv illustrations for a fixed list of artist
user_ids, then merges any overlapping records from the local Miku dataset.

Pixiv access requires a refresh token:

    set PIXIV_REFRESH_TOKEN=...
    python scripts/collect_pixiv_artist_recent_expansion.py

Use --skip-pixiv to build only the local overlap subset and validate the merge
logic without network credentials.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

try:
    from pixivpy3 import AppPixivAPI
except Exception:
    AppPixivAPI = None  # type: ignore[assignment]


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "data" / "pixiv_artist_recent_expansion_v1"
DEFAULT_MIKU_DATASET_DIR = ROOT / "data" / "miku_dataset"

DEFAULT_USER_IDS = [
    5445450,
    21479436,
    3330425,
    3163457,
    34301427,
    11211325,
    7774279,
    103410,
    11525066,
    1499614,
    17089321,
    1547390,
    431873,
    2131660,
    212801,
    3439325,
    122730,
    188106,
    18030901,
    1337257,
    163536,
    2764844,
    3569577,
    2884760,
    14292311,
    299299,
    75231800,
    488766,
    8066934,
    5838770,
]

AI_TAG_FRAGMENTS = {
    "ai-generated",
    "ai generated",
    "ai生成",
    "aiイラスト",
    "aiart",
    "novelai",
    "stable diffusion",
    "midjourney",
}

MIKU_TAG_FRAGMENTS = {
    "初音ミク",
    "hatsune miku",
    "miku",
    "ミク",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--user-ids",
        nargs="*",
        type=int,
        default=None,
        help="Pixiv user IDs. Defaults to the first expansion artist batch.",
    )
    parser.add_argument(
        "--user-id-file",
        type=Path,
        default=None,
        help="Optional text file with one user_id per line.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--miku-dataset-dir", type=Path, default=DEFAULT_MIKU_DATASET_DIR)
    parser.add_argument("--limit-per-user", type=int, default=80)
    parser.add_argument("--max-pages", type=int, default=200)
    parser.add_argument("--types", default="illust", help="Comma-separated Pixiv work types.")
    parser.add_argument("--token", default=None)
    parser.add_argument("--token-file", type=Path, default=None)
    parser.add_argument("--token-env", default="PIXIV_REFRESH_TOKEN")
    parser.add_argument("--sleep", type=float, default=0.6)
    parser.add_argument("--download-sleep", type=float, default=0.4)
    parser.add_argument("--image-size", choices=["original", "large", "medium"], default="original")
    parser.add_argument("--multi-page", choices=["first", "all"], default="first")
    parser.add_argument("--min-width", type=int, default=512)
    parser.add_argument("--min-height", type=int, default=512)
    parser.add_argument("--include-r18", action="store_true")
    parser.add_argument("--include-ai", action="store_true")
    parser.add_argument("--copy-miku-overlap", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Fetch metadata but do not download Pixiv images.")
    parser.add_argument("--skip-pixiv", action="store_true", help="Only merge local Miku-dataset overlaps.")
    return parser.parse_args()


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(str(value).strip()))
    except Exception:
        return default


def bool_from_text(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "miku"}


def read_user_ids(args: argparse.Namespace) -> list[int]:
    ids: list[int] = []
    if args.user_ids:
        ids.extend(args.user_ids)
    if args.user_id_file:
        with args.user_id_file.open("r", encoding="utf-8") as f:
            for line in f:
                text = line.strip()
                if text and not text.startswith("#"):
                    ids.append(int(text))
    if not ids:
        ids = list(DEFAULT_USER_IDS)
    return sorted(dict.fromkeys(ids))


def read_token(args: argparse.Namespace) -> str | None:
    if args.token:
        return args.token
    if args.token_file:
        return args.token_file.read_text(encoding="utf-8").strip()
    return os.environ.get(args.token_env)


def auth(token: str) -> Any:
    if AppPixivAPI is None:
        raise RuntimeError("pixivpy3 is not installed. Run `python -m pip install pixivpy3`.")
    api = AppPixivAPI()
    api.set_accept_language("en-US")
    api.auth(refresh_token=token)
    print(f"Authenticated as Pixiv user {api.user_id}")
    return api


def next_offset_from_result(result: Any, fallback_offset: int, batch_size: int) -> int | None:
    next_url = getattr(result, "next_url", None)
    if not next_url:
        return None
    try:
        query = parse_qs(urlparse(str(next_url)).query)
        if "offset" in query:
            return int(query["offset"][0])
    except Exception:
        pass
    return fallback_offset + batch_size


def tags_of(illust: Any) -> list[str]:
    tags = []
    for tag in getattr(illust, "tags", []) or []:
        tags.append(str(getattr(tag, "name", tag)))
    return tags


def joined_tags(illust: Any) -> str:
    return "|".join(tags_of(illust))


def title_of(illust: Any) -> str:
    return str(getattr(illust, "title", "") or "")


def is_ai_work(illust: Any) -> bool:
    if safe_int(getattr(illust, "illust_ai_type", 0)) == 2:
        return True
    text = f"{title_of(illust)} {' '.join(tags_of(illust))}".lower()
    return any(fragment.lower() in text for fragment in AI_TAG_FRAGMENTS)


def infer_is_miku(title: str, tags: str) -> bool:
    text = f"{title} {tags}".lower()
    return any(fragment.lower() in text for fragment in MIKU_TAG_FRAGMENTS)


def passes_filters(illust: Any, args: argparse.Namespace) -> tuple[bool, str]:
    if not args.include_r18 and safe_int(getattr(illust, "x_restrict", 0)) != 0:
        return False, "r18"
    if not args.include_ai and is_ai_work(illust):
        return False, "ai"
    width = safe_int(getattr(illust, "width", 0))
    height = safe_int(getattr(illust, "height", 0))
    if width < args.min_width or height < args.min_height:
        return False, "small"
    return True, "ok"


def create_date_key(illust: Any) -> str:
    return str(getattr(illust, "create_date", "") or "")


def fetch_user_illusts(api: Any, user_id: int, work_type: str, max_pages: int, sleep_s: float) -> list[Any]:
    works: dict[int, Any] = {}
    offset = 0
    for page in range(max_pages):
        print(f"Fetching user={user_id} type={work_type} page={page + 1} offset={offset}")
        result = api.user_illusts(user_id, type=work_type, offset=offset)
        illusts = list(getattr(result, "illusts", []) or [])
        if not illusts:
            break
        for illust in illusts:
            works[int(illust.id)] = illust
        nxt = next_offset_from_result(result, offset, len(illusts))
        if nxt is None or nxt == offset:
            break
        offset = nxt
        time.sleep(sleep_s)
    return list(works.values())


def detail_illust(api: Any, illust: Any, sleep_s: float) -> Any:
    try:
        result = api.illust_detail(int(illust.id))
        detailed = getattr(result, "illust", None)
        if detailed is not None:
            time.sleep(sleep_s)
            return detailed
    except Exception as exc:
        print(f"  warning: illust_detail failed for {int(illust.id)}: {exc}")
    return illust


def ranked_recent(works: list[Any]) -> list[Any]:
    return sorted(works, key=lambda illust: (create_date_key(illust), int(illust.id)), reverse=True)


def image_urls_for_work(illust: Any, image_size: str, multi_page: str) -> list[tuple[int, str]]:
    page_count = safe_int(getattr(illust, "page_count", 1), 1)
    meta_pages = list(getattr(illust, "meta_pages", []) or [])
    urls: list[tuple[int, str]] = []

    if page_count > 1 and meta_pages:
        pages = meta_pages if multi_page == "all" else meta_pages[:1]
        for page_idx, page in enumerate(pages):
            image_urls = page.get("image_urls", {}) if isinstance(page, dict) else getattr(page, "image_urls", {})
            url = str(image_urls.get(image_size) or image_urls.get("original") or image_urls.get("large") or "")
            if url:
                urls.append((page_idx, url))
        return urls

    if image_size == "original":
        meta_single = getattr(illust, "meta_single_page", {}) or {}
        if isinstance(meta_single, dict) and meta_single.get("original_image_url"):
            return [(0, str(meta_single["original_image_url"]))]

    image_urls = getattr(illust, "image_urls", {}) or {}
    url = str(
        image_urls.get(image_size)
        or image_urls.get("large")
        or image_urls.get("medium")
        or image_urls.get("square_medium")
        or ""
    )
    return [(0, url)] if url else []


def extension_from_url(url: str) -> str:
    suffix = Path(url.split("?", 1)[0]).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
        return ".jpg" if suffix == ".jpeg" else suffix
    return ".jpg"


def copy_existing_miku_image(
    src: Path,
    row: dict[str, Any],
    output_dir: Path,
    overwrite: bool,
) -> tuple[str, str]:
    role = "miku" if bool_from_text(row.get("is_miku")) else "other"
    artist_id = str(row.get("artist_id", "")).strip()
    image_id = str(row.get("image_id", "")).strip()
    suffix = src.suffix.lower() if src.suffix else ".jpg"
    rel = Path("images") / f"artist_{artist_id}" / f"miku_dataset_{role}_{image_id}{suffix}"
    dest = output_dir / rel
    if dest.exists() and not overwrite:
        return str(rel).replace("\\", "/"), "exists"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return str(rel).replace("\\", "/"), "copied"


def load_miku_overlap_records(
    miku_dir: Path,
    user_ids: set[int],
    output_dir: Path,
    copy_images: bool,
    overwrite: bool,
) -> tuple[list[dict[str, Any]], set[int]]:
    metadata_path = miku_dir / "metadata.csv"
    image_root = miku_dir / "images"
    if not metadata_path.exists():
        return [], set()

    records: list[dict[str, Any]] = []
    existing_illust_ids: set[int] = set()
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            artist_id = safe_int(row.get("artist_id"))
            if artist_id not in user_ids:
                continue
            image_id = safe_int(row.get("image_id"))
            existing_illust_ids.add(image_id)
            original_rel = str(row.get("file_path", "")).replace("\\", "/")
            original_path = image_root / original_rel
            if copy_images and original_path.exists():
                merged_rel, status = copy_existing_miku_image(original_path, row, output_dir, overwrite)
            else:
                merged_rel = str((Path("miku_dataset") / "images" / original_rel)).replace("\\", "/")
                status = "linked" if original_path.exists() else "missing"
            is_miku = bool_from_text(row.get("is_miku"))
            records.append(
                {
                    "source_dataset": "miku_dataset",
                    "source_kind": "existing_overlap",
                    "artist_id": artist_id,
                    "artist_name": row.get("artist_name", ""),
                    "illust_id": image_id,
                    "page_index": 0,
                    "rank_within_artist": "",
                    "title": row.get("title", ""),
                    "is_miku": is_miku,
                    "role": "miku" if is_miku else "other",
                    "bookmarks": safe_int(row.get("bookmarks")),
                    "total_view": "",
                    "type": "illust",
                    "x_restrict": "",
                    "illust_ai_type": "",
                    "width": safe_int(row.get("width")),
                    "height": safe_int(row.get("height")),
                    "page_count": 1,
                    "downloaded_pages": 1,
                    "create_date": "",
                    "tags": row.get("tags", ""),
                    "pixiv_url": f"https://www.pixiv.net/artworks/{image_id}",
                    "file_path": merged_rel,
                    "original_file_path": str(original_path),
                    "status": status,
                }
            )
    return records, existing_illust_ids


def pixiv_record(
    illust: Any,
    user_id: int,
    rank: int,
    page_idx: int,
    file_path: str,
    status: str,
) -> dict[str, Any]:
    user = getattr(illust, "user", None)
    tags = joined_tags(illust)
    title = title_of(illust)
    is_miku = infer_is_miku(title, tags)
    return {
        "source_dataset": "pixiv_recent",
        "source_kind": "recent_download",
        "artist_id": safe_int(getattr(user, "id", 0), user_id) or user_id,
        "artist_name": str(getattr(user, "name", "")),
        "illust_id": int(illust.id),
        "page_index": page_idx,
        "rank_within_artist": rank,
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
        "downloaded_pages": 1,
        "create_date": create_date_key(illust),
        "tags": tags,
        "pixiv_url": f"https://www.pixiv.net/artworks/{int(illust.id)}",
        "file_path": file_path,
        "original_file_path": "",
        "status": status,
    }


def download_pixiv_pages(
    api: Any,
    illust: Any,
    user_id: int,
    rank: int,
    output_dir: Path,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    urls = image_urls_for_work(illust, image_size=args.image_size, multi_page=args.multi_page)
    rows: list[dict[str, Any]] = []
    for page_idx, url in urls:
        ext = extension_from_url(url)
        rel = Path("images") / f"artist_{user_id}" / f"recent_rank_{rank:03d}_illust_{int(illust.id)}_p{page_idx}{ext}"
        dest = output_dir / rel
        status = "dry_run" if args.dry_run else "downloaded"
        if dest.exists() and not args.overwrite:
            status = "exists"
        elif not args.dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            api.download(url, path=str(dest.parent), fname=dest.name)
            time.sleep(args.download_sleep)
        rows.append(
            pixiv_record(
                illust,
                user_id=user_id,
                rank=rank,
                page_idx=page_idx,
                file_path=str(rel).replace("\\", "/"),
                status=status,
            )
        )
    return rows


def collect_pixiv_recent(
    api: Any,
    user_ids: list[int],
    existing_illust_ids: set[int],
    output_dir: Path,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    work_types = [item.strip() for item in args.types.split(",") if item.strip()]
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for user_id in user_ids:
        all_works: dict[int, Any] = {}
        filter_counts: Counter[str] = Counter()
        for work_type in work_types:
            for illust in fetch_user_illusts(api, user_id, work_type, args.max_pages, args.sleep):
                ok, reason = passes_filters(illust, args)
                filter_counts[reason] += 1
                if ok:
                    all_works[int(illust.id)] = illust

        ranked = [illust for illust in ranked_recent(list(all_works.values())) if int(illust.id) not in existing_illust_ids]
        ranked = ranked[: args.limit_per_user]
        print(
            f"User {user_id}: candidates={len(all_works)} selected={len(ranked)} "
            f"filtered={dict(filter_counts)}"
        )

        for rank, illust in enumerate(ranked, start=1):
            detailed = detail_illust(api, illust, args.sleep)
            ok, reason = passes_filters(detailed, args)
            if not ok:
                failures.append({"user_id": user_id, "illust_id": int(illust.id), "reason": reason})
                continue
            try:
                page_rows = download_pixiv_pages(api, detailed, user_id, rank, output_dir, args)
                records.extend(page_rows)
                print(
                    f"  [{rank:03d}/{len(ranked):03d}] illust={int(detailed.id)} "
                    f"date={create_date_key(detailed)} pages={len(page_rows)}"
                )
            except Exception as exc:
                failures.append({"user_id": user_id, "illust_id": int(illust.id), "reason": str(exc)})
                print(f"  [{rank:03d}/{len(ranked):03d}] failed illust={int(illust.id)}: {exc}")

        write_csv(output_dir / "recent_manifest.partial.csv", records)
        write_json(output_dir / "recent_manifest.partial.json", records)
        write_json(output_dir / "failures.partial.json", failures)
        print(f"  partial manifest saved after user {user_id}: {len(records)} recent rows")
    return records, failures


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


def artist_summary(rows: list[dict[str, Any]], requested_ids: list[int]) -> list[dict[str, Any]]:
    by_artist: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_artist[safe_int(row.get("artist_id"))].append(row)

    out: list[dict[str, Any]] = []
    for artist_id in requested_ids:
        artist_rows = by_artist.get(artist_id, [])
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


def audit_payload(
    rows: list[dict[str, Any]],
    recent_rows: list[dict[str, Any]],
    miku_rows: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    requested_ids: list[int],
    args: argparse.Namespace,
) -> dict[str, Any]:
    by_artist = artist_summary(rows, requested_ids)
    artists_with_recent = sum(1 for row in by_artist if row["pixiv_recent"] > 0)
    artists_with_miku_overlap = sum(1 for row in by_artist if row["miku_dataset"] > 0)
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "requested_user_count": len(requested_ids),
        "requested_user_ids": requested_ids,
        "total_records": len(rows),
        "recent_records": len(recent_rows),
        "miku_overlap_records": len(miku_rows),
        "artists_with_recent": artists_with_recent,
        "artists_with_miku_overlap": artists_with_miku_overlap,
        "failures": len(failures),
        "filters": {
            "include_r18": args.include_r18,
            "include_ai": args.include_ai,
            "min_width": args.min_width,
            "min_height": args.min_height,
            "limit_per_user": args.limit_per_user,
            "types": [item.strip() for item in args.types.split(",") if item.strip()],
            "multi_page": args.multi_page,
            "image_size": args.image_size,
        },
        "artist_summary": by_artist,
    }


def main() -> None:
    args = parse_args()
    user_ids = read_user_ids(args)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    miku_rows, existing_illust_ids = load_miku_overlap_records(
        args.miku_dataset_dir,
        set(user_ids),
        output_dir=output_dir,
        copy_images=args.copy_miku_overlap,
        overwrite=args.overwrite,
    )
    print(f"Requested users: {len(user_ids)}")
    print(f"Miku overlap records: {len(miku_rows)} from {len(set(r['artist_id'] for r in miku_rows))} artists")

    recent_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    if not args.skip_pixiv:
        token = read_token(args)
        if not token:
            raise RuntimeError(
                f"Missing Pixiv token. Set {args.token_env}, pass --token, "
                "pass --token-file, or use --skip-pixiv."
            )
        api = auth(token)
        recent_rows, failures = collect_pixiv_recent(api, user_ids, existing_illust_ids, output_dir, args)

    merged_rows = sorted(
        miku_rows + recent_rows,
        key=lambda row: (
            safe_int(row.get("artist_id")),
            str(row.get("source_dataset")),
            str(row.get("create_date")),
            safe_int(row.get("illust_id")),
            safe_int(row.get("page_index")),
        ),
    )

    summary_rows = artist_summary(merged_rows, user_ids)
    write_csv(output_dir / "miku_overlap_manifest.csv", miku_rows)
    write_csv(output_dir / "recent_manifest.csv", recent_rows)
    write_csv(output_dir / "metadata.csv", merged_rows)
    write_csv(output_dir / "artist_summary.csv", summary_rows)
    write_json(output_dir / "miku_overlap_manifest.json", miku_rows)
    write_json(output_dir / "recent_manifest.json", recent_rows)
    write_json(output_dir / "metadata.json", merged_rows)
    write_json(output_dir / "failures.json", failures)
    write_json(
        output_dir / "run_config.json",
        {
            "user_ids": user_ids,
            "output_dir": str(output_dir),
            "miku_dataset_dir": str(args.miku_dataset_dir),
            "skip_pixiv": args.skip_pixiv,
            "dry_run": args.dry_run,
            "copy_miku_overlap": args.copy_miku_overlap,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        },
    )
    write_json(output_dir / "audit.json", audit_payload(merged_rows, recent_rows, miku_rows, failures, user_ids, args))

    print(f"Saved merged metadata: {output_dir / 'metadata.csv'}")
    print(f"Saved artist summary: {output_dir / 'artist_summary.csv'}")
    if failures:
        print(f"Failures: {len(failures)} (see failures.json)")


if __name__ == "__main__":
    main()
