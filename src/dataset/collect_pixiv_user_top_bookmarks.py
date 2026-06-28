"""Collect a Pixiv user's most-bookmarked or most-recent illustrations.

Default target:
    https://www.pixiv.net/users/61513

The refresh token is read from --token or PIXIV_REFRESH_TOKEN and is never
written to output metadata.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

try:
    from pixivpy3 import AppPixivAPI
except Exception:
    AppPixivAPI = None  # type: ignore[assignment]


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_USER_ID = 61513
DEFAULT_OUTPUT_DIR = ROOT / "data" / "pixiv_user_61513_top_bookmarks"
SORT_CHOICES = ("bookmarks", "recent")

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", type=int, default=DEFAULT_USER_ID)
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--sort-by",
        choices=SORT_CHOICES,
        default="bookmarks",
        help="Select works by bookmark count or by newest create_date.",
    )
    parser.add_argument("--token", default=None, help="Pixiv refresh token. Prefer environment variables.")
    parser.add_argument("--token-env", default="PIXIV_REFRESH_TOKEN")
    parser.add_argument("--types", default="illust", help="Comma-separated Pixiv work types: illust,manga.")
    parser.add_argument("--max-pages", type=int, default=200, help="Maximum API pages per type.")
    parser.add_argument("--sleep", type=float, default=0.6)
    parser.add_argument("--download-sleep", type=float, default=0.4)
    parser.add_argument("--multi-page", choices=["first", "all"], default="first")
    parser.add_argument("--image-size", choices=["original", "large", "medium"], default="original")
    parser.add_argument("--include-r18", action="store_true", help="Include x_restrict != 0 works.")
    parser.add_argument("--include-ai", action="store_true", help="Include works flagged/tagged as AI-generated.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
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


def tags_of(illust: Any) -> list[str]:
    return [str(tag.name) for tag in getattr(illust, "tags", [])]


def is_ai_work(illust: Any) -> bool:
    if safe_int(getattr(illust, "illust_ai_type", 0)) == 2:
        return True
    text = " ".join(tags_of(illust)).lower()
    return any(fragment.lower() in text for fragment in AI_TAG_FRAGMENTS)


def passes_filters(illust: Any, include_r18: bool, include_ai: bool) -> bool:
    if not include_r18 and safe_int(getattr(illust, "x_restrict", 0)) != 0:
        return False
    if not include_ai and is_ai_work(illust):
        return False
    return True


def create_date_key(illust: Any) -> str:
    return str(getattr(illust, "create_date", "") or "")


def ranked_works(works: list[Any], sort_by: str) -> list[Any]:
    if sort_by == "recent":
        return sorted(
            works,
            key=lambda illust: (
                create_date_key(illust),
                int(illust.id),
            ),
            reverse=True,
        )
    return sorted(
        works,
        key=lambda illust: (
            safe_int(getattr(illust, "total_bookmarks", 0)),
            safe_int(getattr(illust, "total_view", 0)),
            int(illust.id),
        ),
        reverse=True,
    )


def detail_illust(api: Any, illust: Any, sleep_s: float) -> Any:
    try:
        result = api.illust_detail(int(illust.id))
        detailed = getattr(result, "illust", None)
        if detailed is not None:
            time.sleep(sleep_s)
            return detailed
    except Exception as exc:
        print(f"  warning: illust_detail failed for {illust.id}: {exc}")
    return illust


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


def illust_record(illust: Any, rank: int, page_count_downloaded: int) -> dict[str, Any]:
    user = getattr(illust, "user", None)
    return {
        "rank": rank,
        "illust_id": int(illust.id),
        "title": str(getattr(illust, "title", "")),
        "user_id": int(getattr(user, "id", 0) or 0),
        "user_name": str(getattr(user, "name", "")),
        "bookmarks": safe_int(getattr(illust, "total_bookmarks", 0)),
        "total_view": safe_int(getattr(illust, "total_view", 0)),
        "type": str(getattr(illust, "type", "")),
        "x_restrict": safe_int(getattr(illust, "x_restrict", 0)),
        "illust_ai_type": safe_int(getattr(illust, "illust_ai_type", 0)),
        "width": safe_int(getattr(illust, "width", 0)),
        "height": safe_int(getattr(illust, "height", 0)),
        "page_count": safe_int(getattr(illust, "page_count", 1), 1),
        "downloaded_pages": page_count_downloaded,
        "create_date": str(getattr(illust, "create_date", "")),
        "tags": "|".join(tags_of(illust)),
        "pixiv_url": f"https://www.pixiv.net/artworks/{int(illust.id)}",
    }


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


def download_pages(
    api: Any,
    illust: Any,
    rank: int,
    output_dir: Path,
    image_size: str,
    multi_page: str,
    overwrite: bool,
    dry_run: bool,
    sleep_s: float,
) -> list[dict[str, Any]]:
    urls = image_urls_for_work(illust, image_size=image_size, multi_page=multi_page)
    page_rows: list[dict[str, Any]] = []
    image_dir = output_dir / "images"
    for page_idx, url in urls:
        ext = extension_from_url(url)
        fname = f"rank_{rank:03d}_illust_{int(illust.id)}_p{page_idx}{ext}"
        dest = image_dir / fname
        status = "dry_run" if dry_run else "downloaded"
        if dest.exists() and not overwrite:
            status = "exists"
        elif not dry_run:
            image_dir.mkdir(parents=True, exist_ok=True)
            api.download(url, path=str(image_dir), fname=fname)
            time.sleep(sleep_s)
        page_rows.append(
            {
                "rank": rank,
                "illust_id": int(illust.id),
                "page_index": page_idx,
                "file_path": str(dest.relative_to(output_dir)).replace("\\", "/"),
                "source_url": url,
                "status": status,
            }
        )
    return page_rows


def main() -> None:
    args = parse_args()
    token = args.token or os.environ.get(args.token_env)
    if not token:
        raise RuntimeError(f"Missing Pixiv token. Set {args.token_env} or pass --token.")

    work_types = [item.strip() for item in args.types.split(",") if item.strip()]
    if not work_types:
        raise RuntimeError("--types must include at least one work type.")

    api = auth(token)
    all_works: dict[int, Any] = {}
    for work_type in work_types:
        for illust in fetch_user_illusts(api, args.user_id, work_type, args.max_pages, args.sleep):
            if passes_filters(illust, include_r18=args.include_r18, include_ai=args.include_ai):
                all_works[int(illust.id)] = illust

    ranked = ranked_works(list(all_works.values()), sort_by=args.sort_by)[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Collected candidates: {len(all_works)}")
    print(f"Sort mode: {args.sort_by}")
    print(f"Selected works: {len(ranked)}")
    print(f"Output: {args.output_dir}")

    manifest_rows: list[dict[str, Any]] = []
    page_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for rank, illust in enumerate(ranked, start=1):
        detailed = detail_illust(api, illust, args.sleep)
        try:
            pages = download_pages(
                api,
                detailed,
                rank=rank,
                output_dir=args.output_dir,
                image_size=args.image_size,
                multi_page=args.multi_page,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
                sleep_s=args.download_sleep,
            )
            page_rows.extend(pages)
            manifest_rows.append(illust_record(detailed, rank, page_count_downloaded=len(pages)))
            print(
                f"[{rank:02d}/{len(ranked):02d}] illust={int(detailed.id)} "
                f"date={create_date_key(detailed)} "
                f"bookmarks={safe_int(getattr(detailed, 'total_bookmarks', 0))} pages={len(pages)}"
            )
        except Exception as exc:
            failures.append({"rank": rank, "illust_id": int(illust.id), "reason": str(exc)})
            print(f"[{rank:02d}/{len(ranked):02d}] failed illust={int(illust.id)}: {exc}")

    write_csv(args.output_dir / "manifest.csv", manifest_rows)
    write_csv(args.output_dir / "pages.csv", page_rows)
    write_json(args.output_dir / "manifest.json", manifest_rows)
    write_json(args.output_dir / "pages.json", page_rows)
    write_json(args.output_dir / "failures.json", failures)
    write_json(
        args.output_dir / "run_config.json",
        {
            "user_id": args.user_id,
            "limit": args.limit,
            "sort_by": args.sort_by,
            "types": work_types,
            "max_pages": args.max_pages,
            "multi_page": args.multi_page,
            "image_size": args.image_size,
            "include_r18": args.include_r18,
            "include_ai": args.include_ai,
            "dry_run": args.dry_run,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        },
    )
    print(f"Saved manifest: {args.output_dir / 'manifest.csv'}")
    print(f"Saved pages: {args.output_dir / 'pages.csv'}")
    if failures:
        print(f"Failures: {len(failures)} (see failures.json)")


if __name__ == "__main__":
    main()
