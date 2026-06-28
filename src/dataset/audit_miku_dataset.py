"""Audit the Pixiv Miku-centered artist style dataset.

The audit is based on the dataset design constraints:

1. At least half of the images are Miku images.
2. No single artist contributes more than 5% of the dataset.
3. Final size is around 3000 images.
4. Each selected artist should have both Miku and non-Miku works, without an
   extreme imbalance.
5. R-18, R-18G, and AI-generated works must be excluded.
6. The dataset should prefer popular artists where metadata allows checking.

This script intentionally separates hard checks from metadata-availability
checks. Current local metadata may not contain enough Pixiv fields to verify
adult/AI tags or popularity robustly.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any


try:
    from PIL import Image
except Exception:  # pragma: no cover - optional dependency
    Image = None  # type: ignore[assignment]


DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[1] / "data" / "miku_dataset"
DEFAULT_REPORT = Path(__file__).resolve().parents[1] / "docs" / "miku_dataset_audit_2026_06_15.md"

TARGET_TOTAL = 3000
TARGET_TOTAL_TOLERANCE = 0.10
MIN_MIKU_SHARE = 0.50
MAX_ARTIST_SHARE = 0.05
MIN_ARTIST_MINOR_SHARE = 0.20

BLOCKED_TAG_KEYWORDS = {
    "r-18",
    "r18",
    "r_18",
    "r-18g",
    "r18g",
    "r_18g",
    "ai-generated",
    "ai generated",
    "ai-generated work",
    "ai生成",
    "aiイラスト",
    "aiart",
    "novelai",
    "stable diffusion",
    "midjourney",
}


@dataclass
class AuditPaths:
    dataset_dir: Path
    metadata_csv: Path
    artists_json: Path
    image_txt: Path
    images_dir: Path
    audit_dir: Path
    report_md: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit the Miku Pixiv dataset.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--minor-share-threshold", type=float, default=MIN_ARTIST_MINOR_SHARE)
    parser.add_argument("--hash-images", action="store_true", help="Compute SHA1 exact duplicate groups.")
    return parser.parse_args()


def build_paths(dataset_dir: Path, report: Path) -> AuditPaths:
    return AuditPaths(
        dataset_dir=dataset_dir,
        metadata_csv=dataset_dir / "metadata.csv",
        artists_json=dataset_dir / "artists.json",
        image_txt=dataset_dir / "image.txt",
        images_dir=dataset_dir / "images",
        audit_dir=dataset_dir / "audit",
        report_md=report,
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_optional_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    return read_csv(path)


def as_bool(value: str) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def rel_posix(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


def safe_int(value: Any) -> int | None:
    try:
        text = str(value).strip()
        if not text:
            return None
        return int(float(text))
    except Exception:
        return None


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def field_completeness(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    fields = list(rows[0].keys()) if rows else []
    out = []
    for field in fields:
        non_empty = sum(1 for row in rows if str(row.get(field, "")).strip())
        out.append(
            {
                "field": field,
                "non_empty": non_empty,
                "empty": len(rows) - non_empty,
                "coverage": non_empty / len(rows) if rows else 0.0,
            }
        )
    return out


def get_image_info(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "readable_image": False,
        "width": None,
        "height": None,
        "mode": "",
        "format": "",
        "file_size": path.stat().st_size if path.exists() else None,
        "error": "",
    }
    if not path.exists():
        info["error"] = "missing"
        return info
    if Image is None:
        info["error"] = "Pillow unavailable"
        return info
    try:
        with Image.open(path) as im:
            info["readable_image"] = True
            info["width"], info["height"] = im.size
            info["mode"] = im.mode
            info["format"] = im.format or ""
    except Exception as exc:
        info["error"] = str(exc)
    return info


def detect_blocked_metadata(row: dict[str, str]) -> list[str]:
    text = " ".join(
        [
            str(row.get("title", "")),
            str(row.get("tags", "")),
        ]
    ).lower()
    hits = sorted(keyword for keyword in BLOCKED_TAG_KEYWORDS if keyword.lower() in text)
    return hits


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def make_markdown_report(audit: dict[str, Any]) -> str:
    checks = audit["checks"]
    overview = audit["overview"]
    meta = audit["metadata_completeness_summary"]
    artist = audit["artist_distribution"]
    quality = audit["image_quality"]
    split = audit["split_recommendation"]
    manifest = audit["training_manifest"]

    def status_line(name: str) -> str:
        row = checks[name]
        return f"| {row['status']} | {row['criterion']} | {row['value']} | {row['note']} |"

    worst_balance = artist["worst_balance_artists"][:10]
    top_artists = artist["top_artists"][:10]
    missing_meta = meta["low_coverage_fields"]

    lines = [
        "# Miku-Centered Pixiv Dataset Audit",
        "",
        f"**Date**: {audit['date']}",
        f"**Dataset**: `{audit['dataset_dir']}`",
        "",
        "## 1. Verdict",
        "",
        audit["verdict"],
        "",
        "## 2. Design Constraint Check",
        "",
        "| Status | Criterion | Value | Note |",
        "|--------|-----------|-------|------|",
        status_line("miku_share"),
        status_line("artist_cap"),
        status_line("total_size"),
        status_line("artist_has_both"),
        status_line("artist_balance"),
        status_line("blocked_content"),
        status_line("popular_artist"),
        "",
        "## 3. Dataset Overview",
        "",
        f"- Images in metadata: {overview['metadata_rows']}",
        f"- Image files on disk: {overview['image_files']}",
        f"- Artists: {overview['artist_count']}",
        f"- Miku images: {overview['miku_count']} ({overview['miku_share']})",
        f"- Other images: {overview['other_count']} ({overview['other_share']})",
        f"- Max artist contribution: {overview['max_artist_count']} images ({overview['max_artist_share']})",
        f"- Median images per artist: {overview['median_images_per_artist']}",
        "",
        "## 4. Artist Distribution",
        "",
        "Top contributors:",
        "",
        "| Artist ID | Artist name | Total | Miku | Other | Share | Minor share |",
        "|-----------|-------------|------:|-----:|------:|------:|------------:|",
    ]
    for row in top_artists:
        lines.append(
            "| {artist_id} | {artist_name} | {total} | {miku_count} | {other_count} | {share} | {minor_share} |".format(
                **row
            )
        )

    lines.extend(
        [
            "",
            "Most imbalanced selected artists:",
            "",
            "| Artist ID | Artist name | Total | Miku | Other | Miku share | Minor share | Flag |",
            "|-----------|-------------|------:|-----:|------:|-----------:|------------:|------|",
        ]
    )
    for row in worst_balance:
        lines.append(
            "| {artist_id} | {artist_name} | {total} | {miku_count} | {other_count} | {miku_share} | {minor_share} | {balance_flag} |".format(
                **row
            )
        )

    lines.extend(
        [
            "",
            "## 5. Metadata Completeness",
            "",
            "Low-coverage fields:",
            "",
            "| Field | Coverage | Non-empty | Empty | Impact |",
            "|-------|---------:|----------:|------:|--------|",
        ]
    )
    for row in missing_meta:
        lines.append(
            f"| {row['field']} | {pct(row['coverage'])} | {row['non_empty']} | {row['empty']} | {row['impact']} |"
        )

    lines.extend(
        [
            "",
            "## 6. Content Safety and Popularity",
            "",
            audit["content_safety_note"],
            "",
            audit["popularity_note"],
            "",
            "## 7. Image File Quality",
            "",
            f"- Missing files from metadata: {quality['missing_files']}",
            f"- Extra image files not in metadata: {quality['extra_files']}",
            f"- Unreadable/corrupt images: {quality['unreadable_images']}",
            f"- Exact duplicate groups: {quality['duplicate_hash_groups']}",
            f"- Smallest image area: {quality['min_area']}",
            f"- Median image area: {quality['median_area']}",
            f"- Largest image area: {quality['max_area']}",
            "",
            "## 8. Training Manifest Check",
            "",
            f"- `image.txt` rows: {manifest['row_count']}",
            f"- Paths missing from metadata: {manifest['paths_missing_from_metadata']}",
            f"- Metadata paths missing from `image.txt`: {manifest['metadata_paths_missing_from_manifest']}",
            f"- `cid` distribution: {manifest['cid_distribution']}",
            f"- Filename prefix / `cid` mismatches: {manifest['prefix_cid_mismatch_count']}",
            "",
            manifest["note"],
            "",
            "## 9. Split Recommendation",
            "",
            split["summary"],
            "",
            "Recommended evaluation split:",
            "",
            "```text",
            split["protocol"],
            "```",
            "",
            "## 10. Action Plan",
            "",
        ]
    )
    for item in audit["action_plan"]:
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## 11. Generated Audit Files",
            "",
        ]
    )
    for item in audit["output_files"]:
        lines.append(f"- `{item}`")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    paths = build_paths(args.dataset_dir.resolve(), args.report.resolve())
    paths.audit_dir.mkdir(parents=True, exist_ok=True)
    paths.report_md.parent.mkdir(parents=True, exist_ok=True)

    rows = read_csv(paths.metadata_csv)
    artists_json = read_json(paths.artists_json) if paths.artists_json.exists() else []
    manifest_rows = read_optional_csv(paths.image_txt)

    metadata_paths = [row["file_path"].replace("\\", "/") for row in rows]
    metadata_path_set = set(metadata_paths)
    manifest_paths = [row.get("path", "").replace("\\", "/") for row in manifest_rows]
    manifest_path_set = set(path for path in manifest_paths if path)
    image_files = sorted(
        p for p in paths.images_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    image_path_set = {rel_posix(p, paths.images_dir) for p in image_files}

    missing_paths = sorted(metadata_path_set - image_path_set)
    extra_paths = sorted(image_path_set - metadata_path_set)
    duplicate_metadata_paths = sorted(path for path, count in Counter(metadata_paths).items() if count > 1)
    duplicate_manifest_paths = sorted(path for path, count in Counter(manifest_paths).items() if path and count > 1)

    artist_counts: dict[str, Counter[str]] = defaultdict(Counter)
    artist_names: dict[str, str] = {}
    metadata_issues = []
    blocked_hits = []

    for row in rows:
        artist_id = str(row.get("artist_id", "")).strip()
        is_miku = as_bool(row.get("is_miku", ""))
        category = "miku" if is_miku else "other"
        artist_counts[artist_id][category] += 1
        if row.get("artist_name", "").strip():
            artist_names[artist_id] = row["artist_name"].strip()
        hits = detect_blocked_metadata(row)
        if hits:
            blocked_hits.append(
                {
                    "file_path": row.get("file_path", ""),
                    "artist_id": artist_id,
                    "hits": ";".join(hits),
                    "title": row.get("title", ""),
                    "tags": row.get("tags", ""),
                }
            )
        file_path = row.get("file_path", "")
        prefix = Path(file_path).name.split("_", 1)[0].lower()
        if prefix in {"miku", "other"} and prefix != category:
            metadata_issues.append(
                {
                    "file_path": file_path,
                    "artist_id": artist_id,
                    "issue": f"filename_prefix_{prefix}_mismatch_is_miku_{category}",
                }
            )
        folder = Path(file_path).parts[0] if file_path else ""
        expected_folder = f"artist_{artist_id}"
        if folder and artist_id and folder != expected_folder:
            metadata_issues.append(
                {
                    "file_path": file_path,
                    "artist_id": artist_id,
                    "issue": f"folder_{folder}_mismatch_{expected_folder}",
                }
            )

    for item in artists_json:
        artist_id = str(item.get("artist_id", "")).strip()
        if item.get("artist_name"):
            artist_names.setdefault(artist_id, str(item.get("artist_name", "")).strip())

    total = len(rows)
    miku_count = sum(1 for row in rows if as_bool(row.get("is_miku", "")))
    other_count = total - miku_count
    artist_count = len(artist_counts)
    artist_distribution = []
    for artist_id, counter in artist_counts.items():
        miku = counter["miku"]
        other = counter["other"]
        count = miku + other
        minor = min(miku, other)
        major = max(miku, other)
        minor_share = minor / count if count else 0.0
        ratio = major / minor if minor else math.inf
        balance_flag = "ok" if minor_share >= args.minor_share_threshold else "imbalanced"
        artist_distribution.append(
            {
                "artist_id": artist_id,
                "artist_name": artist_names.get(artist_id, ""),
                "total": count,
                "miku_count": miku,
                "other_count": other,
                "share_float": count / total if total else 0.0,
                "share": pct(count / total) if total else "0.00%",
                "miku_share_float": miku / count if count else 0.0,
                "miku_share": pct(miku / count) if count else "0.00%",
                "minor_share_float": minor_share,
                "minor_share": pct(minor_share),
                "major_minor_ratio": "inf" if ratio == math.inf else f"{ratio:.2f}",
                "balance_flag": balance_flag,
            }
        )

    artist_distribution_sorted = sorted(
        artist_distribution,
        key=lambda row: (-row["total"], row["artist_id"]),
    )
    worst_balance = sorted(
        artist_distribution,
        key=lambda row: (row["minor_share_float"], -row["total"], row["artist_id"]),
    )

    completeness = field_completeness(rows)
    completeness_by_field = {row["field"]: row for row in completeness}
    low_coverage_fields = []
    impact_by_field = {
        "image_id": "Cannot trace Pixiv work IDs or detect cross-dataset duplicates robustly.",
        "artist_name": "Artist names are mostly unavailable in metadata.csv; artists.json partly compensates.",
        "bookmarks": "Cannot verify popular-artist / popular-work preference.",
        "title": "Cannot verify blocked content from title text.",
        "tags": "Cannot verify R-18/R-18G/AI exclusion from tags.",
        "width": "CSV dimensions missing; image files are opened directly instead.",
        "height": "CSV dimensions missing; image files are opened directly instead.",
    }
    for field in ["image_id", "artist_name", "bookmarks", "title", "tags", "width", "height"]:
        row = completeness_by_field.get(field)
        if row and row["coverage"] < 0.95:
            out = dict(row)
            out["impact"] = impact_by_field.get(field, "")
            low_coverage_fields.append(out)

    image_infos = [get_image_info(paths.images_dir / rel_path) for rel_path in sorted(metadata_path_set)]
    readable_infos = [info for info in image_infos if info["readable_image"]]
    unreadable = [info for info in image_infos if not info["readable_image"]]
    areas = [
        int(info["width"]) * int(info["height"])
        for info in readable_infos
        if info.get("width") and info.get("height")
    ]

    duplicate_hash_groups = []
    if args.hash_images:
        by_hash: dict[str, list[str]] = defaultdict(list)
        for rel_path in sorted(metadata_path_set & image_path_set):
            path = paths.images_dir / rel_path
            by_hash[sha1_file(path)].append(rel_path)
        duplicate_hash_groups = [
            {"sha1": digest, "count": len(paths_), "paths": paths_}
            for digest, paths_ in by_hash.items()
            if len(paths_) > 1
        ]

    artist_has_both_fail = [row for row in artist_distribution if row["miku_count"] == 0 or row["other_count"] == 0]
    artist_balance_fail = [
        row for row in artist_distribution if row["minor_share_float"] < args.minor_share_threshold
    ]
    artist_cap_fail = [row for row in artist_distribution if row["share_float"] > MAX_ARTIST_SHARE]

    cid_distribution = Counter(row.get("cid", "") for row in manifest_rows)
    prefix_cid_mismatches = []
    for row in manifest_rows:
        rel_path = row.get("path", "").replace("\\", "/")
        cid = row.get("cid", "")
        prefix = Path(rel_path).name.split("_", 1)[0].lower()
        if prefix in {"miku", "other"} and cid and cid != prefix:
            prefix_cid_mismatches.append(
                {
                    "path": rel_path,
                    "wid": row.get("wid", ""),
                    "cid": cid,
                    "filename_prefix": prefix,
                }
            )
    if not manifest_rows:
        manifest_note = "`image.txt` is missing or empty."
    elif len(cid_distribution) == 1 and "miku" in cid_distribution and prefix_cid_mismatches:
        manifest_note = (
            "`image.txt` sets `cid=miku` for all rows, including `other_*.jpg`. Treat `cid` as a corpus/domain "
            "placeholder unless the downstream loader explicitly expects Miku-vs-other labels."
        )
    elif prefix_cid_mismatches:
        manifest_note = "`image.txt` has filename prefix / cid mismatches; verify downstream label semantics."
    else:
        manifest_note = "`image.txt` path coverage and cid prefixes are consistent."

    total_min = TARGET_TOTAL * (1.0 - TARGET_TOTAL_TOLERANCE)
    total_max = TARGET_TOTAL * (1.0 + TARGET_TOTAL_TOLERANCE)

    can_verify_blocked = completeness_by_field.get("tags", {}).get("coverage", 0.0) > 0.95
    can_verify_popularity = completeness_by_field.get("bookmarks", {}).get("coverage", 0.0) > 0.95

    checks = {
        "miku_share": {
            "status": "PASS" if (miku_count / total if total else 0.0) >= MIN_MIKU_SHARE else "FAIL",
            "criterion": "At least half of images are Miku.",
            "value": f"{miku_count}/{total} ({pct(miku_count / total if total else 0.0)})",
            "note": "Meets the Miku-centered but not Miku-only design.",
        },
        "artist_cap": {
            "status": "PASS" if not artist_cap_fail else "FAIL",
            "criterion": "No artist exceeds 5% of all images.",
            "value": f"{len(artist_cap_fail)} artists above cap",
            "note": f"Max share is {artist_distribution_sorted[0]['share']} from artist {artist_distribution_sorted[0]['artist_id']}.",
        },
        "total_size": {
            "status": "PASS" if total_min <= total <= total_max else "WARN",
            "criterion": "Final size around 3000 images.",
            "value": f"{total} images",
            "note": f"Within +/-{int(TARGET_TOTAL_TOLERANCE * 100)}% target range [{int(total_min)}, {int(total_max)}].",
        },
        "artist_has_both": {
            "status": "PASS" if not artist_has_both_fail else "FAIL",
            "criterion": "Every selected artist has Miku and non-Miku works.",
            "value": f"{len(artist_has_both_fail)} artists missing one side",
            "note": "Required for artist-style learning rather than character-only learning.",
        },
        "artist_balance": {
            "status": "PASS" if not artist_balance_fail else "WARN",
            "criterion": f"Per-artist minority side share >= {pct(args.minor_share_threshold)}.",
            "value": f"{len(artist_balance_fail)}/{artist_count} artists below threshold",
            "note": "Threshold is configurable; below-threshold artists may over-correlate artist with Miku/non-Miku content.",
        },
        "blocked_content": {
            "status": "PASS" if can_verify_blocked and not blocked_hits else ("FAIL" if blocked_hits else "UNKNOWN"),
            "criterion": "No R-18, R-18G, or AI-generated works.",
            "value": f"{len(blocked_hits)} keyword hits in available title/tags",
            "note": "Current tags/title coverage is insufficient for a strong check." if not can_verify_blocked else "Verified from available tags/title.",
        },
        "popular_artist": {
            "status": "PASS" if can_verify_popularity else "UNKNOWN",
            "criterion": "Prefer popular artists / works.",
            "value": f"bookmarks coverage {pct(completeness_by_field.get('bookmarks', {'coverage': 0.0})['coverage'])}",
            "note": "Bookmarks are needed to verify this quantitatively.",
        },
    }

    verdict_bits = []
    hard_fail = [name for name, row in checks.items() if row["status"] == "FAIL"]
    warn = [name for name, row in checks.items() if row["status"] == "WARN"]
    unknown = [name for name, row in checks.items() if row["status"] == "UNKNOWN"]
    if not hard_fail:
        verdict_bits.append("The current dataset passes the hard distribution checks that can be verified locally.")
    else:
        verdict_bits.append(f"The current dataset has hard failures: {', '.join(hard_fail)}.")
    if warn:
        verdict_bits.append(f"It has curation warnings: {', '.join(warn)}.")
    if unknown:
        verdict_bits.append(f"Some design constraints remain unverifiable from current metadata: {', '.join(unknown)}.")
    verdict = " ".join(verdict_bits)

    action_plan = [
        "Keep this dataset as a Miku-centered Pixiv style benchmark, not a pure Miku dataset.",
    ]
    if blocked_hits:
        action_plan.append(
            "Remove the blocked-content hit(s) listed in `blocked_content_hits.csv` before the next training run."
        )
    else:
        action_plan.append("Keep R-18/R-18G/AI exclusion checks in the regular metadata audit.")
    if duplicate_hash_groups:
        action_plan.append(
            "Remove exact duplicates listed in `duplicate_hash_groups.csv`, keeping one image per hash group."
        )
    else:
        action_plan.append("No exact duplicates were found in the current hash audit.")
    if artist_has_both_fail:
        action_plan.append(
            "Fix artists missing one side by collecting the missing Miku/other images or removing the artist."
        )
    if not can_verify_popularity or not can_verify_blocked:
        action_plan.append(
            "Refresh metadata with Pixiv image_id, title, tags, bookmarks, sanity level, AI flag, and dimensions."
        )
    if artist_balance_fail:
        action_plan.append(
            f"Review artists whose minority-side share is below {pct(args.minor_share_threshold)}; either collect the missing side or mark them as imbalanced."
        )
    action_plan.extend(
        [
            "Keep exact duplicate hashing in regular audits with `--hash-images`; add perceptual duplicate detection if many near-duplicates are suspected.",
            "For training, report both all-data results and a strict balanced subset result to separate dataset scale from balance quality.",
            "For AIGC reference selection, prefer artists/images that pass the balanced subset and have verified non-R18/non-AI metadata.",
        ]
    )

    image_quality_rows = []
    for info in image_infos:
        image_quality_rows.append(
            {
                "path": info["path"],
                "exists": info["exists"],
                "readable_image": info["readable_image"],
                "width": info["width"],
                "height": info["height"],
                "format": info["format"],
                "mode": info["mode"],
                "file_size": info["file_size"],
                "error": info["error"],
            }
        )

    audit = {
        "date": "2026-06-15",
        "dataset_dir": str(paths.dataset_dir),
        "thresholds": {
            "target_total": TARGET_TOTAL,
            "target_total_tolerance": TARGET_TOTAL_TOLERANCE,
            "min_miku_share": MIN_MIKU_SHARE,
            "max_artist_share": MAX_ARTIST_SHARE,
            "min_artist_minor_share": args.minor_share_threshold,
        },
        "verdict": verdict,
        "checks": checks,
        "overview": {
            "metadata_rows": total,
            "image_files": len(image_files),
            "artist_count": artist_count,
            "miku_count": miku_count,
            "other_count": other_count,
            "miku_share": pct(miku_count / total if total else 0.0),
            "other_share": pct(other_count / total if total else 0.0),
            "max_artist_count": artist_distribution_sorted[0]["total"] if artist_distribution_sorted else 0,
            "max_artist_share": artist_distribution_sorted[0]["share"] if artist_distribution_sorted else "0.00%",
            "median_images_per_artist": median([row["total"] for row in artist_distribution]) if artist_distribution else 0,
            "duplicate_metadata_paths": len(duplicate_metadata_paths),
        },
        "training_manifest": {
            "row_count": len(manifest_rows),
            "paths_missing_from_metadata": len(manifest_path_set - metadata_path_set),
            "metadata_paths_missing_from_manifest": len(metadata_path_set - manifest_path_set),
            "duplicate_manifest_paths": len(duplicate_manifest_paths),
            "cid_distribution": dict(cid_distribution),
            "prefix_cid_mismatch_count": len(prefix_cid_mismatches),
            "prefix_cid_mismatch_samples": prefix_cid_mismatches[:50],
            "note": manifest_note,
        },
        "artist_distribution": {
            "top_artists": artist_distribution_sorted[:25],
            "worst_balance_artists": worst_balance[:25],
            "artist_cap_fail": artist_cap_fail,
            "artist_has_both_fail": artist_has_both_fail,
            "artist_balance_fail": artist_balance_fail,
        },
        "metadata_completeness": completeness,
        "metadata_completeness_summary": {
            "low_coverage_fields": low_coverage_fields,
        },
        "content_safety": {
            "can_verify_from_tags": can_verify_blocked,
            "blocked_hits": blocked_hits[:100],
            "blocked_hit_count": len(blocked_hits),
        },
        "content_safety_note": (
            "Partial metadata already contains blocked-content keyword hits. Because title/tags coverage is low, "
            "this proves at least one violation but does not prove the rest of the dataset is clean."
            if not can_verify_blocked and blocked_hits
            else (
                "No blocked-content keywords were found, but this is not a strong exclusion proof because "
                "title/tags are empty in the current metadata."
                if not can_verify_blocked
                else "Blocked-content keywords are verifiable from available tags/title."
            )
        ),
        "popularity": {
            "can_verify_from_bookmarks": can_verify_popularity,
            "bookmark_coverage": completeness_by_field.get("bookmarks", {"coverage": 0.0})["coverage"],
        },
        "popularity_note": (
            "Popularity cannot be audited quantitatively because `bookmarks` is empty in metadata.csv. "
            "Store per-work bookmarks and optionally artist follower counts in the next metadata refresh."
            if not can_verify_popularity
            else "Popularity can be audited from bookmark counts."
        ),
        "metadata_issues": metadata_issues[:100],
        "image_quality": {
            "missing_files": len(missing_paths),
            "missing_paths": missing_paths[:100],
            "extra_files": len(extra_paths),
            "extra_paths": extra_paths[:100],
            "unreadable_images": len(unreadable),
            "unreadable_samples": unreadable[:25],
            "duplicate_hash_groups": len(duplicate_hash_groups),
            "duplicate_hash_samples": duplicate_hash_groups[:25],
            "min_area": min(areas) if areas else None,
            "median_area": median(areas) if areas else None,
            "max_area": max(areas) if areas else None,
        },
        "split_recommendation": {
            "summary": (
                "Use artist-holdout for generalization across artists, and add an in-artist Miku/other-balanced "
                "diagnostic split when measuring style consistency within known artists."
            ),
            "protocol": (
                "Primary: artist-holdout 60/40 with Miku/other balance checked per split.\n"
                "Diagnostic: per-artist stratified split with both Miku and other images in train/test for artists "
                "with enough samples.\n"
                "Do not split near-duplicate works across train/test once image_id or hashes are available."
            ),
        },
        "action_plan": action_plan,
        "output_files": [],
    }

    outputs = {
        "audit_json": paths.audit_dir / "miku_dataset_audit.json",
        "artist_distribution_csv": paths.audit_dir / "artist_distribution.csv",
        "field_completeness_csv": paths.audit_dir / "field_completeness.csv",
        "image_quality_csv": paths.audit_dir / "image_quality.csv",
        "duplicate_hash_groups_csv": paths.audit_dir / "duplicate_hash_groups.csv",
        "blocked_content_hits_csv": paths.audit_dir / "blocked_content_hits.csv",
        "metadata_issues_csv": paths.audit_dir / "metadata_issues.csv",
        "manifest_prefix_cid_mismatches_csv": paths.audit_dir / "manifest_prefix_cid_mismatches.csv",
        "report_md": paths.report_md,
    }
    audit["output_files"] = [str(path) for path in outputs.values()]

    write_json(outputs["audit_json"], audit)
    write_csv(outputs["artist_distribution_csv"], artist_distribution_sorted)
    write_csv(outputs["field_completeness_csv"], completeness)
    write_csv(outputs["image_quality_csv"], image_quality_rows)
    write_csv(
        outputs["duplicate_hash_groups_csv"],
        [
            {
                "sha1": group["sha1"],
                "count": group["count"],
                "paths": "|".join(group["paths"]),
            }
            for group in duplicate_hash_groups
        ],
    )
    write_csv(outputs["blocked_content_hits_csv"], blocked_hits)
    write_csv(outputs["metadata_issues_csv"], metadata_issues)
    write_csv(outputs["manifest_prefix_cid_mismatches_csv"], prefix_cid_mismatches)
    outputs["report_md"].write_text(make_markdown_report(audit), encoding="utf-8")

    print(f"Audit report written: {outputs['report_md']}")
    print(f"Audit JSON written: {outputs['audit_json']}")
    print(verdict)


if __name__ == "__main__":
    main()
