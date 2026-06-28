"""Prepare static assets for the Miku dataset retrieval frontend."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def image_key(relpath: str) -> str:
    return relpath.replace("\\", "/")


def safe_id(relpath: str) -> str:
    return image_key(relpath).replace("/", "__").rsplit(".", 1)[0]


def load_metadata(dataset_root: Path) -> list[dict]:
    rows = []
    with (dataset_root / "metadata.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            relpath = image_key(row["file_path"])
            path = dataset_root / "images" / relpath
            if not path.exists():
                continue
            rows.append(
                {
                    "id": safe_id(relpath),
                    "imageId": row["image_id"],
                    "artistId": f"artist_{row['artist_id']}",
                    "artistName": row["artist_name"],
                    "isMiku": row["is_miku"].strip().lower() == "true",
                    "bookmarks": int(row["bookmarks"] or 0),
                    "title": row["title"],
                    "tags": row["tags"].split("|") if row.get("tags") else [],
                    "relpath": relpath,
                    "width": int(row["width"] or 0),
                    "height": int(row["height"] or 0),
                    "thumb32": f"/thumbs/32/{safe_id(relpath)}.jpg",
                    "thumb96": f"/thumbs/96/{safe_id(relpath)}.jpg",
                    "thumb256": f"/thumbs/256/{safe_id(relpath)}.jpg",
                }
            )
    rows.sort(key=lambda r: (r["artistId"], not r["isMiku"], r["relpath"]))
    return rows


def attach_tsne(rows: list[dict], tsne_npz: Path) -> None:
    coords = np.load(tsne_npz)["coords"].astype(np.float32)
    if len(coords) != len(rows):
        raise ValueError(f"t-SNE rows mismatch: coords={len(coords)} metadata={len(rows)}")
    lo = np.percentile(coords, 0.5, axis=0)
    hi = np.percentile(coords, 99.5, axis=0)
    span = np.maximum(hi - lo, 1e-6)
    norm = np.clip((coords - lo) / span, 0.0, 1.0)
    for row, xy in zip(rows, norm):
        row["x"] = round(float(xy[0]), 6)
        row["y"] = round(float(1.0 - xy[1]), 6)


def current_result_label(ap: float, top1_hit: bool) -> str:
    if (not top1_hit) and ap < 0.12:
        return "low_ap_miss"
    return "correct_top1" if top1_hit else "wrong_top1"


def bits_to_int(bits: np.ndarray) -> int:
    flat = bits.astype(np.uint8).reshape(-1)
    value = 0
    for bit in flat:
        value = (value << 1) | int(bit)
    return value


def perceptual_content_hash(path: Path) -> tuple[int, int]:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("L")
        average = np.asarray(img.resize((16, 16), Image.Resampling.LANCZOS), dtype=np.float32)
        difference = np.asarray(img.resize((17, 16), Image.Resampling.LANCZOS), dtype=np.float32)
    average_hash = bits_to_int(average >= average.mean())
    difference_hash = bits_to_int(difference[:, :-1] > difference[:, 1:])
    return average_hash, difference_hash


def is_visual_duplicate(left: tuple[int, int], right: tuple[int, int]) -> bool:
    average_distance = (left[0] ^ right[0]).bit_count()
    difference_distance = (left[1] ^ right[1]).bit_count()
    return average_distance <= 4 and difference_distance <= 4


def compute_visual_hashes(dataset_root: Path, rows: list[dict]) -> list[tuple[int, int]]:
    hashes = []
    for i, row in enumerate(rows, start=1):
        hashes.append(perceptual_content_hash(dataset_root / "images" / row["relpath"]))
        if i % 500 == 0 or i == len(rows):
            print(f"  visual hashes {i}/{len(rows)}")
    return hashes


def load_query_seeds(jsonl_path: Path, by_relpath: dict[str, dict]) -> list[dict]:
    queries = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            q_rel = image_key(raw["query_relpath"])
            q_img = by_relpath.get(q_rel)
            if q_img is None:
                continue
            queries.append(
                {
                    "queryIndex": int(raw["query_index"]),
                    "imageId": q_img["id"],
                    "artistId": q_img["artistId"],
                    "artistName": q_img["artistName"],
                    "isMiku": q_img["isMiku"],
                    "ap": 0.0,
                    "top1Hit": False,
                    "firstHitRank": None,
                    "currentResult": "wrong_top1",
                    "matches": [],
                    "correctMatches": [],
                }
            )
    queries.sort(key=lambda q: q["queryIndex"])
    return queries


def relpath_from_cache_path(path_value: str) -> str:
    value = image_key(path_value)
    marker = "/images/"
    if marker in value:
        return value.split(marker, 1)[1]
    return value


def average_precision_from_hits(hits: list[bool]) -> float:
    if not hits:
        return 0.0
    hit_arr = np.asarray(hits, dtype=bool)
    if not hit_arr.any():
        return 0.0
    ranks = np.arange(1, len(hit_arr) + 1)
    precision = np.cumsum(hit_arr)[hit_arr] / ranks[hit_arr]
    return float(precision.mean())


def attach_retrieval_ranks(
    queries: list[dict],
    rows: list[dict],
    embeddings_npz: Path,
    top_k: int,
    visual_hashes: list[str],
) -> None:
    if not embeddings_npz.exists():
        print(f"Embedding cache not found, skip retrieval rank attachment: {embeddings_npz}")
        return
    cached = np.load(embeddings_npz, allow_pickle=True)
    embeddings = cached["embeddings"].astype(np.float32)
    cached_relpaths = [relpath_from_cache_path(str(p)) for p in cached["paths"]]
    row_relpaths = [row["relpath"] for row in rows]
    if cached_relpaths != row_relpaths:
        raise ValueError("Embedding cache order does not match frontend metadata order.")
    if len(visual_hashes) != len(rows):
        raise ValueError("Visual hash count does not match frontend metadata order.")

    row_by_id = {row["id"]: row for row in rows}
    row_index = {row["relpath"]: i for i, row in enumerate(rows)}
    query_ids = {q["imageId"] for q in queries}
    test_artists = {q["artistId"] for q in queries}
    base_gallery_indices = [
        i for i, row in enumerate(rows)
        if row["artistId"] in test_artists and row["id"] not in query_ids
    ]

    for q in queries:
        q_row = row_by_id[q["imageId"]]
        q_idx = row_index[q_row["relpath"]]
        gallery_indices = [
            i for i in base_gallery_indices
            if not is_visual_duplicate(visual_hashes[i], visual_hashes[q_idx])
        ]
        gallery_emb = embeddings[gallery_indices]
        scores = gallery_emb @ embeddings[q_idx]
        order = np.argsort(-scores)
        matches = []
        correct = []
        hits = []
        for rank_pos, ordered_idx in enumerate(order, start=1):
            row = rows[gallery_indices[int(ordered_idx)]]
            hit = row["artistId"] == q["artistId"]
            hits.append(hit)
            item = {
                "rank": rank_pos,
                "imageId": row["id"],
                "artistId": row["artistId"],
                "artistName": row["artistName"],
                "isMiku": row["isMiku"],
                "hit": hit,
                "score": round(float(scores[int(ordered_idx)]), 6),
            }
            if rank_pos <= top_k:
                matches.append(item)
            if hit:
                correct.append(item)
        ap = average_precision_from_hits(hits)
        top1_hit = bool(matches and matches[0]["hit"])
        q["matches"] = matches
        q["correctMatches"] = correct
        q["ap"] = round(ap, 6)
        q["top1Hit"] = top1_hit
        q["firstHitRank"] = correct[0]["rank"] if correct else None
        q["currentResult"] = current_result_label(ap, top1_hit)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def make_thumb(src: Path, dst: Path, size: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    with Image.open(src) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        width, height = img.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        img = img.crop((left, top, left + side, top + side))
        img = img.resize((size, size), Image.Resampling.LANCZOS)
        img.save(dst, quality=88, optimize=True)


def build_thumbnails(dataset_root: Path, rows: list[dict], public_root: Path) -> None:
    for i, row in enumerate(rows, start=1):
        src = dataset_root / "images" / row["relpath"]
        for size in (32, 96, 256):
            dst = public_root / "thumbs" / str(size) / f"{row['id']}.jpg"
            make_thumb(src, dst, size)
        if i % 500 == 0 or i == len(rows):
            print(f"  thumbnails {i}/{len(rows)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("data/miku_dataset"))
    parser.add_argument("--tsne-npz", type=Path, default=Path("outputs/miku_tsne_mosaic/miku_asrse_m3_tsne_2858.npz"))
    parser.add_argument("--embeddings-npz", type=Path, default=Path("outputs/miku_tsne_mosaic/miku_asrse_m3_embeddings_2858.npz"))
    parser.add_argument(
        "--query-jsonl",
        type=Path,
        default=Path(
            "kaggle results/benchmark/I_m3_failure/"
            "I_m3_failure_analysis_hybrid_singlequery_top1_multiscale_per_query.jsonl"
        ),
        help="JSONL used only to recover the query split; retrieval ranks are recomputed from embeddings.",
    )
    parser.add_argument("--app-root", type=Path, default=Path("web_demo/miku_retrieval_app"))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--clean-thumbs", action="store_true")
    args = parser.parse_args()

    public_root = args.app_root / "public"
    data_root = public_root / "data"
    if args.clean_thumbs and (public_root / "thumbs").exists():
        shutil.rmtree(public_root / "thumbs")

    print("Loading metadata")
    rows = load_metadata(args.dataset_root)
    attach_tsne(rows, args.tsne_npz)
    print("Computing visual duplicate hashes")
    visual_hashes = compute_visual_hashes(args.dataset_root, rows)
    by_relpath = {row["relpath"]: row for row in rows}

    print("Loading query seeds")
    queries = load_query_seeds(args.query_jsonl, by_relpath)
    attach_retrieval_ranks(queries, rows, args.embeddings_npz, args.top_k, visual_hashes)
    query_by_image = {q["imageId"]: q for q in queries}
    for row in rows:
        q = query_by_image.get(row["id"])
        row["isQuery"] = q is not None
        row["currentResult"] = q["currentResult"] if q else None

    stats = {
        "images": len(rows),
        "artists": len({r["artistId"] for r in rows}),
        "mikuImages": sum(1 for r in rows if r["isMiku"]),
        "otherImages": sum(1 for r in rows if not r["isMiku"]),
        "queries": len(queries),
        "top1Hits": sum(1 for q in queries if q["top1Hit"]),
        "meanAP": round(float(np.mean([q["ap"] for q in queries])), 6) if queries else 0.0,
    }

    print("Writing JSON assets")
    write_json(data_root / "images.json", rows)
    write_json(data_root / "queries.json", queries)
    write_json(data_root / "stats.json", stats)

    print("Building thumbnails")
    build_thumbnails(args.dataset_root, rows, public_root)
    print(f"Done: {args.app_root}")


if __name__ == "__main__":
    main()
