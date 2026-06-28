"""Build an ASRD cross-role protocol manifest.

The preferred protocol is the author-confirmed split:

* Set random.seed(2021).
* Shuffle the work list read from work.txt.
* Use the first 60 percent of works as train and the remaining 40 percent as
  test.
* For each test work, read its characters from character.txt, shuffle with the
  same RNG stream, use the first 60 percent as gallery roles and the remaining
  roles as query roles, while keeping both sets non-empty.

The legacy balanced_lpt method is retained only for reproducing earlier local
fallback experiments.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = ROOT / "ASRD"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "asrd_author2021_protocol"
N_FOLDS = 5
WORKS_PER_FOLD = 38
AUTHOR_SEED = 2021
AUTHOR_TRAIN_RATIO = 0.6
AUTHOR_GALLERY_RATIO = 0.6
LEGACY_QUERY_ROLE_RATIO = 0.4


REGION_CODE = {
    "US": "840",
    "GB": "826",
    "FR": "250",
    "KR": "410",
    "CA": "124",
    "FI": "246",
    "DE": "276",
    "CS": "203",
    "JP": "392",
    "CN": "156",
    "TW": "158",
    "HK": "344",
    "PL": "616",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--method",
        choices=["author_random_2021", "balanced_lpt"],
        default="author_random_2021",
        help="Fold construction method for the plain ASRD release.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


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
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def work_pid(work_id: str) -> int:
    region = work_id[:2]
    serial = work_id[2:]
    if region not in REGION_CODE:
        raise ValueError(f"Unknown ASRD work region code in {work_id!r}")
    return int(REGION_CODE[region] + serial)


def load_asrd(
    dataset_root: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], dict[str, dict[str, str]]]:
    image_txt = dataset_root / "image.txt"
    work_txt = dataset_root / "work.txt"
    character_txt = dataset_root / "character.txt"
    image_dir = dataset_root / "imgs"
    if not image_txt.exists():
        raise FileNotFoundError(f"Missing ASRD image.txt: {image_txt}")
    if not work_txt.exists():
        raise FileNotFoundError(f"Missing ASRD work.txt: {work_txt}")
    if not character_txt.exists():
        raise FileNotFoundError(f"Missing ASRD character.txt: {character_txt}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing ASRD imgs directory: {image_dir}")
    rows = read_csv(image_txt)
    work_rows = read_csv(work_txt)
    character_rows = read_csv(character_txt)
    work_meta = {row["work_id"]: row for row in work_rows}
    return rows, work_rows, character_rows, work_meta


def build_balanced_folds(rows: list[dict[str, str]]) -> list[list[str]]:
    by_work: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_work[row["wid"]].append(row)
    work_ids = sorted(by_work, key=lambda wid: (-len(by_work[wid]), wid))
    folds: list[list[str]] = [[] for _ in range(N_FOLDS)]
    fold_image_counts = [0 for _ in range(N_FOLDS)]
    for wid in work_ids:
        candidates = [idx for idx, fold in enumerate(folds) if len(fold) < WORKS_PER_FOLD]
        if not candidates:
            raise RuntimeError("No fold has capacity left while assigning works.")
        fold_idx = min(candidates, key=lambda idx: (fold_image_counts[idx], len(folds[idx]), idx))
        folds[fold_idx].append(wid)
        fold_image_counts[fold_idx] += len(by_work[wid])
    for fold in folds:
        fold.sort()
    return folds


def build_author_split(
    work_rows: list[dict[str, str]], character_rows: list[dict[str, str]], image_work_ids: set[str]
) -> tuple[list[list[str]], dict[str, tuple[set[str], set[str]]], dict[str, Any]]:
    rng = random.Random(AUTHOR_SEED)
    work_txt_ids = [row["work_id"] for row in work_rows]
    work_ids = list(dict.fromkeys(wid for wid in work_txt_ids if wid in image_work_ids))
    missing_from_work_txt = sorted(image_work_ids - set(work_txt_ids))
    zero_image_work_txt = [wid for wid in work_txt_ids if wid not in image_work_ids]
    work_ids.extend(missing_from_work_txt)
    rng.shuffle(work_ids)
    train_count = len(work_ids) * 60 // 100
    test_works = work_ids[train_count:]

    chars_by_work: dict[str, list[str]] = defaultdict(list)
    for row in character_rows:
        chars_by_work[row["work_id"]].append(f"{int(row['character_id']):04d}")

    role_split_by_work: dict[str, tuple[set[str], set[str]]] = {}
    for wid in test_works:
        cids = list(dict.fromkeys(chars_by_work.get(wid, [])))
        if len(cids) < 2:
            raise ValueError(f"Author protocol requires both gallery and query roles; {wid} has {len(cids)}.")
        rng.shuffle(cids)
        gallery_count = len(cids) * 60 // 100
        gallery_count = min(max(gallery_count, 1), len(cids) - 1)
        gallery_roles = set(cids[:gallery_count])
        query_roles = set(cids[gallery_count:])
        role_split_by_work[wid] = (query_roles, gallery_roles)
    audit = {
        "work_txt_rows": len(work_txt_ids),
        "image_work_ids": len(image_work_ids),
        "work_ids_used_for_shuffle": len(work_ids),
        "missing_image_works_from_work_txt": missing_from_work_txt,
        "zero_image_work_txt_rows": zero_image_work_txt,
        "work_list_reconstruction": (
            "work.txt order filtered to image.txt work IDs, then image.txt-only work IDs appended in sorted order "
            "before applying random.seed(2021) shuffle."
        ),
    }
    return [test_works], role_split_by_work, audit


def split_roles_for_legacy_eval(work_rows: list[dict[str, str]]) -> tuple[set[str], set[str]]:
    role_ids = sorted({int(row["cid"]) for row in work_rows})
    if not role_ids:
        return set(), set()
    split = max(int(len(role_ids) * LEGACY_QUERY_ROLE_RATIO), 1)
    query_roles = {f"{cid:04d}" for cid in role_ids[:split]}
    gallery_roles = {f"{cid:04d}" for cid in role_ids[split:]}
    if not gallery_roles and len(query_roles) > 1:
        moved = max(query_roles)
        query_roles.remove(moved)
        gallery_roles.add(moved)
    return query_roles, gallery_roles


def build_manifest(
    dataset_root: Path,
    rows: list[dict[str, str]],
    work_meta: dict[str, dict[str, str]],
    folds: list[list[str]],
    method: str,
    role_split_by_work: dict[str, tuple[set[str], set[str]]] | None = None,
    protocol_audit: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    by_work: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_work[row["wid"]].append(row)

    all_works = sorted(by_work)
    split_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    manifest_folds: list[dict[str, Any]] = []

    for fold_idx, test_works in enumerate(folds):
        test_set = set(test_works)
        train_set = set(all_works) - test_set
        fold_query_roles = 0
        fold_gallery_roles = 0
        fold_query_images = 0
        fold_gallery_images = 0

        fold_role_split = {}
        for wid in test_works:
            if role_split_by_work and wid in role_split_by_work:
                query_roles, gallery_roles = role_split_by_work[wid]
            else:
                query_roles, gallery_roles = split_roles_for_legacy_eval(by_work[wid])
            fold_role_split[wid] = (query_roles, gallery_roles)
            fold_query_roles += len(query_roles)
            fold_gallery_roles += len(gallery_roles)

        for row in rows:
            wid = row["wid"]
            pid = work_pid(wid)
            common = {
                "fold": fold_idx,
                "path": row["path"],
                "wid": wid,
                "pid": pid,
                "cid": f"{int(row['cid']):04d}",
                "picture_id": f"{int(row['pid']):04d}",
            }
            if wid in train_set:
                split_rows.append({**common, "split": "train", "camid": 0})
            else:
                query_roles, gallery_roles = fold_role_split[wid]
                cid = common["cid"]
                if cid in query_roles:
                    split_rows.append({**common, "split": "query", "camid": 1})
                    fold_query_images += 1
                elif cid in gallery_roles:
                    split_rows.append({**common, "split": "gallery", "camid": 0})
                    fold_gallery_images += 1
                else:
                    raise RuntimeError(f"Character {cid} of {wid} was in neither query nor gallery.")

        for wid in test_works:
            meta = work_meta.get(wid, {})
            query_roles, gallery_roles = fold_role_split[wid]
            fold_rows.append(
                {
                    "fold": fold_idx,
                    "work_id": wid,
                    "pid": work_pid(wid),
                    "region": meta.get("region", wid[:2]),
                    "years": meta.get("years", ""),
                    "test_images": len(by_work[wid]),
                    "test_roles": len({row["cid"] for row in by_work[wid]}),
                    "query_roles": "|".join(sorted(query_roles)),
                    "gallery_roles": "|".join(sorted(gallery_roles)),
                }
            )

        train_image_count = sum(len(by_work[wid]) for wid in train_set)
        test_image_count = sum(len(by_work[wid]) for wid in test_set)
        manifest_folds.append(
            {
                "fold": fold_idx,
                "train_works": len(train_set),
                "test_works": len(test_set),
                "train_images": train_image_count,
                "test_images": test_image_count,
                "query_images": fold_query_images,
                "gallery_images": fold_gallery_images,
                "query_roles": fold_query_roles,
                "gallery_roles": fold_gallery_roles,
                "test_work_ids": test_works,
            }
        )

    manifest = {
        "protocol_name": "asrd_cross_role_5fold_plain_manifest",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_root": str(dataset_root),
        "dataset_release": "ASRD Plain Ver.",
        "fold_source": method,
        "fold_source_note": protocol_note(method),
        "rules": {
            "num_folds": len(folds),
            "works_per_fold": [len(fold) for fold in folds],
            "class_label": "work_id",
            "train_test_overlap": "none by work_id",
            "query_gallery_split": query_gallery_rule(method),
            "query_camid": 1,
            "gallery_camid": 0,
            "metric": "mINP, mAP, CMC Rank-1/5/10",
            "seed": AUTHOR_SEED if method == "author_random_2021" else None,
        },
        "paper_reference": {
            "dataset_images": 20937,
            "dataset_works": 190,
            "table3_fold_works": [38, 38, 38, 38, 38],
            "table3_fold_images": [4187, 4185, 4188, 4189, 4188],
        },
        "dataset_counts": {
            "images": len(rows),
            "works": len(all_works),
            "image_roles": len({(row["wid"], row["cid"]) for row in rows}),
        },
        "protocol_audit": protocol_audit or {},
        "folds": manifest_folds,
    }
    return manifest, fold_rows, split_rows


def protocol_note(method: str) -> str:
    if method == "author_random_2021":
        return (
            "Author-confirmed protocol: random.seed(2021), shuffled work.txt list, "
            "first 60 percent train works and remaining 40 percent test works; "
            "for each test work, shuffled character.txt roles with first 60 percent "
            "gallery and remaining roles query, keeping both non-empty."
        )
    return (
        "Legacy local fallback retained for reproducing earlier experiments: "
        "deterministic balanced 5-fold assignment from plain metadata."
    )


def query_gallery_rule(method: str) -> str:
    if method == "author_random_2021":
        return "shuffle character IDs per test work, first 60 percent gallery, remaining 40 percent query"
    return "sorted character_id, first 40 percent query, remaining gallery"


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()

    rows, work_rows, character_rows, work_meta = load_asrd(dataset_root)
    if args.method == "author_random_2021":
        image_work_ids = {row["wid"] for row in rows}
        folds, role_split_by_work, protocol_audit = build_author_split(work_rows, character_rows, image_work_ids)
    else:
        folds = build_balanced_folds(rows)
        role_split_by_work = None
        protocol_audit = None
    manifest, fold_rows, split_rows = build_manifest(
        dataset_root, rows, work_meta, folds, args.method, role_split_by_work, protocol_audit
    )

    write_json(output_dir / "manifest.json", manifest)
    write_csv(output_dir / "folds.csv", fold_rows)
    write_csv(output_dir / "splits.csv", split_rows)

    print(f"Wrote manifest: {output_dir / 'manifest.json'}")
    print(f"Wrote folds:    {output_dir / 'folds.csv'}")
    print(f"Wrote splits:   {output_dir / 'splits.csv'}")
    print("Fold summary:")
    for fold in manifest["folds"]:
        print(
            f"  fold {fold['fold']}: "
            f"train={fold['train_works']} works/{fold['train_images']} imgs, "
            f"test={fold['test_works']} works/{fold['test_images']} imgs, "
            f"query={fold['query_images']} gallery={fold['gallery_images']}"
        )


if __name__ == "__main__":
    main()
