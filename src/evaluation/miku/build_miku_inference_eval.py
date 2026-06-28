# -*- coding: utf-8 -*-
"""Generate inference-only evaluation notebook for the Miku ASRSE checkpoint."""
import json
import os
import re
from pathlib import Path
from pprint import pformat

ROOT = Path(__file__).resolve().parents[1]


def env_bool(name, default):
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    return value.strip().lower() in ("1", "true", "yes", "y", "on")


def parse_rerank_grid(value):
    rows = []
    for raw in re.split(r"[;|]", value or ""):
        raw = raw.strip()
        if not raw:
            continue
        parts = [p.strip() for p in raw.split(":")]
        if len(parts) != 4:
            raise ValueError(
                "MIKU_RERANK_GRID entries must be base:k1:k2:lambda, "
                f"got {raw!r}"
            )
        base, k1, k2, lambda_value = parts
        rows.append(
            {
                "base": base,
                "k1": int(k1),
                "k2": int(k2),
                "lambda_value": float(lambda_value),
            }
        )
    return rows


RUN_ID = os.environ.get("MIKU_INFER_RUN_ID", "I_m3_inference_eval").strip() or "I_m3_inference_eval"
DEFAULT_RERANK_GRID = (
    "multiscale:10:3:0.3;"
    "multiscale:10:3:0.5;"
    "multiscale:20:6:0.5;"
    "multiscale:30:6:0.5;"
    "multiscale:50:6:0.5"
)
RUN_CFG = {
    "run_id": RUN_ID,
    "dataset_root": os.environ.get("MIKU_DATASET_ROOT", "miku_dataset"),
    "checkpoint_hint": os.environ.get("MIKU_EVAL_CKPT_HINT", "M3_epochs60_asrse_best.pt"),
    "checkpoint_path": os.environ.get("MIKU_EVAL_CKPT", "").strip(),
    "split_seed": int(os.environ.get("MIKU_SPLIT_SEED", "2021")),
    "modes": [
        x.strip()
        for x in os.environ.get("MIKU_INFER_MODES", "baseline,flip_tta,multiscale,rerank").split(",")
        if x.strip()
    ],
    "rerank": {
        "k1": int(os.environ.get("MIKU_RERANK_K1", "20")),
        "k2": int(os.environ.get("MIKU_RERANK_K2", "6")),
        "lambda_value": float(os.environ.get("MIKU_RERANK_LAMBDA", "0.3")),
    },
    "rerank_grid": parse_rerank_grid(os.environ.get("MIKU_RERANK_GRID", DEFAULT_RERANK_GRID)),
    "failure_topn": int(os.environ.get("MIKU_FAILURE_TOPN", "40")),
    "update_canonical": env_bool("MIKU_UPDATE_CANONICAL", RUN_ID == "baseline"),
}
SAFE_RUN_ID = re.sub(r"[^A-Za-z0-9_.-]+", "_", RUN_ID).strip("._") or "inference_eval"
RUN_CFG_LITERAL = pformat(RUN_CFG, width=100, sort_dicts=False)

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": [s]})


def co(s):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [s]})


md(f"""# Miku ASRSE Inference-Only Evaluation

Evaluate trained ASRSE checkpoint variants without changing the encoder.

Run ID: `{RUN_ID}`
""")

co("""import os, sys, subprocess, warnings, csv, random, json, math
from pathlib import Path
from collections import defaultdict
warnings.filterwarnings('ignore')
IS_KAGGLE = os.path.exists('/kaggle')

try:
    r = subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
    gpu_name = r.stdout.strip()
except Exception:
    gpu_name = 'unknown'
if any(o in gpu_name for o in ('P100','K80','M60')):
    subprocess.check_call([sys.executable,'-m','pip','install','-q','torch==2.5.1+cu118','torchvision==0.20.1+cu118','--index-url','https://download.pytorch.org/whl/cu118'])

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms, models

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
if device.type == 'cuda':
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} | Memory: {p.total_memory/1e9:.1f} GB')""")

co(f"""RUN_CFG = {RUN_CFG_LITERAL}
print('Run config:')
print(json.dumps(RUN_CFG, indent=2))""")

md("## 1. Dataset Split")

co("""DD = Path(RUN_CFG.get('dataset_root') or 'miku_dataset')
if not (DD / 'image.txt').exists() and IS_KAGGLE:
    for p in Path('/kaggle/input').rglob('image.txt'):
        with open(p, encoding='utf-8') as f:
            reader = csv.DictReader(f)
            first = next(reader)
            if 'artist_' in first.get('path', ''):
                DD = p.parent
                break
if not (DD / 'image.txt').exists():
    raise FileNotFoundError(f'Miku dataset image.txt not found under {DD}')
print(f'Dataset root: {DD}')

all_rows = list(csv.DictReader(open(DD/'image.txt', encoding='utf-8')))
all_artists = sorted({r['wid'] for r in all_rows})
SEED = int(RUN_CFG.get('split_seed', 2021))
random.seed(SEED)
random.shuffle(all_artists)
split = int(len(all_artists) * 0.6)
train_artists = set(all_artists[:split])
test_artists = set(all_artists[split:])
train_rows = [r for r in all_rows if r['wid'] in train_artists]
test_rows = [r for r in all_rows if r['wid'] in test_artists]

random.seed(SEED)
test_by_artist = defaultdict(list)
for r in test_rows:
    test_by_artist[r['wid']].append(r)

q_imgs, g_imgs = [], []
for wid in sorted(test_artists):
    imgs = sorted(test_by_artist.get(wid, []), key=lambda r: r.get('path', ''))
    if len(imgs) < 2:
        for r in imgs:
            g_imgs.append((DD/'images'/r['path'], wid))
        continue
    random.shuffle(imgs)
    sp = max(1, int(len(imgs) * 0.6))
    g_set, q_set = imgs[:sp], imgs[sp:]
    if not q_set and len(g_set) >= 2:
        q_set = [g_set.pop()]
    if not g_set and len(q_set) >= 2:
        g_set = [q_set.pop()]
    for r in g_set:
        g_imgs.append((DD/'images'/r['path'], wid))
    for r in q_set:
        q_imgs.append((DD/'images'/r['path'], wid))

print(f'Dataset: {len(all_rows)} images, {len(all_artists)} artists')
print(f'Train: {len(train_artists)} artists, {len(train_rows)} images')
print(f'Test: {len(test_artists)} artists, Gallery={len(g_imgs)} Query={len(q_imgs)}')

row_by_relpath = {r['path'].replace('\\\\', '/'): r for r in all_rows}
artist_dataset_stats = defaultdict(lambda: {'total': 0, 'miku': 0, 'other': 0})
for r in all_rows:
    wid = r['wid']
    artist_dataset_stats[wid]['total'] += 1
    if r.get('cid') == 'miku':
        artist_dataset_stats[wid]['miku'] += 1
    else:
        artist_dataset_stats[wid]['other'] += 1

artist_names = {}
artists_json = DD / 'artists.json'
if artists_json.exists():
    try:
        with open(artists_json, encoding='utf-8') as f:
            for row in json.load(f):
                wid = f"artist_{row.get('artist_id')}"
                artist_names[wid] = str(row.get('artist_name') or '')
    except Exception as e:
        print(f'Warning: failed to read artists.json: {e}')

def rel_image_path(path):
    p = Path(path)
    try:
        return p.relative_to(DD / 'images').as_posix()
    except Exception:
        s = p.as_posix()
        marker = '/images/'
        return s.split(marker, 1)[1] if marker in s else s

def image_row(path):
    return row_by_relpath.get(rel_image_path(path), {})

def image_cid(path):
    return image_row(path).get('cid', '')

def artist_info(wid):
    stats = artist_dataset_stats.get(wid, {})
    return {
        'artist': wid,
        'artist_name': artist_names.get(wid, ''),
        'dataset_total': int(stats.get('total', 0)),
        'dataset_miku': int(stats.get('miku', 0)),
        'dataset_other': int(stats.get('other', 0)),
    }""")

md("## 2. Model and Checkpoint")

co("""class GeMPool(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps
    def forward(self, x):
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), x.size()[2:]).pow(1.0 / self.p)

class ASRSEModel(nn.Module):
    def __init__(self, nclass):
        super().__init__()
        rn = models.resnet50(weights=None)
        self.backbone = nn.Sequential(*list(rn.children())[:-2])
        self.gem = GeMPool(p=3.0)
        self.bn_neck = nn.BatchNorm1d(2048)
        self.bn_neck.bias.requires_grad_(False)
        self.cls = nn.Linear(2048, nclass, bias=False)
    def forward(self, x):
        f = self.backbone(x)
        f = self.gem(f).flatten(1)
        emb = self.bn_neck(f)
        return {'embedding': F.normalize(emb, dim=1), 'logits': self.cls(emb)}

def find_checkpoint():
    explicit = str(RUN_CFG.get('checkpoint_path') or '').strip()
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(f'Explicit checkpoint not found: {p}')

    roots = []
    if IS_KAGGLE:
        roots.extend([Path('/kaggle/working'), Path('/kaggle/input')])
    roots.append(Path('.'))
    hint = str(RUN_CFG.get('checkpoint_hint') or '').strip()
    patterns = []
    if hint:
        patterns.extend([hint, f'*{hint}*'])
    patterns.extend(['*M3*asrse_best*.pt', '*asrse_best*.pt', 'asrse_best.pt'])
    seen = set()
    for root in roots:
        if not root.exists():
            continue
        for pattern in patterns:
            for p in root.rglob(pattern):
                key = str(p.resolve()) if p.exists() else str(p)
                if key in seen:
                    continue
                seen.add(key)
                return p
    raise FileNotFoundError('No ASRSE checkpoint found. Set MIKU_EVAL_CKPT or add the checkpoint as a Kaggle Dataset.')

CKPT = find_checkpoint()
print(f'Checkpoint: {CKPT}')
state = torch.load(CKPT, map_location=device)
nclass = state['cls.weight'].shape[0]
model = ASRSEModel(nclass=nclass).to(device)
model.load_state_dict(state)
model.eval()
print(f'Loaded ASRSE checkpoint with classifier classes: {nclass}')""")

md("## 3. Embedding Extraction and Metrics")

co("""NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)

def make_tfm(resize_size=256, crop_size=224, flip=False):
    ops = [transforms.Resize(resize_size), transforms.CenterCrop(crop_size)]
    if flip:
        ops.append(transforms.RandomHorizontalFlip(p=1.0))
    ops.extend([transforms.ToTensor(), transforms.Normalize(NORM_MEAN, NORM_STD)])
    return transforms.Compose(ops)

TFMS = {
    'baseline': [make_tfm(256, 224, False)],
    'flip_tta': [make_tfm(256, 224, False), make_tfm(256, 224, True)],
    'multiscale': [make_tfm(256, 224, False), make_tfm(360, 320, False)],
    'multiscale_flip': [
        make_tfm(256, 224, False), make_tfm(256, 224, True),
        make_tfm(360, 320, False), make_tfm(360, 320, True),
    ],
}

class ImgDS(Dataset):
    def __init__(self, items, tfm):
        self.items = items
        self.tfm = tfm
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        p, w = self.items[i]
        return self.tfm(Image.open(p).convert('RGB')), w

@torch.no_grad()
def extract_embeddings(model, items, tfms, batch_size=64):
    all_variant_embs = []
    labels = None
    for tfm in tfms:
        loader = DataLoader(ImgDS(items, tfm), batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
        embs, wids = [], []
        for x, wid in loader:
            out = model(x.to(device, non_blocking=True))
            embs.append(out['embedding'].cpu())
            wids.extend(wid)
        embs = F.normalize(torch.cat(embs), dim=1)
        all_variant_embs.append(embs)
        if labels is None:
            labels = wids
        elif labels != wids:
            raise RuntimeError('Label order changed between TTA variants.')
    merged = F.normalize(torch.stack(all_variant_embs, dim=0).mean(dim=0), dim=1)
    return merged, labels

def summarize_order(order_rows, q_items, g_items, q_labels, g_labels):
    qn = len(q_labels)
    per_query = []
    artist_bucket = defaultdict(list)
    rk_counts = {1: 0, 5: 0, 10: 0}

    for i, order in enumerate(order_rows):
        hits = [g_labels[j] == q_labels[i] for j in order]
        tp = sum(hits)
        c = 0
        precision = []
        first_hit_rank = None
        for rank, hit in enumerate(hits, 1):
            if hit:
                c += 1
                if first_hit_rank is None:
                    first_hit_rank = rank
                precision.append(c / rank)
        ap = sum(precision) / len(precision) if tp else 0.0
        for k in rk_counts:
            if any(hits[:k]):
                rk_counts[k] += 1

        top1_idx = order[0]
        top5 = []
        for rank, gi in enumerate(order[:5], 1):
            top5.append({
                'rank': rank,
                'artist': g_labels[gi],
                'artist_name': artist_names.get(g_labels[gi], ''),
                'path': str(g_items[gi][0]),
                'relpath': rel_image_path(g_items[gi][0]),
                'cid': image_cid(g_items[gi][0]),
                'hit': bool(g_labels[gi] == q_labels[i]),
            })
        row = {
            'query_index': i,
            'query_artist': q_labels[i],
            'query_artist_name': artist_names.get(q_labels[i], ''),
            'query_path': str(q_items[i][0]),
            'query_relpath': rel_image_path(q_items[i][0]),
            'query_cid': image_cid(q_items[i][0]),
            'ap': float(ap),
            'top1_hit': bool(hits[0]),
            'first_hit_rank': int(first_hit_rank) if first_hit_rank is not None else None,
            'top1_artist': g_labels[top1_idx],
            'top1_artist_name': artist_names.get(g_labels[top1_idx], ''),
            'top1_path': str(g_items[top1_idx][0]),
            'top1_relpath': rel_image_path(g_items[top1_idx][0]),
            'top1_cid': image_cid(g_items[top1_idx][0]),
            'top5': top5,
        }
        per_query.append(row)
        artist_bucket[q_labels[i]].append(row)

    per_artist = {}
    for wid, rows in sorted(artist_bucket.items()):
        first_hit = [r['first_hit_rank'] for r in rows if r['first_hit_rank'] is not None]
        info = artist_info(wid)
        per_artist[wid] = {
            **info,
            'queries': len(rows),
            'AP': float(np.mean([r['ap'] for r in rows])),
            'R@1': float(np.mean([1.0 if r['top1_hit'] else 0.0 for r in rows])),
            'median_first_hit_rank': float(np.median(first_hit)) if first_hit else None,
            'miss_top1': int(sum(1 for r in rows if not r['top1_hit'])),
            'query_miku': int(sum(1 for r in rows if r.get('query_cid') == 'miku')),
            'query_other': int(sum(1 for r in rows if r.get('query_cid') != 'miku')),
        }

    summary = {
        'mAP': float(np.mean([r['ap'] for r in per_query])),
        'R@1': rk_counts[1] / qn,
        'R@5': rk_counts[5] / qn,
        'R@10': rk_counts[10] / qn,
        'per_artist': per_artist,
        'per_query': per_query,
    }
    return summary

def similarity_order(qe, ge):
    sim = qe @ ge.T
    return [sim[i].argsort(descending=True).tolist() for i in range(sim.shape[0])]

def compute_metrics(qe, ge, q_labels, g_labels):
    order_rows = similarity_order(qe, ge)
    return summarize_order(order_rows, q_imgs, g_imgs, q_labels, g_labels)

def re_ranking(probFea, galFea, k1=20, k2=6, lambda_value=0.3):
    query_num = probFea.size(0)
    all_num = query_num + galFea.size(0)
    feat = torch.cat([probFea, galFea]).to(device)
    distmat = torch.pow(feat, 2).sum(dim=1, keepdim=True).expand(all_num, all_num) + \
              torch.pow(feat, 2).sum(dim=1, keepdim=True).expand(all_num, all_num).t()
    distmat.addmm_(feat, feat.t(), beta=1, alpha=-2)
    original_dist = distmat.cpu().numpy()
    del feat, distmat
    original_dist = np.transpose(original_dist / np.max(original_dist, axis=0))
    V = np.zeros_like(original_dist).astype(np.float16)
    initial_rank = np.argsort(original_dist).astype(np.int32)
    for i in range(all_num):
        forward_k = initial_rank[i, :k1 + 1]
        backward_k = initial_rank[forward_k, :k1 + 1]
        fi = np.where(backward_k == i)[0]
        reciprocal = forward_k[fi]
        expansion = reciprocal
        for candidate in reciprocal:
            candidate_forward = initial_rank[candidate, :int(np.around(k1 / 2)) + 1]
            candidate_backward = initial_rank[candidate_forward, :int(np.around(k1 / 2)) + 1]
            fi_candidate = np.where(candidate_backward == candidate)[0]
            candidate_reciprocal = candidate_forward[fi_candidate]
            if len(np.intersect1d(candidate_reciprocal, reciprocal)) > 2 / 3 * len(candidate_reciprocal):
                expansion = np.append(expansion, candidate_reciprocal)
        expansion = np.unique(expansion)
        weight = np.exp(-original_dist[i, expansion])
        V[i, expansion] = weight / np.sum(weight)
    original_dist = original_dist[:query_num, :]
    if k2 != 1:
        V_qe = np.zeros_like(V, dtype=np.float16)
        for i in range(all_num):
            V_qe[i, :] = np.mean(V[initial_rank[i, :k2], :], axis=0)
        V = V_qe
    inv_index = [np.where(V[:, i] != 0)[0] for i in range(all_num)]
    jaccard_dist = np.zeros_like(original_dist, dtype=np.float16)
    for i in range(query_num):
        temp_min = np.zeros((1, all_num), dtype=np.float16)
        ind_nonzero = np.where(V[i, :] != 0)[0]
        ind_images = [inv_index[ind] for ind in ind_nonzero]
        for j, ind in enumerate(ind_nonzero):
            temp_min[0, ind_images[j]] += np.minimum(V[i, ind], V[ind_images[j], ind])
        jaccard_dist[i] = 1 - temp_min / (2 - temp_min)
    final_dist = jaccard_dist * (1 - lambda_value) + original_dist * lambda_value
    return final_dist[:query_num, query_num:]

def compute_rerank_metrics(qe, ge, q_labels, g_labels, cfg=None):
    cfg = cfg or RUN_CFG.get('rerank', {})
    dist = re_ranking(
        qe, ge,
        k1=int(cfg.get('k1', 20)),
        k2=int(cfg.get('k2', 6)),
        lambda_value=float(cfg.get('lambda_value', 0.3)),
    )
    order_rows = [np.argsort(dist[i]).tolist() for i in range(dist.shape[0])]
    return summarize_order(order_rows, q_imgs, g_imgs, q_labels, g_labels)

def compute_singlequery_rerank_metrics(qe, ge, q_labels, g_labels, cfg=None):
    cfg = cfg or RUN_CFG.get('rerank', {})
    order_rows = []
    for i in range(qe.size(0)):
        if i and i % 50 == 0:
            print(f'  single-query rerank progress: {i}/{qe.size(0)}')
        dist = re_ranking(
            qe[i:i + 1], ge,
            k1=int(cfg.get('k1', 20)),
            k2=int(cfg.get('k2', 6)),
            lambda_value=float(cfg.get('lambda_value', 0.3)),
        )
        order_rows.append(np.argsort(dist[0]).tolist())
    return summarize_order(order_rows, q_imgs, g_imgs, q_labels, g_labels)

def compute_hybrid_singlequery_rerank_metrics(qe, ge, q_labels, g_labels, topn=1, cfg=None):
    cfg = cfg or RUN_CFG.get('rerank', {})
    base_order_rows = similarity_order(qe, ge)
    rerank_order_rows = []
    for i in range(qe.size(0)):
        if i and i % 50 == 0:
            print(f'  hybrid single-query rerank progress: {i}/{qe.size(0)}')
        dist = re_ranking(
            qe[i:i + 1], ge,
            k1=int(cfg.get('k1', 20)),
            k2=int(cfg.get('k2', 6)),
            lambda_value=float(cfg.get('lambda_value', 0.3)),
        )
        rerank_order_rows.append(np.argsort(dist[0]).tolist())

    hybrid_order_rows = []
    for base_order, rerank_order in zip(base_order_rows, rerank_order_rows):
        head = rerank_order[:topn]
        seen = set(head)
        merged = list(head)
        merged.extend([idx for idx in base_order if idx not in seen])
        hybrid_order_rows.append(merged)
    return summarize_order(hybrid_order_rows, q_imgs, g_imgs, q_labels, g_labels)

def metric_line(summary):
    return summary['mAP'], {1: summary['R@1'], 5: summary['R@5'], 10: summary['R@10']}

def rerank_result_name(base, cfg):
    lam = str(float(cfg.get('lambda_value', 0.3))).replace('.', 'p')
    return f"rerank_{base}_k{int(cfg.get('k1', 20))}_k2{int(cfg.get('k2', 6))}_l{lam}"

def ensure_embeddings(mode, emb_cache):
    if mode not in TFMS:
        raise ValueError(f'Unknown embedding mode for rerank: {mode}')
    if mode not in emb_cache:
        qe, q_labels = extract_embeddings(model, q_imgs, TFMS[mode])
        ge, g_labels = extract_embeddings(model, g_imgs, TFMS[mode])
        emb_cache[mode] = (qe, ge, q_labels, g_labels)
    return emb_cache[mode]""")

md("## 4. Evaluate Inference Modes")

co("""results = {}
emb_cache = {}
modes = list(RUN_CFG.get('modes') or ['baseline'])
if any(m.startswith('rerank') for m in modes) and 'baseline' not in modes:
    modes.insert(0, 'baseline')

for mode in modes:
    if mode == 'rerank_grid':
        for cfg in RUN_CFG.get('rerank_grid') or []:
            base = str(cfg.get('base', 'multiscale'))
            qe, ge, q_labels, g_labels = ensure_embeddings(base, emb_cache)
            name = rerank_result_name(base, cfg)
            summary = compute_rerank_metrics(qe, ge, q_labels, g_labels, cfg)
            results[name] = summary
            mAP, rk = metric_line(summary)
            print(f'{name}: mAP={mAP:.2%} R@1={rk[1]:.2%} R@5={rk[5]:.2%} R@10={rk[10]:.2%}')
        continue

    if mode == 'rerank_singlequery' or mode.startswith('rerank_singlequery_'):
        base = 'baseline' if mode == 'rerank_singlequery' else mode[len('rerank_singlequery_'):]
        if base == '':
            base = 'baseline'
        qe, ge, q_labels, g_labels = ensure_embeddings(base, emb_cache)
        cfg = RUN_CFG.get('rerank', {})
        summary = compute_singlequery_rerank_metrics(qe, ge, q_labels, g_labels, cfg)
        name = 'rerank_singlequery_baseline' if mode == 'rerank_singlequery' else f'rerank_singlequery_{base}'
        results[name] = summary
        mAP, rk = metric_line(summary)
        print(f'{name}: mAP={mAP:.2%} R@1={rk[1]:.2%} R@5={rk[5]:.2%} R@10={rk[10]:.2%}')
        continue

    if mode.startswith('hybrid_singlequery_top'):
        rest = mode[len('hybrid_singlequery_top'):]
        top_text, sep, base = rest.partition('_')
        if not sep:
            raise ValueError(f'Hybrid mode must be hybrid_singlequery_topN_base, got: {mode}')
        topn = int(top_text)
        if base == '':
            base = 'baseline'
        qe, ge, q_labels, g_labels = ensure_embeddings(base, emb_cache)
        cfg = RUN_CFG.get('rerank', {})
        summary = compute_hybrid_singlequery_rerank_metrics(qe, ge, q_labels, g_labels, topn=topn, cfg=cfg)
        name = f'hybrid_singlequery_top{topn}_{base}'
        results[name] = summary
        mAP, rk = metric_line(summary)
        print(f'{name}: mAP={mAP:.2%} R@1={rk[1]:.2%} R@5={rk[5]:.2%} R@10={rk[10]:.2%}')
        continue

    if mode == 'rerank' or mode.startswith('rerank_'):
        base = 'baseline' if mode == 'rerank' else mode[len('rerank_'):]
        if base in ('', 'grid'):
            base = 'baseline'
        qe, ge, q_labels, g_labels = ensure_embeddings(base, emb_cache)
        cfg = RUN_CFG.get('rerank', {})
        summary = compute_rerank_metrics(qe, ge, q_labels, g_labels, cfg)
        name = 'rerank_baseline' if mode == 'rerank' else f'rerank_{base}'
        results[name] = summary
        mAP, rk = metric_line(summary)
        print(f'{name}: mAP={mAP:.2%} R@1={rk[1]:.2%} R@5={rk[5]:.2%} R@10={rk[10]:.2%}')
        continue

    if mode not in TFMS:
        raise ValueError(f'Unknown inference mode: {mode}')
    qe, ge, q_labels, g_labels = ensure_embeddings(mode, emb_cache)
    summary = compute_metrics(qe, ge, q_labels, g_labels)
    results[mode] = summary
    mAP, rk = metric_line(summary)
    print(f'{mode}: mAP={mAP:.2%} R@1={rk[1]:.2%} R@5={rk[5]:.2%} R@10={rk[10]:.2%}')""")

md("## 5. Summary")

co("""print()
print('='*70)
print(f'  MIKU INFERENCE-ONLY EVAL | RUN {RUN_CFG["run_id"]}')
print('='*70)
print(f'  Dataset: {len(all_rows)} images, {len(all_artists)} artists')
print(f'  Train: {len(train_artists)} artists, {len(train_rows)} images')
print(f'  Test: {len(test_artists)} artists, Gallery={len(g_imgs)} Query={len(q_imgs)}')
print(f'  Checkpoint: {CKPT}')
print('='*70)
print(f'  {\"Mode\":<24s} {\"mAP\":>8} {\"R@1\":>8} {\"R@5\":>8} {\"R@10\":>8}')
print(f'  {\"-\"*24} {\"-\"*8} {\"-\"*8} {\"-\"*8} {\"-\"*8}')
for name, summary in results.items():
    mAP, rk = metric_line(summary)
    print(f'  {name:<24s} {mAP:>8.2%} {rk[1]:>8.2%} {rk[5]:>8.2%} {rk[10]:>8.2%}')
print('='*70)

out_dir = Path('/kaggle/working') if IS_KAGGLE else Path('outputs') / 'miku_inference_eval' / str(RUN_CFG['run_id'])
out_dir.mkdir(parents=True, exist_ok=True)
out = {
    'run_config': RUN_CFG,
    'checkpoint': str(CKPT),
    'dataset': 'miku',
    'dataset_root': str(DD),
    'images': len(all_rows),
    'artists': len(all_artists),
    'train_artists': len(train_artists),
    'test_artists': len(test_artists),
    'gallery': len(g_imgs),
    'query': len(q_imgs),
    'results': {
        n: {'mAP': s['mAP'], 'R@1': s['R@1'], 'R@5': s['R@5'], 'R@10': s['R@10']}
        for n, s in results.items()
    }
}
out_path = out_dir / f'{RUN_CFG["run_id"]}_miku_inference_eval_results.json'
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=2)
print(f'Results saved to {out_path}')

failure_topn = int(RUN_CFG.get('failure_topn', 40))
for name, summary in results.items():
    artist_path = out_dir / f'{RUN_CFG["run_id"]}_{name}_per_artist.json'
    with open(artist_path, 'w', encoding='utf-8') as f:
        json.dump(summary['per_artist'], f, indent=2)

    query_jsonl_path = out_dir / f'{RUN_CFG["run_id"]}_{name}_per_query.jsonl'
    with open(query_jsonl_path, 'w', encoding='utf-8') as f:
        for row in summary['per_query']:
            f.write(json.dumps(row, ensure_ascii=False) + '\\n')

    query_csv_path = out_dir / f'{RUN_CFG["run_id"]}_{name}_per_query.csv'
    with open(query_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                'query_index', 'query_artist', 'query_artist_name', 'query_cid',
                'ap', 'top1_hit', 'first_hit_rank', 'top1_artist',
                'top1_artist_name', 'top1_cid', 'query_relpath', 'top1_relpath'
            ],
        )
        writer.writeheader()
        for r in summary['per_query']:
            writer.writerow({
                'query_index': r['query_index'],
                'query_artist': r['query_artist'],
                'query_artist_name': r.get('query_artist_name', ''),
                'query_cid': r.get('query_cid', ''),
                'ap': r['ap'],
                'top1_hit': r['top1_hit'],
                'first_hit_rank': r['first_hit_rank'],
                'top1_artist': r['top1_artist'],
                'top1_artist_name': r.get('top1_artist_name', ''),
                'top1_cid': r.get('top1_cid', ''),
                'query_relpath': r.get('query_relpath', ''),
                'top1_relpath': r.get('top1_relpath', ''),
            })

    failures = [r for r in summary['per_query'] if not r['top1_hit']]
    failures.sort(key=lambda r: (r['ap'], r['first_hit_rank'] or 999999))
    fail_path = out_dir / f'{RUN_CFG["run_id"]}_{name}_top_failures.csv'
    with open(fail_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                'query_artist', 'query_artist_name', 'query_cid', 'ap',
                'first_hit_rank', 'top1_artist', 'top1_artist_name',
                'top1_cid', 'query_path', 'top1_path',
                'query_relpath', 'top1_relpath'
            ],
        )
        writer.writeheader()
        for r in failures[:failure_topn]:
            writer.writerow({
                'query_artist': r['query_artist'],
                'query_artist_name': r.get('query_artist_name', ''),
                'query_cid': r.get('query_cid', ''),
                'ap': r['ap'],
                'first_hit_rank': r['first_hit_rank'],
                'top1_artist': r['top1_artist'],
                'top1_artist_name': r.get('top1_artist_name', ''),
                'top1_cid': r.get('top1_cid', ''),
                'query_path': r['query_path'],
                'top1_path': r['top1_path'],
                'query_relpath': r.get('query_relpath', ''),
                'top1_relpath': r.get('top1_relpath', ''),
            })
    print(f'Analysis saved for {name}: {artist_path.name}, {query_csv_path.name}, {fail_path.name}')

analysis_modes = [
    m for m in [
        'baseline',
        'multiscale',
        'hybrid_singlequery_top1_multiscale',
        'rerank_singlequery_multiscale',
    ]
    if m in results
]

if analysis_modes:
    all_artist_ids = sorted({
        wid
        for mode in analysis_modes
        for wid in results[mode]['per_artist'].keys()
    })
    comp_path = out_dir / f'{RUN_CFG["run_id"]}_per_artist_comparison.csv'
    fixed_fields = [
        'artist', 'artist_name', 'dataset_total', 'dataset_miku', 'dataset_other',
        'queries', 'query_miku', 'query_other'
    ]
    metric_fields = []
    for mode in analysis_modes:
        metric_fields.extend([f'{mode}_AP', f'{mode}_R@1', f'{mode}_miss_top1'])
    extra_fields = []
    if 'baseline' in analysis_modes and 'multiscale' in analysis_modes:
        extra_fields.extend(['delta_multiscale_vs_baseline_AP', 'delta_multiscale_vs_baseline_R@1'])
    if 'multiscale' in analysis_modes and 'hybrid_singlequery_top1_multiscale' in analysis_modes:
        extra_fields.extend(['delta_hybrid_vs_multiscale_AP', 'delta_hybrid_vs_multiscale_R@1'])
    with open(comp_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fixed_fields + metric_fields + extra_fields)
        writer.writeheader()
        for wid in all_artist_ids:
            info = artist_info(wid)
            first_mode = next((m for m in analysis_modes if wid in results[m]['per_artist']), None)
            first = results[first_mode]['per_artist'].get(wid, {}) if first_mode else {}
            row = {
                **info,
                'queries': first.get('queries', 0),
                'query_miku': first.get('query_miku', 0),
                'query_other': first.get('query_other', 0),
            }
            for mode in analysis_modes:
                pa = results[mode]['per_artist'].get(wid, {})
                row[f'{mode}_AP'] = pa.get('AP', '')
                row[f'{mode}_R@1'] = pa.get('R@1', '')
                row[f'{mode}_miss_top1'] = pa.get('miss_top1', '')
            if 'baseline' in analysis_modes and 'multiscale' in analysis_modes:
                b = results['baseline']['per_artist'].get(wid, {})
                ms = results['multiscale']['per_artist'].get(wid, {})
                row['delta_multiscale_vs_baseline_AP'] = (
                    ms.get('AP', 0.0) - b.get('AP', 0.0)
                    if b and ms else ''
                )
                row['delta_multiscale_vs_baseline_R@1'] = (
                    ms.get('R@1', 0.0) - b.get('R@1', 0.0)
                    if b and ms else ''
                )
            if 'multiscale' in analysis_modes and 'hybrid_singlequery_top1_multiscale' in analysis_modes:
                ms = results['multiscale']['per_artist'].get(wid, {})
                hy = results['hybrid_singlequery_top1_multiscale']['per_artist'].get(wid, {})
                row['delta_hybrid_vs_multiscale_AP'] = (
                    hy.get('AP', 0.0) - ms.get('AP', 0.0)
                    if ms and hy else ''
                )
                row['delta_hybrid_vs_multiscale_R@1'] = (
                    hy.get('R@1', 0.0) - ms.get('R@1', 0.0)
                    if ms and hy else ''
                )
            writer.writerow(row)
    print(f'Per-artist comparison saved: {comp_path}')

def write_confusions(mode):
    counts = defaultdict(int)
    examples = {}
    for r in results[mode]['per_query']:
        if r['top1_hit']:
            continue
        key = (r['query_artist'], r['top1_artist'])
        counts[key] += 1
        examples.setdefault(key, r)
    path = out_dir / f'{RUN_CFG["run_id"]}_{mode}_artist_confusions.csv'
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                'query_artist', 'query_artist_name', 'top1_artist',
                'top1_artist_name', 'count', 'example_query_relpath',
                'example_top1_relpath'
            ],
        )
        writer.writeheader()
        for (qa, ta), count in sorted(counts.items(), key=lambda x: -x[1]):
            ex = examples[(qa, ta)]
            writer.writerow({
                'query_artist': qa,
                'query_artist_name': artist_names.get(qa, ''),
                'top1_artist': ta,
                'top1_artist_name': artist_names.get(ta, ''),
                'count': count,
                'example_query_relpath': ex.get('query_relpath', ''),
                'example_top1_relpath': ex.get('top1_relpath', ''),
            })
    return path

confusion_paths = []
for mode in analysis_modes:
    confusion_paths.append(write_confusions(mode))

transition_path = None
transition_counts = defaultdict(int)
if 'multiscale' in results and 'hybrid_singlequery_top1_multiscale' in results:
    src_mode = 'multiscale'
    dst_mode = 'hybrid_singlequery_top1_multiscale'
    src_q = {r['query_index']: r for r in results[src_mode]['per_query']}
    dst_q = {r['query_index']: r for r in results[dst_mode]['per_query']}
    transition_path = out_dir / f'{RUN_CFG["run_id"]}_query_transition_{src_mode}_to_{dst_mode}.csv'
    with open(transition_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                'transition', 'query_index', 'query_artist',
                'query_artist_name', 'query_cid', 'src_ap', 'dst_ap',
                'src_first_hit_rank', 'dst_first_hit_rank',
                'src_top1_artist', 'dst_top1_artist',
                'query_relpath', 'src_top1_relpath', 'dst_top1_relpath'
            ],
        )
        writer.writeheader()
        for qi in sorted(src_q):
            s = src_q[qi]
            d = dst_q[qi]
            if (not s['top1_hit']) and d['top1_hit']:
                transition = 'rescued'
            elif s['top1_hit'] and (not d['top1_hit']):
                transition = 'regressed'
            elif s['top1_hit'] and d['top1_hit']:
                transition = 'stable_hit'
            else:
                transition = 'persistent_fail'
            transition_counts[transition] += 1
            writer.writerow({
                'transition': transition,
                'query_index': qi,
                'query_artist': s['query_artist'],
                'query_artist_name': s.get('query_artist_name', ''),
                'query_cid': s.get('query_cid', ''),
                'src_ap': s['ap'],
                'dst_ap': d['ap'],
                'src_first_hit_rank': s['first_hit_rank'],
                'dst_first_hit_rank': d['first_hit_rank'],
                'src_top1_artist': s['top1_artist'],
                'dst_top1_artist': d['top1_artist'],
                'query_relpath': s.get('query_relpath', ''),
                'src_top1_relpath': s.get('top1_relpath', ''),
                'dst_top1_relpath': d.get('top1_relpath', ''),
            })
    print(f'Query transition saved: {transition_path}')

report_path = out_dir / f'{RUN_CFG["run_id"]}_failure_analysis_report.md'
report_lines = [
    f'# Miku Per-Artist Failure Analysis: {RUN_CFG["run_id"]}',
    '',
    f'- Dataset: {len(all_rows)} images / {len(all_artists)} artists',
    f'- Test: {len(test_artists)} artists, {len(q_imgs)} query, {len(g_imgs)} gallery',
    f'- Modes analyzed: {", ".join(analysis_modes)}',
    '',
    '## Metrics',
    '',
    '| Mode | mAP | R@1 | R@5 | R@10 |',
    '|---|---:|---:|---:|---:|',
]
for mode in analysis_modes:
    s = results[mode]
    report_lines.append(
        f'| {mode} | {s["mAP"]:.2%} | {s["R@1"]:.2%} | {s["R@5"]:.2%} | {s["R@10"]:.2%} |'
    )

if transition_counts:
    report_lines.extend([
        '',
        '## Query Transitions',
        '',
        '| Transition | Count |',
        '|---|---:|',
    ])
    for key in ['rescued', 'regressed', 'persistent_fail', 'stable_hit']:
        report_lines.append(f'| {key} | {transition_counts.get(key, 0)} |')

def append_artist_table(title, mode, sort_key, reverse=False, limit=12):
    rows = list(results[mode]['per_artist'].values())
    rows.sort(key=sort_key, reverse=reverse)
    report_lines.extend([
        '',
        f'## {title}',
        '',
        '| Artist | Name | Queries | Dataset Miku/Other | AP | R@1 | Miss@1 |',
        '|---|---|---:|---:|---:|---:|---:|',
    ])
    for r in rows[:limit]:
        report_lines.append(
            f'| {r["artist"]} | {r.get("artist_name", "")} | {r["queries"]} | '
            f'{r.get("dataset_miku", 0)}/{r.get("dataset_other", 0)} | '
            f'{r["AP"]:.3f} | {r["R@1"]:.3f} | {r["miss_top1"]} |'
        )

if 'hybrid_singlequery_top1_multiscale' in results:
    append_artist_table(
        'Worst Artists Under Deployment Hybrid',
        'hybrid_singlequery_top1_multiscale',
        lambda r: (r['R@1'], r['AP'], -r['queries']),
    )
if 'multiscale' in results and 'hybrid_singlequery_top1_multiscale' in results:
    rows = []
    for wid in results['multiscale']['per_artist']:
        ms = results['multiscale']['per_artist'][wid]
        hy = results['hybrid_singlequery_top1_multiscale']['per_artist'][wid]
        rows.append((wid, hy['R@1'] - ms['R@1'], hy['AP'] - ms['AP'], hy, ms))
    rows.sort(key=lambda x: (-x[1], -x[2]))
    report_lines.extend([
        '',
        '## Artists Most Rescued By Hybrid',
        '',
        '| Artist | Name | Queries | Delta R@1 | Delta AP | Hybrid R@1 | Multiscale R@1 |',
        '|---|---|---:|---:|---:|---:|---:|',
    ])
    for wid, dr1, dap, hy, ms in rows[:12]:
        report_lines.append(
            f'| {wid} | {hy.get("artist_name", "")} | {hy["queries"]} | '
            f'{dr1:+.3f} | {dap:+.3f} | {hy["R@1"]:.3f} | {ms["R@1"]:.3f} |'
        )
    rows.sort(key=lambda x: (x[1], x[2]))
    report_lines.extend([
        '',
        '## Artists Most Regressed By Hybrid',
        '',
        '| Artist | Name | Queries | Delta R@1 | Delta AP | Hybrid R@1 | Multiscale R@1 |',
        '|---|---|---:|---:|---:|---:|---:|',
    ])
    for wid, dr1, dap, hy, ms in rows[:12]:
        report_lines.append(
            f'| {wid} | {hy.get("artist_name", "")} | {hy["queries"]} | '
            f'{dr1:+.3f} | {dap:+.3f} | {hy["R@1"]:.3f} | {ms["R@1"]:.3f} |'
        )

report_lines.extend([
    '',
    '## Generated Files',
    '',
    f'- Per-artist comparison: `{comp_path.name}`' if analysis_modes else '',
    f'- Query transition: `{transition_path.name}`' if transition_path else '',
])
for p in confusion_paths:
    report_lines.append(f'- Artist confusions: `{p.name}`')

with open(report_path, 'w', encoding='utf-8') as f:
    f.write('\\n'.join([line for line in report_lines if line is not None]))
print(f'Failure analysis report saved: {report_path}')""")

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

out_dir = ROOT / "notebooks"
out_dir.mkdir(parents=True, exist_ok=True)
payload = json.dumps(notebook, indent=1, ensure_ascii=False)
specific = out_dir / f"miku_inference_eval_{SAFE_RUN_ID}.ipynb"
specific.write_text(payload, encoding="utf-8")
canonical = out_dir / "miku_inference_eval.ipynb"
if RUN_CFG.get("update_canonical"):
    canonical.write_text(payload, encoding="utf-8")
    print(f"Updated canonical: {canonical}")
print(f"Written: {specific} ({specific.stat().st_size/1024:.0f} KB, {len(cells)} cells)")
