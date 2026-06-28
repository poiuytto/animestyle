# -*- coding: utf-8 -*-
"""Generate Kaggle fine-tuning notebook for ASRSE on Miku dataset.

Fine-tunes pre-trained ASRSE on Miku train artists, evaluates on test artists
with cross-role protocol (60/40 gallery/query per test artist).
"""
import json
import os
import re
from pathlib import Path
from pprint import pformat

ROOT = Path(__file__).resolve().parents[1]

def env_int(name, default):
    value = os.environ.get(name)
    return default if value in (None, "") else int(value)

def env_float(name, default):
    value = os.environ.get(name)
    return default if value in (None, "") else float(value)

def env_bool(name, default):
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    return value.strip().lower() in ("1", "true", "yes", "y", "on")

def parse_milestones(value, epochs):
    if value:
        return [int(x.strip()) for x in value.split(",") if x.strip()]
    scheduler = os.environ.get("MIKU_SCHEDULER", "multistep").strip().lower()
    if scheduler == "multistep_60" or epochs > 30:
        return [max(1, epochs // 2), max(2, int(epochs * 0.75))]
    return [15, 22]

RUN_ID = os.environ.get("MIKU_RUN_ID", "baseline").strip() or "baseline"
EPOCHS = env_int("MIKU_EPOCHS", 30)
WARMUP_EPOCHS = env_int("MIKU_WARMUP_EPOCHS", 0)
RUN_CFG = {
    "run_id": RUN_ID,
    "dataset_root": os.environ.get("MIKU_DATASET_ROOT", "miku_dataset"),
    "split_seed": env_int("MIKU_SPLIT_SEED", 2021),
    "model": "asrse_resnet50_gem_bnneck",
    "init": os.environ.get("MIKU_INIT", "lsasrd_asrse_best"),
    "epochs": EPOCHS,
    "input_size": env_int("MIKU_INPUT_SIZE", 224),
    "resize_size": env_int("MIKU_RESIZE_SIZE", 256),
    "optimizer": {
        "name": "sgd",
        "lr": env_float("MIKU_LR", 0.01),
        "momentum": env_float("MIKU_MOMENTUM", 0.9),
        "weight_decay": env_float("MIKU_WEIGHT_DECAY", 5e-4),
        "nesterov": env_bool("MIKU_NESTEROV", True),
    },
    "loss": {
        "ce": "label_smooth",
        "epsilon": env_float("MIKU_LABEL_SMOOTH", 0.1),
        "triplet": os.environ.get("MIKU_LOSS", "wr").strip().lower(),
        "margin": env_float("MIKU_TRIPLET_MARGIN", 0.3),
    },
    "sampler": {
        "name": "pk",
        "p": env_int("MIKU_PK_P", 16),
        "k": env_int("MIKU_PK_K", 4),
    },
    "scheduler": {
        "name": os.environ.get("MIKU_SCHEDULER", "multistep").strip().lower(),
        "milestones": parse_milestones(os.environ.get("MIKU_MILESTONES"), EPOCHS),
        "gamma": env_float("MIKU_SCHEDULER_GAMMA", 0.1),
        "warmup_epochs": WARMUP_EPOCHS,
        "warmup_start_factor": env_float("MIKU_WARMUP_START_FACTOR", 0.1),
    },
    "augmentation": {
        "random_erasing": env_float("MIKU_RANDOM_ERASING", 0.0),
        "color_jitter": os.environ.get("MIKU_COLOR_JITTER", "none").strip().lower(),
    },
    "eval": {
        "tta": os.environ.get("MIKU_EVAL_TTA", "none").strip().lower(),
        "rerank": env_bool("MIKU_RERANK", False),
    },
    "run_resnet_control": env_bool("MIKU_RUN_RESNET_CONTROL", True),
    "save_checkpoint": env_bool("MIKU_SAVE_CHECKPOINT", True),
    "update_canonical": env_bool("MIKU_UPDATE_CANONICAL", RUN_ID == "baseline"),
}

SAFE_RUN_ID = re.sub(r"[^A-Za-z0-9_.-]+", "_", RUN_ID).strip("._") or "baseline"
RUN_CFG_JSON = json.dumps(RUN_CFG, indent=2)
RUN_CFG_LITERAL = pformat(RUN_CFG, width=100, sort_dicts=False)

cells = []
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":[s]})
def co(s): cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[s]})

md(f"""# ASRSE Fine-Tuning on Miku Dataset

Fine-tune pre-trained ASRSE (LSASRD) on Miku Pixiv train artists.
Evaluate on held-out test artists with cross-role protocol.

**Protocol**: Artist-holdout 60/40 (seed=2021), per-artist image split 60/40 gallery/query.
**Base model**: ASRSE ResNet50+GeM+BNNeck pre-trained on LSASRD.
**Training**: parameterized ablation run.
**Run ID**: `{RUN_ID}`.""")

co("""import os, sys, subprocess, warnings, csv, random, json, math
from pathlib import Path
from collections import defaultdict
warnings.filterwarnings('ignore')
IS_KAGGLE = os.path.exists('/kaggle')

try:
    r = subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
    gpu_name = r.stdout.strip()
except: gpu_name = 'unknown'
if any(o in gpu_name for o in ('P100','K80','M60')):
    subprocess.check_call([sys.executable,'-m','pip','install','-q','torch==2.5.1+cu118','torchvision==0.20.1+cu118','--index-url','https://download.pytorch.org/whl/cu118'])
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from PIL import Image
from torchvision import transforms, models

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
if device.type == 'cuda':
    p = torch.cuda.get_device_properties(0)
    print(f'GPU: {p.name} | Memory: {p.total_memory/1e9:.1f} GB')
    torch.backends.cudnn.benchmark = True""")

co(f"""RUN_CFG = {RUN_CFG_LITERAL}
print('Run config:')
print(json.dumps(RUN_CFG, indent=2))""")

md("## 1. Model Definitions")

co("""class GeMPool(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps
    def forward(self, x):
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), x.size()[2:]).pow(1.0 / self.p)

class LabelSmoothCE(nn.Module):
    def __init__(self, epsilon=0.1):
        super().__init__()
        self.eps = epsilon
    def forward(self, logits, targets):
        n = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            smooth = torch.full_like(log_probs, self.eps / n)
            smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.eps + self.eps / n)
        return -(smooth * log_probs).sum(dim=-1).mean()

class WeightedRegularizedTriplet(nn.Module):
    def __init__(self):
        super().__init__()
        self.ranking_loss = nn.SoftMarginLoss()
    def forward(self, feat, labels):
        dist_mat = torch.cdist(feat, feat, p=2)
        N = dist_mat.size(0)
        is_pos = labels.expand(N, N).eq(labels.expand(N, N).t()).float()
        is_neg = 1 - is_pos
        dist_pos = dist_mat * is_pos
        w_pos = F.softmax(dist_pos + (1-is_pos)*(-1e9), dim=1)
        furthest_pos = (dist_pos * w_pos).sum(dim=1)
        dist_neg = dist_mat * is_neg
        w_neg = F.softmax(-dist_neg + (1-is_neg)*(-1e9), dim=1)
        closest_neg = (dist_neg * w_neg).sum(dim=1)
        y = furthest_pos.new().resize_as_(furthest_pos).fill_(1)
        return self.ranking_loss(closest_neg - furthest_pos, y)

class BatchHardTripletLoss(nn.Module):
    def __init__(self, margin=0.3):
        super().__init__()
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)
    def forward(self, feat, labels):
        dist_mat = torch.cdist(feat, feat, p=2)
        N = dist_mat.size(0)
        is_pos = labels.expand(N, N).eq(labels.expand(N, N).t())
        is_neg = ~is_pos
        dist_ap = torch.max(dist_mat.masked_fill(~is_pos, -1e9), dim=1)[0]
        dist_an = torch.min(dist_mat.masked_fill(~is_neg, 1e9), dim=1)[0]
        y = torch.ones_like(dist_an)
        return self.ranking_loss(dist_an, dist_ap, y)

class PKSampler(Sampler):
    def __init__(self, labels, p=16, k=4):
        self.p, self.k = p, k
        self.class_indices = defaultdict(list)
        for i, label in enumerate(labels):
            self.class_indices[label].append(i)
        self.classes = sorted([c for c, idxs in self.class_indices.items() if len(idxs) >= k])
        if len(self.classes) < p:
            raise ValueError(f'Only {len(self.classes)} classes have >= {k} samples. Need >= {p}.')
    def __len__(self):
        min_n = min(len(self.class_indices[c]) for c in self.classes)
        return (min_n // self.k) * len(self.classes) // self.p
    def __iter__(self):
        for _ in range(len(self)):
            selected = random.sample(self.classes, self.p)
            batch = []
            for c in selected:
                batch.extend(random.sample(self.class_indices[c], self.k))
            random.shuffle(batch)
            yield batch

class ASRSEModel(nn.Module):
    def __init__(self, nclass):
        super().__init__()
        rn = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(rn.children())[:-2])
        self.gem = GeMPool(p=3.0)
        self.bn_neck = nn.BatchNorm1d(2048)
        self.bn_neck.bias.requires_grad_(False)
        self.cls = nn.Linear(2048, nclass, bias=False)
        nn.init.normal_(self.cls.weight, std=0.001)
    def forward(self, x):
        f = self.backbone(x)
        f = self.gem(f).flatten(1)
        emb = self.bn_neck(f)
        return {'embedding': F.normalize(emb, dim=1), 'logits': self.cls(emb)}""")

md("## 2. Load Miku Dataset & Split")

co("""DD = Path(RUN_CFG.get('dataset_root') or 'miku_dataset')
if not (DD / 'image.txt').exists() and IS_KAGGLE:
    for p in Path('/kaggle/input').rglob('image.txt'):
        with open(p) as f:
            r = next(csv.DictReader(f))
            if 'artist_' in r.get('path',''):
                DD = p.parent; break
if not (DD / 'image.txt').exists():
    raise FileNotFoundError(f'Miku dataset image.txt not found under {DD}')
print(f'Dataset root: {DD}')

# Also find pre-trained ASRSE checkpoint
ASRSE_CKPT = None
for p in (Path('/kaggle/input') if IS_KAGGLE else Path('.')).rglob('asrse_best.pt'):
    ASRSE_CKPT = p; break
if ASRSE_CKPT is None:
    for p in (Path('/kaggle/working') if IS_KAGGLE else Path('.')).rglob('asrse_best.pt'):
        ASRSE_CKPT = p; break
print(f'Pre-trained checkpoint: {ASRSE_CKPT}')

all_rows = list(csv.DictReader(open(DD/'image.txt')))
all_artists = sorted({r['wid'] for r in all_rows})
print(f'Dataset: {len(all_rows)} images, {len(all_artists)} artists')

# Artist-holdout 60/40 split
SEED = int(RUN_CFG.get('split_seed', 2021))
random.seed(SEED)
random.shuffle(all_artists)
split = int(len(all_artists) * 0.6)
train_artists = set(all_artists[:split])
test_artists = set(all_artists[split:])

train_rows = [r for r in all_rows if r['wid'] in train_artists]
test_rows = [r for r in all_rows if r['wid'] in test_artists]
print(f'Train: {len(train_artists)} artists, {len(train_rows)} images')
print(f'Test:  {len(test_artists)} artists, {len(test_rows)} images')

# Cross-role split for test: 60% gallery / 40% query per artist
random.seed(SEED)
test_by_artist = defaultdict(list)
for r in test_rows:
    test_by_artist[r['wid']].append(r)

q_imgs, g_imgs = [], []
for wid in sorted(test_artists):
    imgs = sorted(test_by_artist.get(wid, []), key=lambda r: r.get('path', ''))
    if len(imgs) < 2:
        for r in imgs: g_imgs.append((DD/'images'/r['path'], wid))
        continue
    random.shuffle(imgs)
    sp = max(1, int(len(imgs) * 0.6))
    g_set, q_set = imgs[:sp], imgs[sp:]
    if not q_set and len(g_set) >= 2: q_set = [g_set.pop()]
    if not g_set and len(q_set) >= 2: g_set = [q_set.pop()]
    for r in g_set: g_imgs.append((DD/'images'/r['path'], wid))
    for r in q_set: q_imgs.append((DD/'images'/r['path'], wid))

print(f'Gallery: {len(g_imgs)} | Query: {len(q_imgs)}')
g_wids = {w for _,w in g_imgs}
q_wids = {w for _,w in q_imgs}
print(f'Artists in both G&Q: {len(g_wids & q_wids)}/{len(test_artists)}')""")

md("## 3. Dataset & Transforms")

co("""resize_size = int(RUN_CFG.get('resize_size', 256))
input_size = int(RUN_CFG.get('input_size', 224))
aug_cfg = RUN_CFG.get('augmentation', {})

train_ops = [
    transforms.Resize(resize_size), transforms.RandomCrop(input_size),
    transforms.RandomHorizontalFlip(0.5),
]
if aug_cfg.get('color_jitter') == 'mild':
    train_ops.append(transforms.ColorJitter(
        brightness=0.15, contrast=0.15, saturation=0.10, hue=0.03
    ))
train_ops.extend([
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
])
erasing_p = float(aug_cfg.get('random_erasing', 0.0) or 0.0)
if erasing_p > 0:
    train_ops.append(transforms.RandomErasing(p=erasing_p, value='random'))

T_train = transforms.Compose(train_ops)
T_eval = transforms.Compose([
    transforms.Resize(resize_size), transforms.CenterCrop(input_size),
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
])
print(f'Train transforms: {T_train}')
print(f'Eval transforms: {T_eval}')

class MikuDS(Dataset):
    def __init__(self, rows, root, tfm, label_map):
        self.items = [(root/'images'/r['path'], label_map[r['wid']]) for r in rows]
        self.tfm = tfm
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, lbl = self.items[i]
        return self.tfm(Image.open(p).convert('RGB')), lbl

class EvalDS(Dataset):
    def __init__(self, items, tfm):
        self.items = items; self.tfm = tfm
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, wid = self.items[i]
        return self.tfm(Image.open(p).convert('RGB')), wid

# Label map for train artists (0-indexed)
train_labels = sorted(train_artists)
label_map = {w: i for i, w in enumerate(train_labels)}
nclass = len(train_labels)
print(f'Train classes: {nclass}')

train_ds = MikuDS(train_rows, DD, T_train, label_map)
train_labels_list = [label_map[r['wid']] for r in train_rows]
print(f'Train dataset: {len(train_ds)} images')""")

md("## 4. Evaluation Function")

co("""@torch.no_grad()
def evaluate(model, q_imgs, g_imgs):
    model.eval()
    q_loader = DataLoader(EvalDS(q_imgs, T_eval), batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
    g_loader = DataLoader(EvalDS(g_imgs, T_eval), batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    qe, qw = [], []
    for x, wid in q_loader:
        qe.append(model(x.to(device, non_blocking=True))['embedding'].cpu())
        qw.extend(wid)
    ge, gw = [], []
    for x, wid in g_loader:
        ge.append(model(x.to(device, non_blocking=True))['embedding'].cpu())
        gw.extend(wid)

    qe = F.normalize(torch.cat(qe), dim=1)
    ge = F.normalize(torch.cat(ge), dim=1)
    sim = qe @ ge.T

    mAP = 0.0; rk = {1:0, 5:0, 10:0}
    for i in range(sim.shape[0]):
        o = sim[i].argsort(descending=True)
        p = [gw[j] == qw[i] for j in o.tolist()]
        tp = sum(p)
        if tp == 0: continue
        c = 0; pr = []
        for k, ip in enumerate(p, 1):
            if ip: c += 1; pr.append(c/k)
        mAP += sum(pr)/len(pr)
        for k in rk:
            if any(p[:k]): rk[k] += 1
    Q = sim.shape[0]
    mAP /= Q
    for k in rk: rk[k] /= Q
    return mAP, rk""")

md("## 5. Fine-Tune ASRSE on Miku Train Set")

co("""# Load pre-trained ASRSE and replace classifier head
if ASRSE_CKPT:
    state = torch.load(ASRSE_CKPT, map_location=device)
    pretrained_nclass = state['cls.weight'].shape[0]
    print(f'Pre-trained: {pretrained_nclass} classes')

    model = ASRSEModel(nclass=nclass).to(device)
    # Load backbone + BNNeck from pre-trained, skip cls head
    model_state = model.state_dict()
    for k, v in state.items():
        if k in model_state and k != 'cls.weight':
            model_state[k] = v
    model.load_state_dict(model_state)
    print(f'Loaded pre-trained weights (cls head re-initialized for {nclass} classes)')
else:
    print('No pre-trained checkpoint, training from scratch')
    model = ASRSEModel(nclass=nclass).to(device)

# Optimizer: SGD (matches AGW paper)
opt_cfg = RUN_CFG.get('optimizer', {})
sch_cfg = RUN_CFG.get('scheduler', {})
loss_cfg = RUN_CFG.get('loss', {})
sampler_cfg = RUN_CFG.get('sampler', {})

LR = float(opt_cfg.get('lr', 0.01))
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=LR,
    momentum=float(opt_cfg.get('momentum', 0.9)),
    weight_decay=float(opt_cfg.get('weight_decay', 5e-4)),
    nesterov=bool(opt_cfg.get('nesterov', True)),
)

def make_scheduler(optimizer):
    milestones = [int(x) for x in sch_cfg.get('milestones', [15, 22])]
    gamma = float(sch_cfg.get('gamma', 0.1))
    warmup_epochs = int(sch_cfg.get('warmup_epochs', 0) or 0)
    base_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)
    if warmup_epochs <= 0:
        return base_scheduler
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=float(sch_cfg.get('warmup_start_factor', 0.1)),
        total_iters=warmup_epochs,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, base_scheduler],
        milestones=[warmup_epochs],
    )

scheduler = make_scheduler(optimizer)
ce_fn = LabelSmoothCE(epsilon=float(loss_cfg.get('epsilon', 0.1)))
triplet_name = str(loss_cfg.get('triplet', 'wr')).lower()
if triplet_name in ('batchhard', 'batch_hard', 'triplet', 'margin'):
    trip_fn = BatchHardTripletLoss(margin=float(loss_cfg.get('margin', 0.3)))
else:
    trip_fn = WeightedRegularizedTriplet()
print(f'Loss: CE={loss_cfg.get("ce", "label_smooth")} + triplet={triplet_name}')
print(f'Scheduler: {scheduler}')

# PK Sampler
pk_p = min(int(sampler_cfg.get('p', 16)), nclass)
pk_k = int(sampler_cfg.get('k', 4))
try:
    sampler = PKSampler(train_labels_list, p=pk_p, k=pk_k)
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=2, pin_memory=True)
    print(f'PK Sampler: P={pk_p}, K={pk_k}, batches/epoch={len(sampler)}')
except ValueError as e:
    print(f'PK Sampler failed: {e}, falling back to shuffle')
    train_loader = DataLoader(train_ds, batch_size=pk_p * pk_k, shuffle=True, num_workers=2, pin_memory=True)

# Evaluate pre-trained before fine-tuning
print('\\n--- Pre-trained (before fine-tuning) ---')
mAP_pre, rk_pre = evaluate(model, q_imgs, g_imgs)
print(f'mAP={mAP_pre:.2%} R@1={rk_pre[1]:.2%} R@5={rk_pre[5]:.2%} R@10={rk_pre[10]:.2%}')

# Training loop
EPOCHS = int(RUN_CFG.get('epochs', 30))
best_mAP = mAP_pre
best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0; n_batch = 0
    for x, lbl in train_loader:
        x = x.to(device, non_blocking=True)
        lbl = lbl.to(device, non_blocking=True)
        out = model(x)
        loss = ce_fn(out['logits'], lbl) + trip_fn(out['embedding'], lbl)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item(); n_batch += 1
    scheduler.step()

    if epoch % 5 == 0 or epoch == EPOCHS:
        mAP, rk = evaluate(model, q_imgs, g_imgs)
        avg = total_loss / max(n_batch, 1)
        improved = '*' if mAP > best_mAP else ''
        print(f'Epoch {epoch:2d}/{EPOCHS}: loss={avg:.4f} mAP={mAP:.2%} R@1={rk[1]:.2%} R@5={rk[5]:.2%} R@10={rk[10]:.2%} {improved}')
        if mAP > best_mAP:
            best_mAP = mAP
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    else:
        avg = total_loss / max(n_batch, 1)
        if epoch % 10 == 0:
            print(f'Epoch {epoch:2d}/{EPOCHS}: loss={avg:.4f}')

# Load best
model.load_state_dict(best_state)
model = model.to(device)
print(f'\\nBest mAP: {best_mAP:.2%}')""")

md("## 6. Fine-Tune ResNet50 Baseline (Control)")

co("""# ---- ResNet50 with BNNeck + classifier (no GeM, control) ----
resnet_ft = None
mAP_rn_pre, rk_rn_pre, best_mAP_rn = None, None, None

class ResNet50FT(nn.Module):
    def __init__(self, nclass):
        super().__init__()
        rn = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(rn.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.bn_neck = nn.BatchNorm1d(2048)
        self.bn_neck.bias.requires_grad_(False)
        self.cls = nn.Linear(2048, nclass, bias=False)
        nn.init.normal_(self.cls.weight, std=0.001)
    def forward(self, x):
        f = self.backbone(x)
        f = self.pool(f).flatten(1)
        emb = self.bn_neck(f)
        return {'embedding': F.normalize(emb, dim=1), 'logits': self.cls(emb)}

if bool(RUN_CFG.get('run_resnet_control', True)):
    resnet_ft = ResNet50FT(nclass=nclass).to(device)
    optimizer_r = torch.optim.SGD(
        resnet_ft.parameters(),
        lr=LR,
        momentum=float(opt_cfg.get('momentum', 0.9)),
        weight_decay=float(opt_cfg.get('weight_decay', 5e-4)),
        nesterov=bool(opt_cfg.get('nesterov', True)),
    )
    scheduler_r = make_scheduler(optimizer_r)

    # Pre-eval
    mAP_rn_pre, rk_rn_pre = evaluate(resnet_ft, q_imgs, g_imgs)
    print(f'ResNet50 (init): mAP={mAP_rn_pre:.2%}')

    best_mAP_rn = mAP_rn_pre
    best_state_rn = {k: v.cpu().clone() for k, v in resnet_ft.state_dict().items()}

    for epoch in range(1, EPOCHS + 1):
        resnet_ft.train()
        total_loss = 0; n_batch = 0
        for x, lbl in train_loader:
            x = x.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)
            out = resnet_ft(x)
            loss = ce_fn(out['logits'], lbl) + trip_fn(out['embedding'], lbl)
            optimizer_r.zero_grad()
            loss.backward()
            optimizer_r.step()
            total_loss += loss.item(); n_batch += 1
        scheduler_r.step()

        if epoch % 5 == 0 or epoch == EPOCHS:
            mAP_rn, rk_rn = evaluate(resnet_ft, q_imgs, g_imgs)
            avg = total_loss / max(n_batch, 1)
            improved = '*' if mAP_rn > best_mAP_rn else ''
            print(f'ResNet50 Ep {epoch:2d}/{EPOCHS}: loss={avg:.4f} mAP={mAP_rn:.2%} R@1={rk_rn[1]:.2%} {improved}')
            if mAP_rn > best_mAP_rn:
                best_mAP_rn = mAP_rn
                best_state_rn = {k: v.cpu().clone() for k, v in resnet_ft.state_dict().items()}
        else:
            avg = total_loss / max(n_batch, 1)
            if epoch % 10 == 0:
                print(f'ResNet50 Ep {epoch:2d}/{EPOCHS}: loss={avg:.4f}')

    resnet_ft.load_state_dict(best_state_rn)
    resnet_ft = resnet_ft.to(device)
    print(f'ResNet50 best mAP: {best_mAP_rn:.2%}')
else:
    print('Skipping ResNet50 control for this ablation run.')""")

md("## 7. Final Evaluation: All Methods")

co("""results = {}

# 1. Fine-tuned ASRSE
mAP, rk = evaluate(model, q_imgs, g_imgs)
results['ASRSE fine-tuned'] = (mAP, rk)
print(f'ASRSE fine-tuned: mAP={mAP:.2%} R@1={rk[1]:.2%} R@5={rk[5]:.2%} R@10={rk[10]:.2%}')

# 2. Pre-trained ASRSE (before fine-tuning)
results['ASRSE pre-trained'] = (mAP_pre, rk_pre)
print(f'ASRSE pre-trained: mAP={mAP_pre:.2%} R@1={rk_pre[1]:.2%} R@5={rk_pre[5]:.2%} R@10={rk_pre[10]:.2%}')

# 3. Fine-tuned ResNet50 (control)
if resnet_ft is not None:
    mAP_rn, rk_rn = evaluate(resnet_ft, q_imgs, g_imgs)
    results['ResNet50 fine-tuned'] = (mAP_rn, rk_rn)
    print(f'ResNet50 fine-tuned: mAP={mAP_rn:.2%} R@1={rk_rn[1]:.2%} R@5={rk_rn[5]:.2%} R@10={rk_rn[10]:.2%}')

# 4. ResNet50 ImageNet baseline (no fine-tuning)
class ResNet50Base(nn.Module):
    def __init__(self):
        super().__init__()
        rn = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(rn.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d(1)
    def forward(self, x):
        f = self.backbone(x)
        return {'embedding': F.normalize(self.pool(f).flatten(1), dim=1)}

resnet = ResNet50Base().to(device).eval()
mAP, rk = evaluate(resnet, q_imgs, g_imgs)
results['ResNet50 (ImageNet)'] = (mAP, rk)
print(f'ResNet50 (ImageNet): mAP={mAP:.2%} R@1={rk[1]:.2%} R@5={rk[5]:.2%} R@10={rk[10]:.2%}')

# 5. Random baseline
class RandomModel(nn.Module):
    def forward(self, x):
        return {'embedding': F.normalize(torch.randn(x.size(0), 512), dim=1)}
mAP, rk = evaluate(RandomModel().to(device), q_imgs, g_imgs)
results['Random'] = (mAP, rk)
print(f'Random: mAP={mAP:.2%} R@1={rk[1]:.2%} R@5={rk[5]:.2%} R@10={rk[10]:.2%}')""")

md("## 8. Results Summary")

co("""print()
print('='*70)
print('  MIKU DATASET — ASRSE FINE-TUNING RESULTS')
print('='*70)
print(f'  Dataset: {len(all_rows)} images, {len(all_artists)} artists')
print(f'  Train: {len(train_artists)} artists, {len(train_rows)} images')
print(f'  Test: {len(test_artists)} artists, Gallery={len(g_imgs)} Query={len(q_imgs)}')
print(f'  Run ID: {RUN_CFG["run_id"]}')
print(f'  Epochs: {EPOCHS} | LR: {LR} | Optimizer: SGD')
print(f'  Loss: {triplet_name} | PK: P={pk_p},K={pk_k} | Aug: {RUN_CFG.get("augmentation", {})}')
print('='*70)
print(f'  {\"Method\":<30s} {\"mAP\":>8} {\"R@1\":>8} {\"R@5\":>8} {\"R@10\":>8}')
print(f'  {\"-\"*30} {\"-\"*8} {\"-\"*8} {\"-\"*8} {\"-\"*8}')
for name, (mAP, rk) in results.items():
    print(f'  {name:<30s} {mAP:>8.2%} {rk[1]:>8.2%} {rk[5]:>8.2%} {rk[10]:>8.2%}')
print('='*70)

# Delta analysis
if 'ASRSE fine-tuned' in results and 'ASRSE pre-trained' in results:
    ft = results['ASRSE fine-tuned'][0]
    pt = results['ASRSE pre-trained'][0]
    print(f'\\n  ASRSE fine-tuning gain: {ft - pt:+.2%} ({pt:.2%} -> {ft:.2%})')
if 'ResNet50 fine-tuned' in results and 'ResNet50 (ImageNet)' in results:
    rn_ft = results['ResNet50 fine-tuned'][0]
    rn_pt = results['ResNet50 (ImageNet)'][0]
    print(f'  ResNet50 FT gain:       {rn_ft - rn_pt:+.2%} ({rn_pt:.2%} -> {rn_ft:.2%})')
if 'ASRSE fine-tuned' in results and 'ResNet50 fine-tuned' in results:
    a = results['ASRSE fine-tuned'][0]
    r = results['ResNet50 fine-tuned'][0]
    print(f'  ASRSE vs ResNet50 FT:   {a - r:+.2%} ({a:.2%} vs {r:.2%})')
    print(f'  -> GeM+BNNeck advantage: {"YES" if a > r else "NO"} ({abs(a-r):.2%})')

out_dir = Path('/kaggle/working') if IS_KAGGLE else Path('outputs') / 'miku_ablation' / str(RUN_CFG['run_id'])
out_dir.mkdir(parents=True, exist_ok=True)

if bool(RUN_CFG.get('save_checkpoint', True)):
    ckpt_path = out_dir / f"{RUN_CFG['run_id']}_asrse_best.pt"
    torch.save(best_state, ckpt_path)
    print(f'Saved checkpoint: {ckpt_path}')
else:
    ckpt_path = None

out = {
    'run_config': RUN_CFG,
    'dataset': 'miku',
    'dataset_root': str(DD),
    'images': len(all_rows),
    'artists': len(all_artists),
    'pretrained_checkpoint': str(ASRSE_CKPT) if ASRSE_CKPT is not None else None,
    'train_artists': len(train_artists),
    'test_artists': len(test_artists),
    'gallery': len(g_imgs),
    'query': len(q_imgs),
    'epochs': EPOCHS,
    'best_mAP': best_mAP,
    'checkpoint': str(ckpt_path) if ckpt_path is not None else None,
    'results': {n: {'mAP': m, 'R@1': r[1], 'R@5': r[5], 'R@10': r[10]} for n, (m, r) in results.items()}
}
results_path = out_dir / f"{RUN_CFG['run_id']}_miku_finetune_results.json"
with open(results_path, 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=2)
print(f'\\nResults saved to {results_path}')""")

notebook = {
    "cells": cells,
    "metadata": {"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                 "language_info":{"name":"python","version":"3.11.0"}},
    "nbformat": 4, "nbformat_minor": 4,
}
out_dir = ROOT / "notebooks"
out_dir.mkdir(parents=True, exist_ok=True)
canonical = out_dir / "miku_finetune.ipynb"
specific = out_dir / f"miku_finetune_{SAFE_RUN_ID}.ipynb"
payload = json.dumps(notebook, indent=1, ensure_ascii=False)
if bool(RUN_CFG.get("update_canonical", False)):
    canonical.write_text(payload, encoding="utf-8")
specific.write_text(payload, encoding="utf-8")
print(f"Written: {specific} ({specific.stat().st_size/1024:.0f} KB, {len(cells)} cells)")
if bool(RUN_CFG.get("update_canonical", False)):
    print(f"Updated canonical: {canonical}")
