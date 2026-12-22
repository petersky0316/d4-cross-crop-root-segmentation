"""D4 unified training pipeline: cross-crop hierarchy transfer
(source=ChronoRoot Arabidopsis fine organs, target=RootNav2 wheat main/lateral roots).

Arms (same backbone/optimizer budget, differ in data+losses+init):
  scratch        target-only, random-init encoder      (budget=1.0 -> full-label ref)
  genpt          target-only, ImageNet-init encoder
  srcpt_pretrain source-only pretrain (head_s fine + head_c coarse)
  srcpt_finetune --warm srcpt/final.pt then naive target finetune (no replay/hierarchy)
  coarsemix      mixed domains, coarse root/background only (head_c)
  hiermix        mixed domains, source-fine + target-native + shared hierarchy (ours)
  eval           full-image eval of any run; metrics: coarse via head_t (head_c for
                 coarsemix), plus coarse_s = head_s marginalization (zero-shot path)
  eval_src       source-domain retention on Arabidopsis val, per-class Dice + root/non-root

Target is --target {wheat,tomato}: same arms, different native label granularity
(wheat bg/main/lateral; tomato bg/main/lateral/other-organ). Root is always classes
1|2, so the shared coarse head means the same thing in both targets.

Model selection for ALL target arms: lateral Dice on a fixed val subset (coarse for
coarsemix/srcpt_pretrain, which have no trainable target fine head) — see sel_score.
"""
import argparse, json, os, time, math, random
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

D4 = os.environ.get('D4_ROOT', os.path.dirname(os.path.abspath(__file__)))
CR2 = os.path.join(os.environ.get('NNUNET_RAW', 'nnUNet_raw'), 'Dataset790_ArabidopsisCR2Split')
PAPER_SPLIT = os.environ.get('D4_PAPER_SPLIT', 'paper_split.json')
S_PLANE = 512
B_DOM = 4
SRC_CLASSES = 7
TGT_CLASSES = 3
COARSE = 2
ROOT_CLASSES = (1, 2)      # "root" for every target and for the source coarse head

TARGETS = {
    'wheat':    {'dir': f'{D4}/wheat',    'tgt_classes': 3, 'mb': 19.1},
    'tomato':   {'dir': f'{D4}/tomato',   'tgt_classes': 4, 'mb': 2.1},
    'rapeseed': {'dir': f'{D4}/rapeseed', 'tgt_classes': 3, 'mb': 4.8},
}
SRC_MB = 8.1                  # Arabidopsis frames: uint8 2464x3280
SPLITS_KEY = ''               # '' -> splits.json; 'loboA' -> splits_loboA.json (rapeseed folds)

def set_splits(key):
    """The group->part map must be identical in train and eval, or a fold run would be scored
    against the primary split's test set. Restored from config.json by every eval path."""
    global SPLITS_KEY
    SPLITS_KEY = key or ''

def set_target(name):
    """Head width is read from the module global at Net() construction time, so the target
    must be fixed before any model or eval is built."""
    global TGT_CLASSES
    TGT_CLASSES = TARGETS[name]['tgt_classes']
    return TARGETS[name]

def load_compat(model, state, log=None):
    """load_state_dict raises on a size mismatch even with strict=False. head_t is the only key
    whose width depends on the target, and it is untrained in a source-only pretrain, so
    mismatched keys are dropped and named instead of silently re-randomised."""
    mine = model.state_dict()
    sd, skipped = {}, []
    for k, v in state.items():
        if k in mine and tuple(mine[k].shape) != tuple(v.shape):
            skipped.append(f'{k}{tuple(v.shape)}->{tuple(mine[k].shape)}')
        else:
            sd[k] = v
    res = model.load_state_dict(sd, strict=False)
    msg = (f'weights: loaded {len(sd)} shape-skipped {skipped} '
           f'missing {list(res.missing_keys)} unexpected {list(res.unexpected_keys)}')
    (log or (lambda *a: print(*a, flush=True)))(msg)
    return res

def root_mask(gt):
    return (gt == ROOT_CLASSES[0]) | (gt == ROOT_CLASSES[1])

# ---------------------------------------------------------------- data
def load_source_records():
    split = json.load(open(PAPER_SPLIT))
    recs = []
    for part in ['train', 'val']:
        for c in split[part]:
            scenario, leaf, stem = c.split('__')
            cam = stem.rsplit('_', 1)[-1]
            recs.append({'case': c, 'img': f'{CR2}/imagesTr/{c}_0000.png',
                         'lab': f'{CR2}/labelsTr/{c}.png',
                         'group': f'{scenario}|{leaf}|cam{cam}', 'part': part})
    return recs, split['test']

def load_target_records(target='wheat'):
    d = TARGETS[target]['dir']
    sp_file = f"{d}/splits{('_' + SPLITS_KEY) if SPLITS_KEY else ''}.json"
    man = json.load(open(f'{d}/manifest.json'))
    sp = json.load(open(sp_file))
    g2part = {}
    for part in ['train', 'val', 'test']:
        for g in sp[part]:
            g2part[g] = part
    train_pool = [x for x in man if g2part.get(x['group']) == 'train']
    val_pool = [x for x in man if g2part.get(x['group']) == 'val']
    test_pool = [x for x in man if g2part.get(x['group']) == 'test']
    for x in man:
        x['lab'] = x['mask']          # rasterised hier mask, not the native label file
    return train_pool, val_pool, test_pool, sp

def budget_groups(sp, frac, seed, min_g=1, n_groups=0):
    """Annotation budget = a whole number of leak-free groups.

    n_groups is the M2 unit: a fraction below the floor collapses onto pool_min, which
    silently turns two budget points into the same size with different members.
    """
    import hashlib
    gs = sorted(sp['train'])
    def key(g):
        return hashlib.md5(f'{seed}|{g}'.encode()).hexdigest()
    gs = sorted(gs, key=key)
    k = n_groups if n_groups else max(min_g, math.ceil(frac * len(gs)))
    if k > len(gs):
        print(f'[budget] n_groups={k} > train pool={len(gs)} -> whole pool used, '
              f'budget_seed={seed} is inert (this point is full labels, not a draw)', flush=True)
    return set(gs[:k])

class RAMStore:
    """Whole-image cache. Wheat frames are colour, so their channel mean is stored as float32
    (19 MB/img); Arabidopsis and tomato frames are single-channel and stay uint8 (8 MB/img),
    converted per crop — numpy's axis-mean of uint8 is elementwise, so the values are identical
    to converting the whole frame."""

    def __init__(self, records, name):
        self.items = {}
        t0 = time.time()
        for r in records:
            key = r.get('case', r.get('stem'))
            if key in self.items:
                continue
            raw = np.asarray(Image.open(r['img']))
            im = raw.mean(axis=2).astype(np.float32) if raw.ndim == 3 else raw
            lb = np.asarray(Image.open(r['lab']))
            if lb.ndim == 3:
                lb = lb[..., 0]
            lb8 = lb.astype(np.uint8)
            imf = im if im.dtype == np.float32 else im.astype(np.float32)
            mu, sd = float(imf.mean()), float(imf.std()) + 1e-6
            # patch prior = root pixels only; a tomato frame's class-3 (seed/hypocotyl/aerial)
            # outweighs its laterals 3:1, so "any label" would steer crops away from the roots
            hit = np.nonzero(root_mask(lb8))
            if not len(hit[0]):
                hit = np.nonzero(lb8)
            ys_, xs_ = hit
            if len(ys_) > 40000:
                sel = np.random.default_rng(3).choice(len(ys_), 40000, replace=False)
                ys_, xs_ = ys_[sel], xs_[sel]
            self.items[key] = (im, mu, sd, lb8, ys_, xs_)
        print(f'[{name}] RAM preload {len(self.items)} imgs in {time.time()-t0:.0f}s', flush=True)

    def get(self, r):
        return self.items[r.get('case', r.get('stem'))]

def mem_avail_gb():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) // 1048576
    return 999

def wait_ram(need_gb, log):
    """4 workers × a 42 GB full-target cache does not fit in 251 GB, and an OOM kill mid-queue
    takes the checkpoint with it — hold the job instead of starting it."""
    for _ in range(90):
        a = mem_avail_gb()
        if a >= need_gb:
            return a
        log(f'RAM wait: {a} GB available, need {need_gb} GB')
        time.sleep(60)
    log(f'RAM wait gave up after 90 min at {mem_avail_gb()} GB available, proceeding')
    return mem_avail_gb()

def sample_patch(store, r, rng, size=S_PLANE):
    im, mu, sd, lb8, ys_, xs_ = store.get(r)
    H, W = lb8.shape
    if rng.random() < 0.8 and len(ys_):
        j = rng.randrange(len(ys_))
        y, x = int(ys_[j]), int(xs_[j])
        y0 = max(0, min(H - size, y - size // 2)) if H >= size else 0
        x0 = max(0, min(W - size, x - size // 2)) if W >= size else 0
    else:
        y0 = rng.randint(0, max(0, H - size)) if H >= size else 0
        x0 = rng.randint(0, max(0, W - size)) if W >= size else 0
    ip = im[y0:y0 + size, x0:x0 + size]
    if ip.dtype != np.float32:
        ip = ip.astype(np.float32)
    lp = lb8[y0:y0 + size, x0:x0 + size].astype(np.int64)
    if ip.shape != (size, size):
        p = np.zeros((size, size), dtype=np.float32); p[:ip.shape[0], :ip.shape[1]] = ip
        q = np.zeros((size, size), dtype=np.int64); q[:lp.shape[0], :lp.shape[1]] = lp
        ip, lp = p, q
    if rng.random() < 0.5:
        ip = np.flip(ip, 1); lp = np.flip(lp, 1)
    if rng.random() < 0.5:
        ip = np.flip(ip, 0); lp = np.flip(lp, 0)
    if rng.random() < 0.5:
        k = rng.randint(1, 3)
        ip = np.rot90(ip, k); lp = np.rot90(lp, k)
    if rng.random() < 0.5:
        ip = ip * np.exp(rng.uniform(-0.25, 0.25)) + rng.uniform(-12, 12)
    ip = (ip - mu) / sd
    return (torch.from_numpy(np.ascontiguousarray(ip, dtype=np.float32))[None],
            torch.from_numpy(np.ascontiguousarray(lp)))

# ---------------------------------------------------------------- model
def gn(c):
    return nn.GroupNorm(8, c)

class ResEnc(nn.Module):
    def __init__(self, in_ch=1):
        super().__init__()
        rz = torchvision.models.resnet34(weights=None)
        self.c1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        self.bn1, self.relu, self.maxpool = rz.bn1, rz.relu, rz.maxpool
        self.l1, self.l2, self.l3, self.l4 = rz.layer1, rz.layer2, rz.layer3, rz.layer4

    def load_imagenet(self, path):
        sd = torch.load(path, map_location='cpu')
        sd['conv1.weight'] = sd['conv1.weight'].sum(1, keepdim=True)
        mine = self.state_dict(); theirs = {}
        for k, v in sd.items():
            if k == 'conv1.weight':
                k2 = 'c1.weight'
            elif k.startswith('layer'):
                k2 = 'l' + k[5:]
            else:
                k2 = k
            if k2 in mine and mine[k2].shape == v.shape:
                theirs[k2] = v
        self.load_state_dict(theirs, strict=False)
        return len(theirs), len(mine) - len(theirs)

    def forward(self, x):
        h = self.relu(self.bn1(self.c1(x)))
        s0 = self.maxpool(h)
        s1 = self.l1(s0); s2 = self.l2(s1); s3 = self.l3(s2); s4 = self.l4(s3)
        return [h, s1, s2, s3, s4]

class DecBlock(nn.Module):
    def __init__(self, ic, sc, oc):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ic + sc, oc, 3, padding=1), gn(oc), nn.ReLU(inplace=True),
            nn.Conv2d(oc, oc, 3, padding=1), gn(oc), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], 1))

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = ResEnc(1)
        self.d3 = DecBlock(512, 256, 256)
        self.d2 = DecBlock(256, 128, 128)
        self.d1 = DecBlock(128, 64, 64)
        self.d0 = DecBlock(64, 64, 64)
        self.head_s = nn.Conv2d(64, SRC_CLASSES, 1)
        self.head_t = nn.Conv2d(64, TGT_CLASSES, 1)
        self.head_c = nn.Conv2d(64, COARSE, 1)

    def forward(self, x):
        skips = self.enc(x)
        d = self.d3(skips[4], skips[3])
        d = self.d2(d, skips[2])
        d = self.d1(d, skips[1])
        d = self.d0(d, skips[0])
        sz = x.shape[2:]
        up = lambda h: F.interpolate(h, size=sz, mode='bilinear', align_corners=False)
        return up(self.head_s(d)), up(self.head_t(d)), up(self.head_c(d))

# ---------------------------------------------------------------- losses
def ce_dice(logits, y, n_cls):
    v = logits.permute(0, 2, 3, 1).reshape(-1, n_cls)
    t = y.reshape(-1)
    ce = F.cross_entropy(v, t)
    p = F.softmax(v, 1)
    oh = F.one_hot(t, n_cls).float()
    inter = (p * oh).sum(0)
    dice = 1 - ((2 * inter + 1) / (p.sum(0) + oh.sum(0) + 1))[1:].mean()
    return ce + dice

def coarse_from_src(y_s):
    c = torch.zeros_like(y_s)
    c[(y_s == 1) | (y_s == 2)] = 1
    return c

def coarse_from_tgt(y_t):
    return root_mask(y_t).long()

def consistency(logits_fine, logits_coarse, detach=False):
    """KL(marg(head_fine) || head_coarse). With detach=True the fine head's marginal is a
    pure teacher and the term cannot pull it toward an early, badly-trained coarse head;
    detach=False (the M1 behaviour) makes the coupling bidirectional."""
    p_c = F.log_softmax(logits_coarse, 1)
    p_f = F.softmax(logits_fine, 1)
    m_root = sum(p_f[:, k] for k in ROOT_CLASSES)
    marg = torch.stack([1 - m_root, m_root], 1).clamp_min(1e-6)
    return F.kl_div(p_c, marg.detach() if detach else marg, reduction='mean')

def ce_dice_z(logits, y, nc):
    """0 when the domain is ablated out of the batch (--b_dom 0); mean of an empty
    batch is NaN, which would silently poison the whole run."""
    return ce_dice(logits, y, nc) if int(y.shape[0]) else logits.new_zeros(())

def consistency_z(logits_fine, logits_coarse, detach=False):
    return consistency(logits_fine, logits_coarse, detach) if int(logits_fine.shape[0]) \
        else logits_fine.new_zeros(())

def sel_key(args):
    return 'val_coarse' if args.arm in ('coarsemix', 'srcpt_pretrain') else 'val_lat'

def sel_score(args, m):
    """Checkpoint criterion. The coarse metric saturates at 10% labels (0.764 vs 0.755
    for 100%), so it cannot rank checkpoints for the fine heads; arms with a trainable
    target fine head are selected on lateral, falling back to main when the val subset
    happens to contain no lateral pixels."""
    if args.arm in ('coarsemix', 'srcpt_pretrain'):
        return m['val_coarse']
    v = m['val_lat'] if m.get('val_lat') is not None else m.get('val_main')
    return -1.0 if v is None else v

# ---------------------------------------------------------------- train
def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    dev = args.device
    src_recs, _ = load_source_records()
    tgt_train, tgt_val, tgt_test, sp = load_target_records(args.target)
    if args.budget is None:
        args.budget = 1.0
    bset = budget_groups(sp, args.budget, args.budget_seed, getattr(args, 'pool_min', 1),
                         getattr(args, 'n_groups', 0))
    pool = [r for r in tgt_train if r['group'] in bset]
    log = lambda *a: print(f'[{args.run_name}]', *a, flush=True)
    log(f'target={args.target} splits_variant={SPLITS_KEY or "-"} budget frac={args.budget} '
        f'n_groups={args.n_groups} -> {len(bset)} groups / '
        f'{len(pool)} imgs; '
        f'source {len(src_recs)}; val {len(tgt_val)}; test {len(tgt_test)}')

    mixed = args.arm in ('coarsemix', 'hiermix')
    need_src = mixed or args.arm == 'srcpt_pretrain'
    tmb = TARGETS[args.target]['mb']
    need = (len(src_recs) * SRC_MB if need_src else 0) + \
           (0 if args.arm == 'srcpt_pretrain' else (len(pool) + len(tgt_val)) * tmb)
    wait_ram(int(need / 1024) + 8, log)
    src_store = RAMStore(src_recs, 'src') if need_src else None
    tgt_store = None
    if args.arm != 'srcpt_pretrain':
        want = {r['stem'] for r in pool} | {r['stem'] for r in tgt_val}
        tgt_store = RAMStore([r for r in pool if r['stem'] in want] + tgt_val, 'tgt')

    model = Net().to(dev)
    if args.init == 'imagenet':
        wp = f'{D4}/weights/resnet34-b627a593.pth'
        os.makedirs(os.path.dirname(wp), exist_ok=True)
        if not os.path.exists(wp):
            import urllib.request
            log('downloading resnet34 imagenet weights')
            urllib.request.urlretrieve('https://download.pytorch.org/models/resnet34-b627a593.pth', wp)
        nl, nm = model.enc.load_imagenet(wp)
        log(f'imagenet init: loaded {nl}, random {nm}')
    if args.warm:
        ck = torch.load(args.warm, map_location='cpu')
        load_compat(model, ck['model'], log)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: max(0.05, (1 - s / (args.epochs * args.steps)) ** 0.9))
    scaler = torch.amp.GradScaler('cuda')
    rng = random.Random(args.seed * 997 + 5)
    g_s = random.Random(args.seed + 7)
    g_t = random.Random(args.seed + 11)
    src_pool_recs = src_recs
    tgt_pool_recs = pool

    os.makedirs(args.outdir, exist_ok=True)
    json.dump(vars(args), open(f'{args.outdir}/config.json', 'w'), indent=1)
    lfh = open(f'{args.outdir}/log.jsonl', 'a')
    best, t0, tep, last_ep, tprev = -1, time.time(), time.time(), 0, 0.0

    def batch():
        if mixed:
            bs = [sample_patch(src_store, src_pool_recs[int(g_s.random() * len(src_pool_recs))], rng)
                  for _ in range(args.b_dom)]
            bt = [sample_patch(tgt_store, tgt_pool_recs[int(g_t.random() * len(tgt_pool_recs))], rng)
                  for _ in range(args.b_tgt)]
            xs = torch.stack([b[0] for b in bs + bt]).to(dev)
            ys = torch.stack([b[1] for b in bs + bt]).to(dev)
            return xs, ys, True
        if args.arm == 'srcpt_pretrain':
            b = [sample_patch(src_store, src_pool_recs[int(g_s.random() * len(src_pool_recs))], rng)
                 for _ in range(args.b_dom * 2)]
        else:
            b = [sample_patch(tgt_store, tgt_pool_recs[int(g_t.random() * len(tgt_pool_recs))], rng)
                 for _ in range(args.b_tgt)]
        xs = torch.stack([x[0] for x in b]).to(dev)
        ys = torch.stack([x[1] for x in b]).to(dev)
        return xs, ys, False

    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for _ in range(args.steps):
            xs, ys, is_mixed = batch()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                ls, lt, lc = model(xs)
            ls = ls.float(); lt = lt.float(); lc = lc.float()
            if not is_mixed:
                if args.arm == 'srcpt_pretrain':
                    loss = ce_dice(ls, ys, SRC_CLASSES) + ce_dice(lc, coarse_from_src(ys), COARSE)
                else:
                    loss = ce_dice(lt, ys, TGT_CLASSES)
            else:
                y_s, y_t = ys[:args.b_dom], ys[args.b_dom:]
                if args.arm == 'coarsemix':
                    loss = ce_dice_z(lc[:args.b_dom], coarse_from_src(y_s), COARSE) + \
                           ce_dice_z(lc[args.b_dom:], coarse_from_tgt(y_t), COARSE)
                else:  # hiermix
                    loss = (args.lam_s * ce_dice_z(ls[:args.b_dom], y_s, SRC_CLASSES) +
                            args.lam_t * ce_dice_z(lt[args.b_dom:], y_t, TGT_CLASSES) +
                            args.lam_c * (ce_dice_z(lc[:args.b_dom], coarse_from_src(y_s), COARSE) +
                                          ce_dice_z(lc[args.b_dom:], coarse_from_tgt(y_t), COARSE)) +
                            args.lam_h * (consistency_z(ls[:args.b_dom], lc[:args.b_dom], args.hier_detach) +
                                          consistency_z(lt[args.b_dom:], lc[args.b_dom:], args.hier_detach)))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
        if ep % args.val_every == 0 or ep == args.epochs:
            if args.arm == 'srcpt_pretrain':
                m = validate(args, model, [r for r in src_recs if r['part'] == 'val'], src_store, dev)
            else:
                m = validate(args, model, tgt_val, tgt_store, dev)
            el = time.time() - t0
            rec = {'ep': ep, 'loss': round(tot / args.steps, 4), 'sec': round(el),
                   's_per_ep': round((el - tprev) / (ep - last_ep), 1), **m}
            tprev = el; tep = time.time(); last_ep = ep
            log(json.dumps(rec))
            lfh.write(json.dumps(rec) + '\n'); lfh.flush()
            sc = sel_score(args, m)
            if sc > best:
                best = sc
                torch.save({'model': model.state_dict(), 'ep': ep, 'val': m,
                            'args': vars(args)}, f'{args.outdir}/best.pt')
        torch.save({'model': model.state_dict(), 'ep': ep, 'args': vars(args)},
                   f'{args.outdir}/last.pt')
    torch.save({'model': model.state_dict(), 'ep': args.epochs, 'args': vars(args)},
               f'{args.outdir}/final.pt')
    log(f'done best {sel_key(args)}={best:.4f} total={round(time.time()-t0)}s')

# ---------------------------------------------------------------- eval
def dice_n(pred_mask, gt_mask):
    i = float((pred_mask & gt_mask).sum())
    return (2 * i + 1) / (float(pred_mask.sum()) + float(gt_mask.sum()) + 1)

def dz(pred_mask, gt_mask):
    """Dice, or None when the class is absent from GT (729/3526 wheat plants have no
    lateral pixels; scoring those as 1.0 would inflate the hierarchy metric)."""
    return None if int(gt_mask.sum()) == 0 else dice_n(pred_mask, gt_mask)

def mean_none(v):
    v = [x for x in v if x is not None]
    return round(float(np.mean(v)), 4) if v else None

@torch.no_grad()
def predict_full(model, im, dev, store_stats=None, size=S_PLANE, stride=256):
    if im.dtype != np.float32:
        im = im.astype(np.float32)
    H, W = im.shape
    fine = torch.zeros(TGT_CLASSES, H, W)
    coarse = torch.zeros(COARSE, H, W)
    src7 = torch.zeros(SRC_CLASSES, H, W)
    cnt = torch.zeros(1, H, W)
    ys = list(range(0, max(1, H - size + 1), stride))
    if ys and ys[-1] + size < H:
        ys.append(max(0, H - size))
    xs = list(range(0, max(1, W - size + 1), stride))
    if xs and xs[-1] + size < W:
        xs.append(max(0, W - size))
    mu, sd = store_stats if store_stats else (float(im.mean()), float(im.std()) + 1e-6)
    xn = (im - mu) / sd
    model.eval()
    for y in ys:
        for x0 in xs:
            p = xn[y:y + size, x0:x0 + size]
            if p.shape != (size, size):
                q = np.zeros((size, size), dtype=np.float32)
                q[:p.shape[0], :p.shape[1]] = p
                p = q
            t = torch.from_numpy(np.ascontiguousarray(p, dtype=np.float32))[None, None].to(dev)
            with torch.autocast('cuda', dtype=torch.float16):
                l7, l3, l2 = model(t)
            l7 = l7.float(); l3 = l3.float(); l2 = l2.float()
            h, w = l3.shape[2:]
            fine[:, y:y + h, x0:x0 + w] += l3[0].cpu()
            coarse[:, y:y + h, x0:x0 + w] += l2[0].cpu()
            src7[:, y:y + h, x0:x0 + w] += l7[0].cpu()
            cnt[:, y:y + h, x0:x0 + w] += 1
    return fine / cnt.clamp_min(1), coarse / cnt.clamp_min(1), src7 / cnt.clamp_min(1)

@torch.no_grad()
def validate(args, model, val_recs, store, dev):
    nval = getattr(args, 'n_val', 8)
    step = max(1, len(val_recs) // nval)
    ims = val_recs[::step][:nval]
    cd, md, ld = [], [], []
    for r in ims:
        im, mu, sd, lb8 = store.get(r)[:4]
        fine, coarse, src7 = predict_full(model, im, dev, (mu, sd))
        gt = torch.from_numpy(lb8.astype(np.int64))
        if args.arm == 'srcpt_pretrain':
            fg = src7.argmax(0)
        else:
            fg = fine.argmax(0)
        gt_c = root_mask(gt)
        pred_c = (coarse.argmax(0) == 1) if args.arm == 'coarsemix' else root_mask(fg)
        cd.append(dice_n(pred_c, gt_c))
        if args.arm != 'coarsemix':
            md.append(dz(fg == 1, gt == 1))
            ld.append(dz(fg == 2, gt == 2))
    return {'val_coarse': round(float(np.mean(cd)), 4),
            'val_main': mean_none(md), 'val_lat': mean_none(ld)}

NBIN = 64
# Thresholds as histogram bin indices: bin width 1/64 is the resolution the stored
# histograms can support, and the first source-model optimum sits below 0.05, so a
# 0.05-step grid censored the zero-shot tuning.
TIDX = [1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60]
THRS = [round(i / NBIN, 4) for i in TIDX]

def hist_pair(gtf, p):
    """(root-pixel prob histogram, bg-pixel prob histogram) — lets every threshold be
    scored from one inference pass instead of re-running the net per cut-off."""
    e = np.linspace(0, 1, NBIN + 1)
    return [np.histogram(p[gtf], bins=e)[0].tolist(), np.histogram(p[~gtf], bins=e)[0].tolist()]

def thr_dice(hs, thr=THRS):
    a1 = np.array([h[0] for h in hs], float); a0 = np.array([h[1] for h in hs], float)
    tp0 = np.cumsum(a1[:, ::-1], 1)[:, ::-1]; fp0 = np.cumsum(a0[:, ::-1], 1)[:, ::-1]
    tot = a1.sum(1, keepdims=True)
    out = {}
    for t in thr:
        k = min(NBIN, max(0, int(round(t * NBIN))))
        # Dice denominator is |P|+|G| = 2tp+fp+fn, not tp+fp+fn (that's IoU).
        tp, fp, fn = tp0[:, k], fp0[:, k], tot[:, 0] - tp0[:, k]
        out[t] = (2 * tp + 1) / (2 * tp + fp + fn + 1)
    return out

@torch.no_grad()
def sfx(args):
    """Artifact-name suffix so a non-default checkpoint never overwrites the published one."""
    return '' if getattr(args, 'ckpt', 'best') == 'best' else '.' + args.ckpt


def eval_target(args, model, dev, which='test'):
    _, tgt_val, tgt_test, _ = load_target_records(getattr(args, 'target', 'wheat'))
    ims = tgt_test if which == 'test' else tgt_val
    print(f'  eval {which}: target={getattr(args, "target", "wheat")} '
          f'splits_variant={SPLITS_KEY or "-"} n_img={len(ims)} '
          f'n_groups={len({r["group"] for r in ims})}', flush=True)
    if getattr(args, 'limit', 0):
        ims = ims[::max(1, len(ims) // args.limit)][:args.limit]
    store = RAMStore(ims, 'tgt-eval')
    rows = []
    model.eval()
    for i, r in enumerate(ims):
        if i % 50 == 0:
            print(f'  eval {which} {i}/{len(ims)}', flush=True)
        im, mu, sd, lb8 = store.get(r)[:4]
        fine, coarse, src7 = predict_full(model, im, dev, (mu, sd))
        gt = torch.from_numpy(lb8.astype(np.int64))
        # coarsemix and srcpt_pretrain never put head_t in the loss, so head_t keeps its random
        # init (AdamW skips params with no grad) and scoring it would publish noise. The
        # pretrain instead gets its fine prediction from head_s, whose classes 1|2 are the same
        # organs in Arabidopsis and in every target here.
        if args.arm_of_run == 'srcpt_pretrain':
            fg = src7.argmax(0)
        elif args.arm_of_run == 'coarsemix':
            fg = None
        else:
            fg = fine.argmax(0)
        # marginalised fine head, in probability space (logit-space thresholds are invalid)
        p7 = F.softmax(src7, 0)
        pm = (p7[1] + p7[2]).numpy()
        pc = F.softmax(coarse, 0)[1].numpy()
        pred_c = (coarse.argmax(0) == 1) if args.arm_of_run in ('coarsemix', 'srcpt_pretrain') \
            else root_mask(fg)
        gt_fg = root_mask(gt).numpy()
        hs = hist_pair(gt_fg, pm)
        hcs = hist_pair(gt_fg, pc)
        rows.append({'stem': r['stem'], 'group': r['group'],
                     'coarse': round(dice_n(pred_c, root_mask(gt)), 4),
                     'coarse_c': round(float(thr_dice([hcs], [0.5])[0.5][0]), 4),
                     'coarse_s': round(float(thr_dice([hs], [0.5])[0.5][0]), 4),
                     'hs': hs, 'hc': hcs,
                     'main': None if fg is None else dz(fg == 1, gt == 1),
                     'lat': None if fg is None else dz(fg == 2, gt == 2)})
    keys = ['coarse', 'coarse_c', 'coarse_s', 'main', 'lat']
    agg = {k: mean_none([r[k] for r in rows]) for k in keys}
    group_mean = {}
    for st in ['coarse', 'main', 'lat']:
        gm = {}
        for r in rows:
            if r[st] is not None:
                gm.setdefault(r['group'], []).append(r[st])
        vals = np.array([float(np.mean(v)) for v in gm.values()])
        if len(vals) == 0:
            group_mean[st] = {'mean': None, 'n_groups': 0}
            continue
        rg = np.random.default_rng(7)
        # gate.py refuses a group bootstrap below 3 groups; the artefact must not publish an
        # interval that only looks tight (n=1 resamples to a single value → CI of zero width).
        boots = [float(np.mean(rg.choice(vals, len(vals), replace=True)))
                 for _ in range(2000)] if len(vals) >= 3 else []
        ci = None if not boots else \
            [round(np.percentile(boots, 2.5), 4), round(np.percentile(boots, 97.5), 4)]
        group_mean[st] = {'mean': round(float(vals.mean()), 4), 'std': round(float(vals.std()), 4),
                          'n_groups': int(len(vals)), 'boot95': ci}
    curves = {}
    for nm, key in [('marg', 'hs'), ('head_c', 'hc')]:
        cur = thr_dice([r[key] for r in rows])
        gmap = {}
        for r in rows:
            gmap.setdefault(r['group'], []).append(r['stem'])
        idx = {r['stem']: i for i, r in enumerate(rows)}
        curves[nm] = {str(t): round(float(np.mean([np.mean([cur[t][idx[s]] for s in v])
                                                   for v in gmap.values()])), 4) for t in THRS}
    out = {'run': args.run_name, 'which': which, 'ckpt': getattr(args, 'ckpt', 'best'),
           'n_img': len(rows), 'img_mean': agg, 'per_group': group_mean, 'thr_curves': curves}
    json.dump(out, open(f'{args.outdir}/eval_{which}{sfx(args)}.json', 'w'), indent=1)
    json.dump(rows, open(f'{args.outdir}/eval_{which}{sfx(args)}_per_img.json', 'w'))
    print(json.dumps(out, indent=1), flush=True)
    return out

@torch.no_grad()
def eval_src(args, model, dev, n=40):
    src_recs, _ = load_source_records()
    store = RAMStore(src_recs, 'src-eval')
    val = [r for r in src_recs if r['part'] == 'val']
    ims = val[::max(1, len(val) // n)][:n]
    model.eval()
    per = []
    for r in ims:
        im, mu, sd, lb8 = store.get(r)[:4]
        t = torch.from_numpy(((im.astype(np.float32) - mu) / sd))[None, None].to(dev)
        with torch.autocast('cuda', dtype=torch.float16):
            l7, _, _ = model(t)
        pred = l7.float()[0].argmax(0).cpu()
        gt = torch.from_numpy(lb8.astype(np.int64))
        row = {'case': r['case']}
        for k, nm in [(1, 'main'), (2, 'lat'), (3, 'seed'), (4, 'hypo'), (5, 'leaf'), (6, 'petiole')]:
            row[nm] = dz(pred == k, gt == k)
        row['coarse'] = dice_n(root_mask(pred), root_mask(gt))
        # legacy column: the first version scored "any organ vs background", which is a
        # different (easier) task from the head_c root/non-root target it is compared with.
        row['any_org'] = dice_n(pred > 0, gt > 0)
        per.append(row)
    agg = {k: mean_none([p[k] for p in per])
           for k in ['main', 'lat', 'seed', 'hypo', 'leaf', 'petiole', 'coarse', 'any_org']}
    out = {'run': args.run_name, 'ckpt': getattr(args, 'ckpt', 'best'),
           'src_retention_val_fine_dice': agg, 'n': len(per)}
    json.dump(out, open(f'{args.outdir}/eval_source{sfx(args)}.json', 'w'), indent=1)
    print(json.dumps(out, indent=1), flush=True)

# ---------------------------------------------------------------- main
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['scratch', 'genpt', 'srcpt_pretrain',
                    'srcpt_finetune', 'coarsemix', 'hiermix', 'eval', 'eval_src'])
    ap.add_argument('--budget', type=float, default=None)
    ap.add_argument('--pool_min', type=int, default=1)
    ap.add_argument('--n_groups', type=int, default=0)   # exact budget size, overrides frac
    ap.add_argument('--b_dom', type=int, default=4)   # source patches in a mixed batch
    ap.add_argument('--b_tgt', type=int, default=8)   # target patches/step, all arms (label cost)
    ap.add_argument('--budget_seed', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    # Which checkpoint an eval arm loads. Default keeps every published number on best.pt;
    # 'final' writes sidecar files so the checkpoint-selection effect stays measurable.
    ap.add_argument('--ckpt', choices=['best', 'final'], default='best')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--steps', type=int, default=250)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--lam_s', type=float, default=1.0)
    ap.add_argument('--lam_t', type=float, default=1.0)
    ap.add_argument('--lam_c', type=float, default=1.0)
    ap.add_argument('--lam_h', type=float, default=0.5)
    ap.add_argument('--hier_detach', type=int, default=0)   # 1 = one-directional consistency
    ap.add_argument('--init', default='random', choices=['random', 'imagenet'])
    ap.add_argument('--warm', default=None)
    ap.add_argument('--val_every', type=int, default=5)
    ap.add_argument('--n_val', type=int, default=8)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--run', default=None)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--part', default='test')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--target', default='wheat', choices=sorted(TARGETS))
    ap.add_argument('--splits_key', default='', help="rapeseed fold variant: splits_<key>.json")
    args = ap.parse_args()
    set_target(args.target)
    set_splits(args.splits_key)
    if args.arm == 'genpt':
        args.init = 'imagenet'
    if args.smoke:
        args.epochs = 2
        args.val_every = 1
    bt = 'na' if args.budget is None else args.budget
    args.run_name = args.run or f'{args.arm}_b{bt}_s{args.seed}'
    args.outdir = f'{D4}/runs/{args.run_name}'
    if args.arm == 'eval':
        cfg = json.load(open(f'{args.outdir}/config.json'))
        args.arm_of_run = cfg['arm']
        args.target = cfg.get('target', 'wheat')   # head width must match the trained run
        set_target(args.target)
        set_splits(cfg.get('splits_key', ''))
        p = f'{args.outdir}/final.pt' if args.ckpt == 'final' \
            else (f'{args.outdir}/best.pt' if os.path.exists(f'{args.outdir}/best.pt')
                  else f'{args.outdir}/final.pt')
        ck = torch.load(p, map_location=args.device)
        model = Net().to(args.device)
        load_compat(model, ck['model'])
        eval_target(args, model, args.device, args.part)
    elif args.arm == 'eval_src':
        args.arm_of_run = 'srcpt_pretrain'
        cfg = json.load(open(f'{args.outdir}/config.json'))
        args.target = cfg.get('target', 'wheat')
        set_target(args.target)
        set_splits(cfg.get('splits_key', ''))
        # Retention anchor convention: the pretrain arm is scored at final.pt — the same
        # weights the finetune arms warm from. Its best.pt is selected by a training-time
        # val_coarse expression from older code that we cannot reproduce (log 0.459 vs
        # 0.759 recomputed with every head), so best.pt here would be an arbitrary epoch.
        # Target arms keep best.pt: their selection (val_lat) is reproducible and is the
        # same checkpoint every published target metric uses.
        p = f'{args.outdir}/final.pt' if cfg['arm'] == 'srcpt_pretrain' or args.ckpt == 'final' \
            else (f'{args.outdir}/best.pt' if os.path.exists(f'{args.outdir}/best.pt')
                  else f'{args.outdir}/final.pt')
        ck = torch.load(p, map_location=args.device)
        model = Net().to(args.device)
        load_compat(model, ck['model'])
        eval_src(args, model, args.device, args.limit or 40)
    else:
        args.arm_of_run = args.arm
        train(args)
