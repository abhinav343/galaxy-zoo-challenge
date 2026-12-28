"""Galaxy Zoo - The Galaxy Challenge: predict how volunteers classified a galaxy, from its image.

37 outputs, scored by RMSE. The outputs follow the Galaxy Zoo question tree, so the network predicts
an answer distribution for each question and multiplies it by the probability of reaching that question.

Trained from scratch: the contest rules forbid outside data, so no ImageNet weights are used.

One file, three roles:
  parent  : unpack the data, check it, start one training process per GPU, blend the results
  worker  : train one model on one GPU, then predict hold-out and test images
  selftest: checks that need no real data
"""
import argparse, glob, io, json, math, os, subprocess, sys, time, zipfile
import numpy as np

# ---- run settings (build.py replaces this line) ----
RUN = {"name": "smoke", "synthetic": True, "jobs": []}

SLUG = "galaxy-zoo-the-galaxy-challenge"
WORK = "/kaggle/working"
TMP = "/kaggle/tmp/gz"
SEED = 2014
VAL_FRACTION = 0.10

# question -> (first column, number of answers, column of the answer that leads to it; None = always asked)
QUESTIONS = [
    (0, 3, None),   # 1  smooth / features / star
    (3, 2, 1),      # 2  edge-on?           after 1.2
    (5, 2, 4),      # 3  bar?               after 2.2
    (7, 2, 4),      # 4  spiral?            after 2.2
    (9, 4, 4),      # 5  bulge size         after 2.2
    (13, 2, None),  # 6  anything odd?      always asked
    (15, 3, 0),     # 7  how round?         after 1.1
    (18, 7, 13),    # 8  which odd feature? after 6.1
    (25, 3, 3),     # 9  edge-on bulge      after 2.1
    (28, 3, 7),     # 10 arm tightness      after 4.1
    (31, 6, 7),     # 11 number of arms     after 4.1
]
N_OUT = 37


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rmse(p, y):
    return float(np.sqrt(np.mean((np.asarray(p, np.float64) - np.asarray(y, np.float64)) ** 2)))


# ------------------------------------------------------------------ data
def make_synthetic(root, n_train=160, n_test=48):
    """Small fake contest folder with the real file layout, for testing the code only."""
    from PIL import Image
    rng = np.random.default_rng(0)
    os.makedirs(root, exist_ok=True)
    yy, xx = np.mgrid[:424, :424] - 211.5
    cols = ["Class%d.%d" % (q + 1, k + 1) for q, (_, n, _) in enumerate(QUESTIONS) for k in range(n)]

    def image(axis_ratio, size):
        t = rng.uniform(0, np.pi)
        u, v = xx * np.cos(t) + yy * np.sin(t), -xx * np.sin(t) + yy * np.cos(t)
        r = np.sqrt(u ** 2 + (v / axis_ratio) ** 2) / size
        im = 220 * np.exp(-r)[..., None] * np.array([1, .85, .7]) + rng.normal(8, 4, (424, 424, 3))
        b = io.BytesIO()
        Image.fromarray(im.clip(0, 255).astype(np.uint8)).save(b, "JPEG", quality=90)
        return b.getvalue()

    def labels(q):
        y = np.zeros(N_OUT)
        for c, n, parent in QUESTIONS:
            p = np.full(n, 0.1 / (n - 1)) if n > 1 else np.ones(1)
            p[0 if q > .5 else n - 1] = 0.9
            y[c:c + n] = p * (1.0 if parent is None else y[parent])
        return y

    rows = []
    with zipfile.ZipFile(f"{root}/images_training_rev1.zip", "w") as z:
        for i in range(n_train):
            q = rng.uniform(.15, 1)
            z.writestr(f"images_training_rev1/{100000 + i}.jpg", image(q, 30))
            rows.append([100000 + i, *labels(q)])
    with zipfile.ZipFile(f"{root}/images_test_rev1.zip", "w") as z:
        for i in range(n_test):
            z.writestr(f"images_test_rev1/{200000 + i}.jpg", image(rng.uniform(.15, 1), 30))
    body = "GalaxyID," + ",".join(cols) + "\n" + "\n".join(
        ",".join([str(r[0])] + ["%.6f" % v for v in r[1:]]) for r in rows)
    with zipfile.ZipFile(f"{root}/training_solutions_rev1.zip", "w") as z:
        z.writestr("training_solutions_rev1.csv", body)


def prepare(src):
    """Unpack once to local disk; return ids and labels. Works with zipped or already unpacked files."""
    import pandas as pd
    os.makedirs(TMP, exist_ok=True)

    def folder(stem):
        plain = [d for d in glob.glob(f"{src}/**/{stem}", recursive=True) if os.path.isdir(d)]
        jpgs = [d for p in plain for d in [p, f"{p}/{stem}"] if glob.glob(f"{d}/*.jpg")]
        if jpgs:
            return jpgs[0]
        z = glob.glob(f"{src}/**/{stem}.zip", recursive=True)[0]
        with zipfile.ZipFile(z) as f:
            f.extractall(f"{TMP}/{stem}")
        hits = glob.glob(f"{TMP}/{stem}/**/*.jpg", recursive=True)
        return os.path.dirname(hits[0])

    sol = [f for f in glob.glob(f"{src}/**/training_solutions_rev1*", recursive=True) if os.path.isfile(f)][0]
    df = pd.read_csv(sol).sort_values("GalaxyID").reset_index(drop=True)
    tr_dir, te_dir = folder("images_training_rev1"), folder("images_test_rev1")
    te_ids = np.array(sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f"{te_dir}/*.jpg")))
    y = df.iloc[:, 1:].to_numpy(np.float32)
    ids = df["GalaxyID"].to_numpy()
    missing = [i for i in ids if not os.path.exists(f"{tr_dir}/{i}.jpg")]
    assert not missing, f"{len(missing)} training images missing"
    assert y.shape[1] == N_OUT and not set(ids) & set(te_ids)
    order = np.random.default_rng(SEED).permutation(len(ids))
    n_val = int(round(len(ids) * VAL_FRACTION))
    val = np.zeros(len(ids), bool)
    val[order[:n_val]] = True
    np.savez(f"{TMP}/meta.npz", ids=ids, y=y, val=val, te_ids=te_ids,
             tr_dir=tr_dir, te_dir=te_dir, columns=np.array(df.columns[1:], dtype=str))
    # does the real data follow the question tree the output layer is built on?
    for q, (c, n, parent) in enumerate(QUESTIONS):
        want = np.ones(len(y)) if parent is None else y[:, parent]
        gap = np.abs(y[:, c:c + n].sum(1) - want)
        log(f"tree check Q{q + 1}: mean gap {gap.mean():.6f}, max {gap.max():.6f}")
        assert gap.mean() < 0.01, f"question {q + 1} does not follow the assumed tree"
    log(f"train {int((~val).sum())}, hold-out {n_val}, test {len(te_ids)}; "
        f"predicting the training mean scores {rmse(np.broadcast_to(y[~val].mean(0), y[val].shape), y[val]):.5f}")


CROP = 320
PACKED = CROP * CROP * 3 // 2


def decode(path):
    """Centre crop at native resolution, uint8, 3 x CROP x CROP."""
    from torchvision.io import read_file, decode_jpeg, ImageReadMode
    im = decode_jpeg(read_file(path), mode=ImageReadMode.RGB)
    o = (im.shape[-1] - CROP) // 2
    return im[:, o:o + CROP, o:o + CROP]


def pack(rgb):
    """uint8 RGB -> brightness at full and colour at half resolution, as inside a JPEG. Half the memory."""
    import torch
    import torch.nn.functional as F
    r, g, b = rgb.float()
    y = 0.299 * r + 0.587 * g + 0.114 * b
    c = torch.stack([128 + 0.564 * (b - y), 128 + 0.713 * (r - y)])
    c = F.avg_pool2d(c[None], 2)[0]
    return torch.cat([y.flatten(), c.flatten()]).round().clamp(0, 255).byte()


def unpack(p):
    """Batch of packed images -> float RGB in 0..1. Runs on the GPU."""
    import torch
    import torch.nn.functional as F
    p = p.float()
    y = p[:, :CROP * CROP].view(-1, CROP, CROP)
    c = p[:, CROP * CROP:].view(-1, 2, CROP // 2, CROP // 2) - 128
    cb, cr = F.interpolate(c, scale_factor=2, mode="bilinear", align_corners=False).unbind(1)
    r, b = y + cr / 0.713, y + cb / 0.564
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return torch.stack([r, g, b], 1).clamp(0, 255) / 255


class Images:
    """Rows of the packed cache with their targets. All augmentation happens later on the GPU."""

    def __init__(self, rows, y):
        self.rows, self.y, self.pixels = rows, y, None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch
        if self.pixels is None:
            self.pixels = np.load(f"{TMP}/pixels.npy", mmap_mode="r")
        return torch.from_numpy(np.array(self.pixels[self.rows[i]])), torch.from_numpy(self.y[i])


class EpochSampler:
    """Every labelled image once per epoch, plus a fresh random share of the pseudo-labelled ones."""

    def __init__(self, n_real, n_pseudo, share, seed):
        self.n_real, self.n_pseudo, self.take = n_real, n_pseudo, int(n_pseudo * share)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n_real + self.take

    def __iter__(self):
        extra = self.n_real + self.rng.choice(self.n_pseudo, self.take, replace=False) if self.take else []
        order = np.concatenate([np.arange(self.n_real), extra]).astype(np.int64)
        self.rng.shuffle(order)
        return iter(order.tolist())


def fill_cache(args):
    import torch
    torch.set_num_threads(1)
    paths, start = args
    pixels = np.load(f"{TMP}/pixels.npy", mmap_mode="r+")
    for k, path in enumerate(paths):
        pixels[start + k] = pack(decode(path)).numpy()


def build_cache():
    """Decode every image once (training first, then test), so that training only copies memory."""
    from multiprocessing import get_context
    m = np.load(f"{TMP}/meta.npz", allow_pickle=False)
    t = time.time()
    paths = [f"{m['tr_dir']}/{i}.jpg" for i in m["ids"]] + [f"{m['te_dir']}/{i}.jpg" for i in m["te_ids"]]
    np.lib.format.open_memmap(f"{TMP}/pixels.npy", "w+", np.uint8, (len(paths), PACKED))
    parts = [(paths[a:a + 1000], a) for a in range(0, len(paths), 1000)]
    with get_context("spawn").Pool(os.cpu_count()) as pool:
        pool.map(fill_cache, parts, chunksize=1)
    import torch
    pixels = np.load(f"{TMP}/pixels.npy", mmap_mode="r")
    pick = np.linspace(0, len(paths) - 1, 24).astype(int)
    a = torch.stack([decode(paths[i]) for i in pick]).float()
    b = unpack(torch.from_numpy(np.stack([pixels[i] for i in pick]))) * 255
    gap = (a - b).abs().mean().item()
    log(f"cached {len(paths)} images in {time.time() - t:.0f} s; mean difference from the JPEGs {gap:.2f} of 255")
    assert gap < 2


# ------------------------------------------------------------------ model
def tree_probabilities(logits):
    """37 logits -> 37 probabilities that obey the question tree exactly."""
    import torch
    logits = logits.float()
    out = [None] * N_OUT
    done = {}
    pending = list(QUESTIONS)
    while pending:
        c, n, parent = pending.pop(0)
        if parent is not None and parent not in done:
            pending.append((c, n, parent))
            continue
        p = torch.softmax(logits[:, c:c + n], 1)
        if parent is not None:
            p = p * done[parent][:, None]
        for k in range(n):
            done[c + k] = out[c + k] = p[:, k]
    return torch.stack(out, 1)


def views(x, size, fov, angle, flip, zoom, shift, over=2):
    """Rotate, flip, zoom and shift a batch in ONE resampling step, straight from native pixels.
    Drawn at `over` times the final size and then averaged down, so fine detail does not alias."""
    import torch
    import torch.nn.functional as F
    s = fov / x.shape[-1] * zoom
    cos, sin = torch.cos(angle) * s, torch.sin(angle) * s
    theta = torch.stack([torch.stack([cos * flip, -sin, shift[:, 0]], 1),
                         torch.stack([sin * flip, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, (len(x), 3, size * over, size * over), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return F.avg_pool2d(x, over) if over > 1 else x


def normalise(x):
    import torch
    m = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    s = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def augment(x, cfg):
    import torch
    n, dev = len(x), x.device
    u = lambda *shape: torch.rand(*shape, device=dev) * 2 - 1
    x = views(x, cfg["size"], cfg["fov"], angle=u(n) * math.pi, flip=torch.sign(u(n) + 1e-9),
              zoom=torch.exp(u(n) * math.log(1.25)), shift=u(n, 2) * 0.03)
    gain = (1 + 0.15 * u(n, 1, 1, 1)) * (1 + 0.05 * u(n, 3, 1, 1))
    return normalise((x * gain).clamp(0, 1))


def predict(model, loader, cfg, dev, n_views, amp=None):
    """Average over evenly spaced rotations, alternately mirrored, at three zooms.

    A few images can push a layer past the largest 16-bit number (65,504). Those batches are redone in 32 bits."""
    import torch
    model.eval()
    out, redone = [], 0
    amp = dev.type == "cuda" if amp is None else amp
    with torch.inference_mode():
        for x, _ in loader:
            x = unpack(x.to(dev, non_blocking=True))
            total, one = 0, torch.ones(len(x), device=dev)
            for v in range(n_views):
                z = [1.0, 0.92, 1.08][v % 3] if n_views > 1 else 1.0
                w = normalise(views(x, cfg["size"], cfg["fov"], one * (2 * math.pi * v / n_views),
                                    one * (-1 if v % 2 else 1), one * z, torch.zeros(len(x), 2, device=dev)))
                w = w.to(memory_format=torch.channels_last)
                with torch.autocast(dev.type, torch.float16, enabled=amp):
                    logits = model(w)
                if amp and not torch.isfinite(logits).all():
                    redone += 1
                    logits = model(w)
                total = total + tree_probabilities(logits)
            out.append((total / n_views).cpu().numpy())
    if redone:
        log(cfg.get("tag", ""), f"{redone} batches redone in 32 bits")
    out = np.concatenate(out)
    assert np.isfinite(out).all(), "predictions are not finite"
    return out


def parameter_groups(model, wd):
    """No weight decay on biases and norms."""
    ps = [p for p in model.parameters() if p.requires_grad]
    return [dict(params=[p for p in ps if p.ndim > 1], weight_decay=wd),
            dict(params=[p for p in ps if p.ndim <= 1], weight_decay=0.0)]


# ------------------------------------------------------------------ worker
def worker(cfg):
    import torch, timm
    from torch.utils.data import DataLoader
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    m = np.load(f"{TMP}/meta.npz", allow_pickle=False)
    y, val, n_test = m["y"], m["val"], len(m["te_ids"])
    tr = np.flatnonzero(~val)
    if cfg.get("limit"):
        tr = tr[:cfg["limit"]]
    rows, targets, n_pseudo = tr, y[tr], 0
    if cfg.get("pseudo"):
        guess = np.load(sorted(glob.glob("/kaggle/input/**/blend_test.npy", recursive=True))[0]).astype(np.float32)
        assert guess.shape == (n_test, N_OUT)
        rows, targets, n_pseudo = np.concatenate([tr, len(y) + np.arange(n_test)]), np.concatenate([y[tr], guess]), n_test
    kw = dict(num_workers=cfg["workers"], pin_memory=dev.type == "cuda")
    train = DataLoader(Images(rows, targets), cfg["batch"], drop_last=True, persistent_workers=cfg["workers"] > 0,
                       sampler=EpochSampler(len(tr), n_pseudo, cfg.get("pseudo", 0), cfg["seed"]), **kw)
    hold = DataLoader(Images(np.flatnonzero(val), y[val]), cfg["batch"] * 2, **kw)

    model = timm.create_model(cfg["model"], pretrained=False, num_classes=N_OUT,
                              drop_rate=cfg["dropout"], drop_path_rate=cfg["drop_path"])
    model = model.to(dev, memory_format=torch.channels_last)
    ema = timm.utils.ModelEmaV3(model, decay=cfg["ema"], use_warmup=True)
    opt = torch.optim.AdamW(parameter_groups(model, cfg["wd"]), lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    epochs = cfg["epochs"]
    warm = max(1, int(cfg["warmup"] * len(train)))
    log(cfg["tag"], cfg["model"], f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters,",
        f"{len(train.sampler)} images per epoch ({n_pseudo and len(train.sampler) - len(tr)} pseudo), {dev}")

    step, epoch, history, mark, skipped = 0, 0, [], None, 0
    while epoch < epochs:
        model.train()
        t, seen = time.time(), 0
        total = torch.zeros((), device=dev)
        for x, target in train:
            if cfg.get("minutes") and step in (100, 400):
                # Fit the length to the time allowed. Happens during warm-up, before the schedule needs it.
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                if step == 100:
                    mark = time.time()
                else:
                    per_epoch = (time.time() - mark) / 300 * len(train) + 15
                    epochs = int((cfg["minutes"] * 60 - (time.time() - t0) - cfg["reserve"] * 60) / per_epoch)
                    log(cfg["tag"], f"{300 * cfg['batch'] / (time.time() - mark):.0f} img/s, so {epochs} epochs")
                    assert epochs >= 15, "too slow for the time allowed"
            steps = epochs * len(train)
            f = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * max(f, 0.001)
            x = unpack(x.to(dev, non_blocking=True))
            target = target.to(dev, non_blocking=True)
            x = augment(x, cfg).to(memory_format=torch.channels_last)
            with torch.autocast(dev.type, torch.float16, enabled=dev.type == "cuda"):
                logits = model(x)
            mse = (tree_probabilities(logits) - target).square().mean()
            step += 1
            if step == cfg.get("overflow_at"):  # rehearsal of the branch below
                mse = mse * float("nan")
                for b in model.buffers():
                    b.copy_(b * float("nan") if b.is_floating_point() else b)
            if not torch.isfinite(mse):
                # 16-bit overflow: drop the batch and undo what it did to the running batch-norm statistics
                skipped += 1
                assert skipped <= 20 + step // 200, "too many overflowing batches"
                for b, e in zip(model.buffers(), ema.module.buffers()):
                    b.copy_(e)
                continue
            scaler.scale(mse * 100).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            ema.update(model, step=step)
            total += mse.detach()
            seen += len(x)
        train_rmse = math.sqrt(total.item() / len(train))
        assert math.isfinite(train_rmse), "training diverged"
        speed = seen / (time.time() - t)
        score = rmse(predict(ema.module, hold, cfg, dev, 1), y[val])
        epoch += 1
        history.append(dict(epoch=epoch, train=train_rmse, holdout=score, images_per_s=speed))
        log(cfg["tag"], f"epoch {epoch}/{epochs} train {train_rmse:.5f} hold-out {score:.5f} "
            f"{speed:.0f} img/s, {(time.time() - t0) / 60:.0f} min" + (f", {skipped} batches skipped" if skipped else ""))
        assert not (epoch == 8 and score > cfg.get("stop_above", 1)), "not learning, stopped to save GPU time"
        torch.save(ema.module.state_dict(), f"{WORK}/{cfg['tag']}.pt")
        json.dump(dict(cfg=cfg, history=history), open(f"{WORK}/{cfg['tag']}.json", "w"), indent=1)

    # The last epoch is always used, so the hold-out score is not flattered by picking the best epoch.
    p_val = predict(ema.module, hold, cfg, dev, cfg["views"])
    log(cfg["tag"], f"hold-out with {cfg['views']} views: {rmse(p_val, y[val]):.5f}")
    np.save(f"{WORK}/{cfg['tag']}_val.npy", p_val.astype(np.float32))
    if cfg["test"]:
        test = DataLoader(Images(len(y) + np.arange(n_test), np.zeros((n_test, N_OUT), np.float32)), cfg["batch"] * 2, **kw)
        np.save(f"{WORK}/{cfg['tag']}_test.npy", predict(ema.module, test, cfg, dev, cfg["views"]).astype(np.float32))
    log(cfg["tag"], f"finished in {(time.time() - t0) / 60:.1f} min")


# ------------------------------------------------------------------ blend
def blend_weights(preds, y):
    """Non-negative weights that sum to one, minimising squared error."""
    from scipy.optimize import minimize
    P = np.stack([p.ravel() for p in preds]).astype(np.float64)
    t = y.ravel().astype(np.float64)
    G, b = P @ P.T / t.size, P @ t / t.size
    k = len(preds)
    r = minimize(lambda w: w @ G @ w - 2 * w @ b, np.full(k, 1 / k), jac=lambda w: 2 * (G @ w - b), method="SLSQP",
                 bounds=[(0, 1)] * k, constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                 options={"ftol": 1e-14, "maxiter": 500})
    return r.x / r.x.sum()


def cross_fitted(preds, y, folds=5):
    """Blend score where each part of the hold-out is scored with weights fitted on the other parts."""
    part = np.random.default_rng(1).integers(0, folds, len(y))
    out = np.zeros_like(y, dtype=np.float64)
    for f in range(folds):
        w = blend_weights([p[part != f] for p in preds], y[part != f])
        out[part == f] = sum(a * p[part == f] for a, p in zip(w, preds))
    return rmse(out, y)


def blend(tags, folders):
    m = np.load(f"{TMP}/meta.npz", allow_pickle=False)
    y = m["y"][m["val"]]
    find = lambda name: next(f"{d}/{name}" for d in folders if os.path.exists(f"{d}/{name}"))
    pv = [np.load(find(f"{t}_val.npy")) for t in tags]
    for t, p in zip(tags, pv):
        log(f"  {t}: hold-out {rmse(p, y):.5f}")
    w = blend_weights(pv, y)
    log("weights", dict(zip(tags, w.round(3).tolist())))
    log(f"equal average {rmse(np.mean(pv, 0), y):.5f}; weighted, cross-fitted {cross_fitted(pv, y):.5f}")
    pt = sum(a * np.load(find(f"{t}_test.npy")).astype(np.float64) for a, t in zip(w, tags))
    te = m["te_ids"]
    np.save(f"{WORK}/blend_test.npy", pt.astype(np.float32))
    np.save(f"{WORK}/blend_val.npy", sum(a * p for a, p in zip(w, pv)).astype(np.float32))
    assert pt.shape == (len(te), N_OUT) and np.isfinite(pt).all() and pt.min() >= 0 and pt.max() <= 1 + 1e-6
    import pandas as pd
    sub = pd.DataFrame(pt, columns=[str(c) for c in m["columns"]])
    sub.insert(0, "GalaxyID", te)
    sub.to_csv(f"{WORK}/submission.csv", index=False, float_format="%.6f")
    log("submission.csv", sub.shape)


# ------------------------------------------------------------------ checks without real data
def selftest():
    import torch
    torch.manual_seed(0)
    logits = torch.randn(64, N_OUT, dtype=torch.float32, requires_grad=True)
    p = tree_probabilities(logits)
    assert sorted(c + k for c, n, _ in QUESTIONS for k in range(n)) == list(range(N_OUT))
    for c, n, parent in QUESTIONS:
        want = torch.ones(64) if parent is None else p[:, parent]
        assert torch.allclose(p[:, c:c + n].sum(1), want, atol=1e-5)
    p.square().sum().backward()
    assert torch.isfinite(logits.grad).all() and (logits.grad.abs().sum(0) > 0).all()

    # geometry: no change = plain centre crop; a quarter turn = rot90; flip = mirror
    x = torch.rand(2, 3, 64, 64)
    one, zero = torch.ones(2), torch.zeros(2, 2)
    plain = views(x, 32, 32, one * 0, one, one, zero, over=1)
    assert torch.allclose(plain, x[:, :, 16:48, 16:48], atol=1e-4)
    quarter = views(x, 32, 32, one * math.pi / 2, one, one, zero, over=1)
    assert min((quarter - torch.rot90(plain, k, (2, 3))).abs().max().item() for k in (1, 3)) < 1e-4
    assert torch.allclose(views(x, 32, 32, one * 0, -one, one, zero, over=1), plain.flip(3), atol=1e-4)

    # packed images: a smooth picture survives the round trip; the sampler covers what it should
    g = torch.arange(CROP).float() / CROP
    smooth = torch.stack([g[None].expand(CROP, CROP), g[:, None].expand(CROP, CROP), g[None] * g[:, None]]) * 255
    assert (unpack(pack(smooth.byte())[None])[0] * 255 - smooth.byte()).abs().max() < 6
    picks = list(EpochSampler(50, 100, 0.3, 0))
    assert len(picks) == 80 == len(set(picks)) and set(range(50)) <= set(picks) and max(picks) < 150

    # prediction: a network that only works in 32 bits must be noticed and redone
    class Big(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = torch.nn.Linear(3, N_OUT), torch.nn.Linear(N_OUT, N_OUT)
            torch.nn.init.constant_(self.a.weight, 1e5)

        def forward(self, x):
            return self.b(self.a(x.mean((2, 3))) * 1e-5)
    big, cpu = Big().eval(), torch.device("cpu")
    batch = [(torch.full((2, PACKED), 200, dtype=torch.uint8), None)]
    with torch.autocast("cpu", torch.float16):
        assert not torch.isfinite(big(torch.ones(2, 3, 8, 8))).all()
    c = dict(size=32, fov=240)
    assert np.allclose(predict(big, batch, c, cpu, 2, amp=True), predict(big, batch, c, cpu, 2, amp=False), atol=1e-5)

    # blend: must recover known weights and never lose to its best member
    rng = np.random.default_rng(0)
    a, b, c = (rng.random((400, N_OUT)) for _ in range(3))
    y = 0.7 * a + 0.3 * b
    w = blend_weights([a, b, c], y)
    assert np.allclose(w, [.7, .3, 0], atol=1e-3), w
    log("selftest passed")


def probe():
    """Reading speed on this machine, and a picture of what the network is shown."""
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader
    m = np.load(f"{TMP}/meta.npz", allow_pickle=False)
    n_all = len(m["ids"])
    data = Images(np.arange(n_all), m["y"])
    os.system("df -h /kaggle/tmp | tail -1; free -g | head -2")
    for w in (2, 4):
        t, n = time.time(), 0
        for x, _ in DataLoader(data, 128, shuffle=True, num_workers=w):
            n += len(x)
            if n > 20000:
                break
        log(f"reading with {w} workers: {n / (time.time() - t):.0f} images/s")
    x = unpack(torch.stack([data[i][0] for i in range(8)]))
    cfg = dict(size=160, fov=240)
    o, z = torch.ones(8), torch.zeros(8, 2)
    rows = [normalise(views(x, 160, 240, o * 0, o, o, z)), augment(x, cfg), augment(x, cfg)]
    grid = torch.cat([torch.cat(list(r), 2) for r in rows], 1)
    grid = grid * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1) + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    Image.fromarray((grid.clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()).save(f"{WORK}/what_the_network_sees.png")


# ------------------------------------------------------------------ repair
def rescue(tag, tags, n_check=100):
    """Redo the rows that overflowed in 16 bits, in 32 bits on the CPU, and check that overflow was the reason."""
    import torch, timm, shutil
    m = np.load(f"{TMP}/meta.npz", allow_pickle=False)
    src = os.path.dirname(glob.glob(f"/kaggle/input/**/{tag}.pt", recursive=True)[0])
    cfg = json.load(open(f"{src}/{tag}.json"))["cfg"]
    model = timm.create_model(cfg["model"], pretrained=False, num_classes=N_OUT)
    model.load_state_dict(torch.load(f"{src}/{tag}.pt", map_location="cpu", weights_only=True))
    model.eval()
    peak = {}

    def hook(name):
        def f(_, __, out):
            top = out.detach().abs().flatten(1).amax(1)
            peak[name] = torch.maximum(peak[name], top) if name in peak else top
        return f
    for name, mod in model.named_modules():
        if name and not list(mod.children()):
            mod.register_forward_hook(hook(name))
    y, dev = m["y"][m["val"]], torch.device("cpu")
    paths = dict(val=[f"{m['tr_dir']}/{i}.jpg" for i in m["ids"][m["val"]]], test=[f"{m['te_dir']}/{i}.jpg" for i in m["te_ids"]])
    for part, files in paths.items():
        p = np.load(f"{src}/{tag}_{part}.npy")
        bad = np.flatnonzero(~np.isfinite(p).all(1))
        good = np.random.default_rng(3).choice(np.flatnonzero(np.isfinite(p).all(1)), n_check, replace=False)
        tops, new = {}, {}
        for kind, rows in dict(bad=bad, good=good).items():
            got, high = [], []
            for a in range(0, len(rows), 32):
                peak.clear()
                x = torch.stack([pack(decode(files[i])) for i in rows[a:a + 32]])
                got.append(predict(model, [(x, None)], cfg, dev, cfg["views"], amp=False))
                high.append(torch.stack(list(peak.values())).amax(0))
                if a == 0:
                    worst = sorted(((v.max().item(), k) for k, v in peak.items()), reverse=True)[:3]
                    log(f"  {part} {kind}: largest outputs at", worst)
            new[kind], tops[kind] = np.concatenate(got), torch.cat(high).numpy()
        gap = np.abs(new["good"] - p[good])
        log(f"{part}: {len(bad)} bad rows. Largest value inside the network, bad rows: min {tops['bad'].min():.0f}, "
            f"median {np.median(tops['bad']):.0f}; good rows: median {np.median(tops['good']):.0f}, max {tops['good'].max():.0f}")
        log(f"{part}: bad rows past 65504: {(tops['bad'] > 65504).mean():.1%}, good rows: {(tops['good'] > 65504).mean():.1%}; "
            f"32-bit against saved 16-bit on good rows: mean gap {gap.mean():.6f}, max {gap.max():.6f}")
        assert gap.max() < 0.02, "the reload does not reproduce the saved predictions"
        if part == "val":
            log(f"val: error on the repaired rows {rmse(new['bad'], y[bad]):.5f}")
        p[bad] = new["bad"]
        np.save(f"{WORK}/{tag}_{part}.npy", p)
        for t in tags:
            if t != tag:
                shutil.copy(f"{src}/{t}_{part}.npy", WORK)
    blend(tags, [WORK])


# ------------------------------------------------------------------ parent
def parent():
    t0 = time.time()
    import torch
    log("run", RUN["name"], "torch", torch.__version__, "GPUs", torch.cuda.device_count(), "CPUs", os.cpu_count())
    selftest()
    if RUN.get("synthetic"):
        src = "/kaggle/tmp/fake"
        make_synthetic(src)
    else:
        src = next(d for d in [f"/kaggle/input/competitions/{SLUG}", f"/kaggle/input/{SLUG}"] if os.path.isdir(d))
    prepare(src)
    if RUN.get("rescue"):
        return rescue(RUN["rescue"], RUN["earlier"])
    build_cache()
    log(f"data ready after {time.time() - t0:.0f} s")
    if RUN.get("probe"):
        probe()
    script = f"{WORK}/gz_run.py"
    open(script, "w").write(open(os.path.abspath(__file__)).read())
    queue = list(RUN["jobs"])
    slots = max(1, torch.cuda.device_count())
    running, failed = {}, []
    while queue or running:
        for g in range(slots):
            if g not in running and queue:
                cfg = queue.pop(0)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS="1")
                running[g] = (cfg, subprocess.Popen([sys.executable, script, "--worker", json.dumps(cfg)], env=env))
        for g, (cfg, proc) in list(running.items()):
            if proc.poll() is not None:
                del running[g]
                if proc.returncode:
                    failed.append(cfg["tag"])
                    log("FAILED", cfg["tag"], "exit code", proc.returncode)
        time.sleep(1)
    tags = [c["tag"] for c in RUN["jobs"] if c["test"] and c["tag"] not in failed] + RUN.get("earlier", [])
    if tags:
        blend(tags, [WORK] + sorted({os.path.dirname(f) for f in glob.glob("/kaggle/input/**/*_val.npy", recursive=True)}))
    log(f"total {(time.time() - t0) / 60:.1f} min")
    if failed:
        sys.exit(f"failed jobs: {failed}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    args, _ = ap.parse_known_args()
    worker(json.loads(args.worker)) if args.worker else parent()
