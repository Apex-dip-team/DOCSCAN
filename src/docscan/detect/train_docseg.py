"""
docscan.detect.train_docseg -- train the learned document maps (detect/docseg.py).

    python -m docscan.detect.train_docseg --train data/synth/train [--train data/synth/train_extra] \
        --val data/synth/val [--epochs 20] [--out models/docseg.pt] \
        [--real data/raw/doccorner --real-per-epoch 8000]

--real mixes real photos (DocCornerDataset, see data/doccorner.py) into every epoch: a fresh random
subset of --real-per-epoch photos each time, MIDV-500 photos left out (they are our real test set).
Real val photos (--real-val photos, same exclusion) are scored too, and the kept epoch is the one
with the best synthetic + real score.

Scenes and their targets are cached once at CACHE_SIDE (long side) in data/cache/, then every
epoch draws random crops (close-up framing), flips, quarter turns and photometric jitter (colour,
gamma, blur, noise) so the network does not learn the generator's exact look.
Loss: BCE on both channels (border positives up-weighted) + soft Dice on the border.
Reports interior IoU and border F1 (2 px tolerance) on val after every epoch; keeps the best epoch.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from ..config import load_config, resolve_path
from ..data.doccorner import ALWAYS_EXCLUDED, load_split, render_targets_quad
from ..data.annotations import list_annotations, load_annotation
from ..io_utils import read_image
from .docseg import MODEL_VERSION, _build_net, input_size, render_targets, to_tensor

log = logging.getLogger("docscan.detect.train_docseg")

CACHE_SIDE = 512


def _load_split(root: Path, cache_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """(images (N,h,w,3) uint8, targets (N,h,w,2) uint8) at CACHE_SIDE, landscape 4:3 frames.
    Scenes of another shape are letterboxed (all synthetic scenes are 1600 x 1200)."""
    files = list_annotations(root)
    key = hashlib.sha1(f"{root.resolve()}:{len(files)}:{CACHE_SIDE}:v1".encode()).hexdigest()[:12]
    cache = cache_dir / f"docseg_{root.name}_{key}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["x"], z["y"]
    w, h = CACHE_SIDE, CACHE_SIDE * 3 // 4
    xs = np.zeros((len(files), h, w, 3), np.uint8)
    ys = np.zeros((len(files), h, w, 2), np.uint8)
    t = time.time()
    for i, f in enumerate(files):
        ann = load_annotation(f)
        img = read_image(ann.image_path)
        xs[i] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        inter, border = render_targets(ann, w, h)
        ys[i, ..., 0], ys[i, ..., 1] = inter, border
        if i % 500 == 0:
            log.info("%s: cached %d/%d (%.0fs)", root.name, i, len(files), time.time() - t)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache_dir).free > 2 * (xs.nbytes + ys.nbytes) + 2**30:
        np.savez(cache, x=xs, y=ys)
    else:
        log.info("%s: not cached on disk (too little free space)", root.name)
    return xs, ys


def _real_frame(jpg: bytes, corners: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One real photo + its targets as a landscape CACHE_SIDE frame (portrait photos turned a
    quarter; the targets are drawn at full size first so they turn with the photo)."""
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    inter, border = render_targets_quad(corners, w, h, border_px=max(1, round(2 * max(w, h) / CACHE_SIDE)))
    tgt = np.dstack([inter, border])
    if h > w:
        img, tgt = np.rot90(img), np.rot90(tgt)
    ow, oh = CACHE_SIDE, CACHE_SIDE * 3 // 4
    img = cv2.resize(np.ascontiguousarray(img), (ow, oh), interpolation=cv2.INTER_AREA)
    tgt = cv2.resize(np.ascontiguousarray(tgt), (ow, oh), interpolation=cv2.INTER_NEAREST)
    return img, tgt


def _load_real(root: Path, split: str, exclude=ALWAYS_EXCLUDED):
    """jpg bytes + corners of a converted DocCornerDataset split, without the excluded sources.
    Same list as the exports (doccorner.ALWAYS_EXCLUDED): sources that can hold our MIDV test photos.
    (Before 2026-12-02 this kept its own ("midv",) and so trained on id_detections / id_card_skew.)"""
    jpg, corners, source = load_split(root, split)
    keep = [i for i, s in enumerate(source) if not any(str(s).lower().startswith(e) for e in exclude)]
    return [jpg[i] for i in keep], corners[keep]


def _augment(rng: np.random.Generator, img: np.ndarray, tgt: np.ndarray, out_wh: Tuple[int, int]):
    """Random crop (40-100% of the side), flips, photometric jitter; output resized to out_wh."""
    h, w = img.shape[:2]
    s = rng.uniform(0.55, 1.0) if rng.random() < 0.6 else 1.0
    cw, ch = int(w * s), int(h * s)
    x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    img, tgt = img[y0:y0 + ch, x0:x0 + cw], tgt[y0:y0 + ch, x0:x0 + cw]
    img = cv2.resize(img, out_wh, interpolation=cv2.INTER_AREA)
    tgt = cv2.resize(tgt, out_wh, interpolation=cv2.INTER_NEAREST)
    if rng.random() < 0.5:
        img, tgt = img[:, ::-1], tgt[:, ::-1]
    if rng.random() < 0.5:
        img, tgt = img[::-1], tgt[::-1]
    f = img.astype(np.float32)
    # colour: per-channel gain (white balance), brightness, contrast, gamma
    f *= rng.uniform(0.85, 1.15, 3).astype(np.float32)
    f = (f - 128.0) * rng.uniform(0.7, 1.3) + 128.0 + rng.uniform(-30, 30)
    f = 255.0 * (np.clip(f, 0, 255) / 255.0) ** rng.uniform(0.7, 1.4)
    if rng.random() < 0.15:
        f[:] = f.mean(axis=2, keepdims=True)
    if rng.random() < 0.4:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.5, 2.0))
    if rng.random() < 0.4:
        f += rng.normal(0, rng.uniform(2, 10), f.shape).astype(np.float32)
    return np.clip(f, 0, 255).astype(np.uint8), np.ascontiguousarray(tgt)


def _batches(rng, n: int, bs: int) -> List[np.ndarray]:
    idx = rng.permutation(n)
    return [idx[i:i + bs] for i in range(0, n - bs + 1, bs)]


def evaluate(net, xs: np.ndarray, ys: np.ndarray, side: int, bs: int = 32) -> dict:
    """Interior IoU and border F1 (a predicted border pixel counts if a true one is within 2 px)."""
    import torch
    h, w = xs.shape[1:3]
    iw, ih = input_size(w, h, side)
    inter_i = inter_u = 0
    btp = bfp = bfn = 0
    k = np.ones((5, 5), np.uint8)
    net.eval()
    with torch.no_grad():
        for i in range(0, len(xs), bs):
            x = np.stack([cv2.resize(v, (iw, ih), interpolation=cv2.INTER_AREA) for v in xs[i:i + bs]])
            p = torch.sigmoid(net(to_tensor(x))).numpy()
            for j, pj in enumerate(p):
                t = cv2.resize(ys[i + j], (iw, ih), interpolation=cv2.INTER_NEAREST)
                pi, ti = pj[0] > 0.5, t[..., 0] > 0
                inter_i += int((pi & ti).sum())
                inter_u += int((pi | ti).sum())
                pb, tb = (pj[1] > 0.5).astype(np.uint8), t[..., 1].astype(np.uint8)
                btp += int((pb & cv2.dilate(tb, k)).sum())
                bfp += int((pb & ~cv2.dilate(tb, k).astype(bool)).sum())
                bfn += int((tb & ~cv2.dilate(pb, k).astype(bool)).sum())
    prec, rec = btp / max(btp + bfp, 1), (btp + 0.0) / max(btp + bfn, 1)
    return {"interior_iou": inter_i / max(inter_u, 1), "border_p": prec, "border_r": rec,
            "border_f1": 2 * prec * rec / max(prec + rec, 1e-9)}


def train(train_roots, val_root, out, cfg, epochs: int = 20, bs: int = 24, lr: float = 2e-3,
          seed: int = 0, threads: int = 0, init=None, real=None, real_per_epoch: int = 8000,
          real_val: int = 800) -> dict:
    import torch
    import torch.nn.functional as F
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cache = resolve_path(cfg.paths.data_root) / "cache"
    parts = [_load_split(Path(r), cache) for r in train_roots]
    xs, ys = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    vx, vy = _load_split(Path(val_root), cache)
    side = int(cfg.detect.learned.input_side)
    log.info("train %d scenes, val %d, input side %d", len(xs), len(vx), side)
    rj, rc, rvx, rvy = [], None, None, None
    if real is not None:
        rj, rc = _load_real(Path(real), "train")
        vj, vc = _load_real(Path(real), "val")
        pick = np.random.default_rng(1).choice(len(vj), min(real_val, len(vj)), replace=False)
        fr = [_real_frame(vj[i], vc[i]) for i in pick]
        rvx, rvy = np.stack([f[0] for f in fr]), np.stack([f[1] for f in fr])
        real_per_epoch = min(real_per_epoch, len(rj))
        log.info("real photos: %d train (%d per epoch), %d val", len(rj), real_per_epoch, len(rvx))

    def sample(i: int):  # i < len(xs): synthetic scene, else real photo i - len(xs)
        if i < len(xs):
            return xs[i], ys[i]
        return _real_frame(rj[i - len(xs)], rc[i - len(xs)])
    border_pos = float(ys[..., 1].mean())
    pos_w = torch.tensor([1.0, min(20.0, (1 - border_pos) / max(border_pos, 1e-6) / 4)]).view(1, 2, 1, 1)

    net = _build_net(pretrained=init is None)
    if init is not None:  # fine-tune from an earlier model (e.g. step 1's) instead of ImageNet
        net.load_state_dict(torch.load(init, map_location="cpu", weights_only=False)["state_dict"])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n_ep = len(xs) + (real_per_epoch if rj else 0)
    steps = epochs * (n_ep // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best, hist = -1.0, []
    for ep in range(epochs):
        net.train()
        t0, tot = time.time(), 0.0
        pool = np.arange(len(xs))
        if rj:
            pool = np.concatenate([pool, len(xs) + rng.choice(len(rj), real_per_epoch, replace=False)])
        for bi in _batches(rng, len(pool), bs):
            b = pool[bi]
            portrait = rng.random() < 0.3  # phone photos are often portrait
            h, w = xs.shape[1:3]
            iw, ih = input_size(w, h, side)
            pairs = [_augment(rng, *sample(int(i)), (iw, ih)) for i in b]
            xb = np.stack([p[0] for p in pairs])
            yb = np.stack([p[1] for p in pairs]).astype(np.float32)
            if portrait:
                xb, yb = np.ascontiguousarray(np.rot90(xb, 1, (1, 2))), np.ascontiguousarray(np.rot90(yb, 1, (1, 2)))
            x = to_tensor(xb)
            y = torch.from_numpy(yb.transpose(0, 3, 1, 2).copy())
            logit = net(x)
            bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_w)
            pb = torch.sigmoid(logit[:, 1])
            dice = 1 - (2 * (pb * y[:, 1]).sum() + 1) / (pb.sum() + y[:, 1].sum() + 1)
            loss = bce + dice
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        m = evaluate(net, vx, vy, side)
        if rvx is not None:
            m.update({f"real_{k}": v for k, v in evaluate(net, rvx, rvy, side).items()})
        m.update(epoch=ep + 1, loss=tot / max(1, n_ep // bs), secs=time.time() - t0)
        hist.append(m)
        log.info("epoch %d  loss %.4f  val interior IoU %.3f  border F1 %.3f (P %.3f R %.3f)  %.0fs",
                 ep + 1, m["loss"], m["interior_iou"], m["border_f1"], m["border_p"], m["border_r"], m["secs"])
        if rvx is not None:
            log.info("         real val interior IoU %.3f  border F1 %.3f (P %.3f R %.3f)",
                     m["real_interior_iou"], m["real_border_f1"], m["real_border_p"], m["real_border_r"])
        score = _score(m)
        if score > best:
            best = score
            out = Path(out)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"version": MODEL_VERSION, "state_dict": net.state_dict(), "input_side": side,
                        "epoch": ep + 1, "val": m}, out)
    return {"history": hist, "best": max(hist, key=_score)}


def _score(m: dict) -> float:
    return m["interior_iou"] + m["border_f1"] + m.get("real_interior_iou", 0) + m.get("real_border_f1", 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the learned document maps")
    ap.add_argument("--train", action="append", default=None)
    ap.add_argument("--val", default="data/synth/val")
    ap.add_argument("--out", default=None, help="default: detect.learned.model_path")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--config", default=None)
    ap.add_argument("--init", default=None, help="start from this model file instead of ImageNet weights")
    ap.add_argument("--real", default=None, help="converted DocCornerDataset folder (data/doccorner.py)")
    ap.add_argument("--real-per-epoch", type=int, default=8000)
    ap.add_argument("--real-val", type=int, default=800)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    c = load_config(a.config)
    rep = train([resolve_path(r) for r in (a.train or ["data/synth/train"])], resolve_path(a.val),
                resolve_path(a.out or c.detect.learned.model_path), c, a.epochs, a.bs, a.lr, threads=a.threads,
                init=resolve_path(a.init) if a.init else None,
                real=resolve_path(a.real) if a.real else None, real_per_epoch=a.real_per_epoch,
                real_val=a.real_val)
    from ..io_utils import write_json
    write_json(resolve_path("results/train_docseg.json"), rep)
    print("best:", rep["best"])
