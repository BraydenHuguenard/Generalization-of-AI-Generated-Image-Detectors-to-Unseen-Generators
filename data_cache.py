"""Pre-resized uint8 image cache for Defactify + GPU-side preprocessing.

Decoding the full-size JPEGs every epoch is the bottleneck on Colab (2 vCPUs), so each
split is decoded and resized to SIZE x SIZE once and stored as a memory-mapped array:

    <cache>/<split>_x.u8      uint8 (N, SIZE, SIZE, 3)
    <cache>/<split>_y.npy     Label_A (0 real / 1 AI)
    <cache>/<split>_g.npy     Label_B (generator id, 0 = real, 1..5)
    <cache>/<split>_meta.json written last; marks the split as complete

The resize is the same torchvision Resize((224, 224)) on the PIL image that the milestone
pipeline used, so the pixels the model sees are identical. Flip, blur, and normalization
happen on the GPU (see `to_model_input`).

    python data_cache.py --cache /content/cache      # ~15-25 min on Colab, ~14.5 GB on disk
"""
import argparse
import json
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HF_NAME = "Rajarshi-Roy-research/Defactify_Image_Dataset"
SPLITS = ("train", "validation", "test")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- building
def _files(cache, split):
    c = Path(cache)
    return (c / f"{split}_x.u8", c / f"{split}_y.npy", c / f"{split}_g.npy",
            c / f"{split}_meta.json")


_W = {}  # per-worker state


def _init_worker(split, x_path, n, size):
    from datasets import load_dataset
    from torchvision import transforms
    _W["ds"] = load_dataset(HF_NAME, split=split).select_columns(["Image"])
    _W["x"] = np.memmap(x_path, np.uint8, "r+", shape=(n, size, size, 3))
    _W["tfm"] = transforms.Resize((size, size))


def _work(rng):
    start, end = rng
    for i, im in enumerate(_W["ds"][start:end]["Image"]):
        _W["x"][start + i] = np.asarray(_W["tfm"](im.convert("RGB")), dtype=np.uint8)
    _W["x"].flush()
    return end - start


def build_cache(cache, size=224, workers=None, chunk=500):
    from datasets import load_dataset
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    if not workers:  # CPUs actually allocated to us (Slurm), not the whole node
        workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    todo = [s for s in SPLITS if not _files(cache, s)[3].exists()]
    if not todo:
        print(f"cache complete at {cache}")
        return
    ds = load_dataset(HF_NAME)  # downloads ~7.5 GB on first call, then reuses the HF cache
    for split in todo:
        x_path, y_path, g_path, meta_path = _files(cache, split)
        d = ds[split]
        n = len(d)
        np.save(y_path, np.asarray(d["Label_A"], dtype=np.int64))
        np.save(g_path, np.asarray(d["Label_B"], dtype=np.int64))
        np.memmap(x_path, np.uint8, "w+", shape=(n, size, size, 3)).flush()
        ranges = [(s, min(s + chunk, n)) for s in range(0, n, chunk)]
        t0, done = time.time(), 0
        print(f"[{split}] decoding {n} images with {workers} workers -> {x_path}", flush=True)
        with Pool(workers, _init_worker, (split, str(x_path), n, size)) as pool:
            for k in pool.imap_unordered(_work, ranges):
                done += k
                if done % (chunk * 10) < chunk or done == n:
                    rate = done / (time.time() - t0)
                    print(f"  {done}/{n}  {rate:.0f} img/s  eta {(n - done) / rate / 60:.1f} min",
                          flush=True)
        meta_path.write_text(json.dumps({"n": n, "size": size, "source": HF_NAME}))
    print(f"cache complete at {cache}")


# ----------------------------------------------------------------------------- reading
class CachedSplit(torch.utils.data.Dataset):
    """One split of the cache. Labels live in RAM; pixels stay memory-mapped on disk.
    Items are (uint8 HWC tensor, Label_A float, Label_B int)."""

    def __init__(self, cache, split, idx=None):
        x_path, y_path, g_path, meta_path = _files(cache, split)
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} missing; run: python data_cache.py --cache {cache}")
        meta = json.loads(meta_path.read_text())
        self.cache, self.split, self.size, self.n = cache, split, meta["size"], meta["n"]
        self.x_path = str(x_path)
        self._y, self._g = np.load(y_path), np.load(g_path)
        self.idx = np.arange(self.n) if idx is None else np.asarray(idx)
        self._x = None  # opened lazily so DataLoader workers each get their own handle

    @property
    def y(self):
        return self._y[self.idx]

    @property
    def g(self):
        return self._g[self.idx]

    def subset(self, keep):
        """keep: boolean mask or integer positions relative to this view."""
        keep = np.asarray(keep)
        pos = np.flatnonzero(keep) if keep.dtype == bool else keep
        return CachedSplit(self.cache, self.split, self.idx[pos])

    def sample(self, n, seed):
        if n is None or n >= len(self):
            return self
        return self.subset(np.sort(np.random.default_rng(seed).choice(len(self), n, replace=False)))

    def stratified(self, per_gen, seed):
        """Up to per_gen images from each Label_B value (real + every generator)."""
        if per_gen is None:
            return self
        rng, g, keep = np.random.default_rng(seed), self.g, []
        for v in np.unique(g):
            pos = np.flatnonzero(g == v)
            keep.append(rng.choice(pos, min(per_gen, len(pos)), replace=False))
        return self.subset(np.sort(np.concatenate(keep)))

    def images(self, positions):
        """Raw uint8 images (k, H, W, 3) for positions in this view (for figures)."""
        return np.asarray(self._mm()[self.idx[np.asarray(positions)]])

    def _mm(self):
        if self._x is None:
            self._x = np.memmap(self.x_path, np.uint8, "r", shape=(self.n, self.size, self.size, 3))
        return self._x

    def __getstate__(self):
        s = self.__dict__.copy()
        s["_x"] = None  # never pickle the memmap (it would copy the data)
        return s

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return (torch.from_numpy(np.array(self._mm()[j])),
                torch.tensor(float(self._y[j])), torch.tensor(int(self._g[j])))


def make_loader(split, batch_size, shuffle, workers, seed=0):
    return torch.utils.data.DataLoader(
        split, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed))


# ----------------------------------------------------------------------------- GPU ops
def gaussian_blur(x, sigma):
    """Separable Gaussian blur of a float batch (N, C, H, W) in [0, 1].
    sigma: scalar or per-sample tensor (N,), in pixels of the 224x224 model input.
    sigma == 0 leaves that sample unchanged. Kernel radius = ceil(3 * max sigma), reflect padding
    (same as torchvision.transforms.functional.gaussian_blur)."""
    n, c, h, w = x.shape
    sigma = torch.as_tensor(sigma, dtype=torch.float32, device=x.device).flatten()
    sigma = sigma.expand(n) if sigma.numel() == 1 else sigma
    smax = float(sigma.max())
    if smax <= 0:
        return x
    r = min(math.ceil(3 * smax), min(h, w) - 1)
    t = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-t[None] ** 2 / (2 * sigma.clamp_min(1e-6)[:, None] ** 2))
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(c, 0).to(x.dtype)  # (N*C, K)
    y = x.reshape(1, n * c, h, w)
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(n * c, 1, 1, -1), groups=n * c)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(n * c, 1, -1, 1), groups=n * c)
    return y.reshape(n, c, h, w)


def to_model_input(x_u8, device, flip=False, blur_sigma=None, blur_prob=0.0, blur_max=0.0):
    """uint8 (N, H, W, 3) -> normalized float (N, 3, H, W), channels_last, on device.
    flip:       random horizontal flip per sample (training augmentation)
    blur_sigma: fixed blur for every sample (evaluation degradation)
    blur_prob / blur_max: training augmentation, blur with prob blur_prob, sigma ~ U(0, blur_max)
    """
    x = x_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    n = x.shape[0]
    if flip:
        m = torch.rand(n, device=device) < 0.5
        x = torch.where(m.view(-1, 1, 1, 1), x.flip(3), x)
    if blur_prob > 0:
        s = torch.rand(n, device=device) * blur_max
        s = torch.where(torch.rand(n, device=device) < blur_prob, s, torch.zeros_like(s))
        x = gaussian_blur(x, s)
    if blur_sigma:
        x = gaussian_blur(x, blur_sigma)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default=os.environ.get("DEFACTIFY_CACHE", "cache"))
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args()
    build_cache(a.cache, a.size, a.workers)
