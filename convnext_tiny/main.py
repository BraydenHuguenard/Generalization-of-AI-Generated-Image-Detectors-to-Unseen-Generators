"""Fine-tune ResNet-50 / ConvNeXt-Tiny / ViT-Small as a real-vs-AI detector on Defactify with generators held out.

Defactify labels: Label_A = 0 real / 1 AI, Label_B = generator id
(0 = real, 1 SD 2.1, 2 SDXL, 3 SD 3, 4 DALL-E 3, 5 Midjourney v6).

Reads the pre-resized cache built by data_cache.py (built automatically if missing).
Resumable: a checkpoint (last.pt) is written every epoch, and re-running the same command
continues from it. metrics.json is written last and marks the run as finished.

    python main.py --holdout 5                         # leave-one-generator-out
    python main.py --holdout 1 2 3                     # H3: whole Stable Diffusion family
    python main.py --holdout 5 --train-blur-prob 0.5   # H2 ablation: blur augmentation
    python main.py --arch convnext_tiny --holdout 5    # other backbones: convnext_tiny, vit_small
    python main.py --holdout 5 --max-train 2000 --max-eval 1000 --epochs 1   # smoke test
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from torchvision import models

from data_cache import CachedSplit, build_cache, make_loader, to_model_input

GENERATORS = {0: "real", 1: "gen1", 2: "gen2", 3: "gen3", 4: "gen4", 5: "gen5"}
GEN_NAMES = {1: "SD 2.1", 2: "SDXL", 3: "SD 3", 4: "DALL-E 3", 5: "Midjourney v6"}


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", type=int, nargs="+", default=[5],
                   help="generator ids (1-5) excluded from training and validation")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--train-blur-prob", type=float, default=0.0,
                   help="probability of Gaussian-blurring each training image (0 = off)")
    p.add_argument("--train-blur-max", type=float, default=3.0,
                   help="blur sigma ~ U(0, max), in pixels at 224x224")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max-train", type=int, default=None, help="subsample train set (debug)")
    p.add_argument("--max-eval", type=int, default=None, help="subsample val/test sets (debug)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", default=os.environ.get("DEFACTIFY_CACHE", "cache"))
    p.add_argument("--out", type=str, default=None, help="output dir (default results/holdout_<ids>)")
    p.add_argument("--no-resume", action="store_true", help="ignore an existing last.pt")
    p.add_argument("--arch", choices=["resnet50", "vit_small", "convnext_tiny"], default="resnet50")
    return p.parse_args(argv)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(arch="resnet50", pretrained=True):
    if arch == "vit_small":
        import timm
        return timm.create_model("vit_small_patch16_224", pretrained=pretrained, num_classes=1)
    if arch == "convnext_tiny":
        # torchvision only ships IMAGENET1K_V1 weights for ConvNeXt-Tiny
        w = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.convnext_tiny(weights=w)
        # classifier = LayerNorm2d -> Flatten -> Linear(768, 1000); replace the Linear
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, 1)
        return model.to(memory_format=torch.channels_last)
    w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.resnet50(weights=w)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model.to(memory_format=torch.channels_last)


def load_run_model(run_dir, device):
    run_dir = Path(run_dir)
    arch = "resnet50"                      # old ResNet runs have no "arch" key
    if (run_dir / "metrics.json").exists():
        arch = json.loads((run_dir / "metrics.json").read_text())["config"].get("arch", "resnet50")
    model = build_model(arch, pretrained=False)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    return model.to(device).eval()


@torch.no_grad()
def predict(model, loader, device, blur_sigma=None):
    model.eval()
    probs, labels, gens = [], [], []
    for x, y, g in loader:
        x = to_model_input(x, device, blur_sigma=blur_sigma)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x).squeeze(1)
        probs.append(torch.sigmoid(logits.float()).cpu())
        labels.append(y)
        gens.append(g)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy(), torch.cat(gens).numpy()


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    out = dict(accuracy=accuracy_score(y, pred),
               precision=precision_score(y, pred, zero_division=0),
               recall=recall_score(y, pred, zero_division=0),          # TPR on AI images
               tnr=float(((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)),  # real kept real
               f1=f1_score(y, pred, zero_division=0))
    out["roc_auc"] = roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")
    return {k: float(v) for k, v in out.items()}


def evaluate_groups(probs, labels, gens, holdout, thr=0.5):
    """Overall / seen / unseen / per-generator metrics.
    Each AI generator is scored against ALL real test images so AUC/precision are defined."""
    real = gens == 0
    res = {"overall": metrics(labels, probs, thr)}
    for name, gen_ids in (("seen", [g for g in GENERATORS if g and g not in holdout]),
                          ("unseen", sorted(holdout))):
        m = real | np.isin(gens, gen_ids)
        res[name] = metrics(labels[m], probs[m], thr)
    res["per_generator"] = {}
    for g in range(1, 6):
        m = real | (gens == g)
        res["per_generator"][GENERATORS[g]] = {"held_out": g in holdout, **metrics(labels[m], probs[m], thr)}
    res["generalization_gap"] = {k: res["seen"][k] - res["unseen"][k] for k in res["seen"]}
    return res


def youden_threshold(y, p):
    """Threshold maximizing TPR - FPR on (seen-generator) validation predictions."""
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = get_device()
    out = Path(args.out or f"results/holdout_{'-'.join(map(str, sorted(args.holdout)))}")
    out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    print(f"arch={args.arch}  device={gpu}  holdout={args.holdout}  out={out}", flush=True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    build_cache(args.cache)  # no-op when the cache is complete
    train = CachedSplit(args.cache, "train")
    train = train.subset(~np.isin(train.g, args.holdout)).sample(args.max_train, args.seed)
    val = CachedSplit(args.cache, "validation")
    val = val.subset(~np.isin(val.g, args.holdout)).sample(args.max_eval, args.seed)  # seen only
    test = CachedSplit(args.cache, "test").sample(args.max_eval, args.seed)          # all generators
    print(f"train={len(train)} val={len(val)} test={len(test)}", flush=True)

    train_dl = make_loader(train, args.batch_size, True, args.workers, args.seed)
    val_dl = make_loader(val, args.batch_size * 2, False, args.workers)
    test_dl = make_loader(test, args.batch_size * 2, False, args.workers)

    model = build_model(args.arch).to(device)
    # real images are a minority of train (1 real : 4-5 fake), so weight the classes
    n_real, n_fake = int((train.y == 0).sum()), int((train.y == 1).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_real / max(n_fake, 1)], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = device.type == "cuda"  # mixed precision: ~2x faster on a T4
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best_auc, start_epoch = [], -1.0, 1
    last = out / "last.pt"
    if last.exists() and not args.no_resume:
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
        history, best_auc, start_epoch = ck["history"], ck["best_auc"], ck["epoch"] + 1
        torch.set_rng_state(ck["rng"].cpu())
        print(f"resumed from {last} at epoch {start_epoch}", flush=True)

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_dl.generator.manual_seed(args.seed * 1000 + epoch)  # same order whether or not resumed
        t0, total, n = time.time(), 0.0, 0
        for i, (x, y, _) in enumerate(train_dl):
            x = to_model_input(x, device, flip=True, blur_prob=args.train_blur_prob,
                               blur_max=args.train_blur_max)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                loss = criterion(model(x).squeeze(1).float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(y); n += len(y)
            if i % 100 == 0:
                print(f"  epoch {epoch} step {i}/{len(train_dl)} loss {loss.item():.4f} "
                      f"({n / (time.time() - t0):.0f} img/s)", flush=True)
        scheduler.step()

        vp, vy, _ = predict(model, val_dl, device)
        vm = metrics(vy, vp)
        vloss = float(nn.functional.binary_cross_entropy(torch.tensor(vp), torch.tensor(vy)))
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": vloss,
                        "seconds": time.time() - t0, **{f"val_{k}": v for k, v in vm.items()}})
        print(f"epoch {epoch}: train_loss {total / n:.4f} val_loss {vloss:.4f} "
              f"val_acc {vm['accuracy']:.4f} val_auc {vm['roc_auc']:.4f} ({time.time() - t0:.0f}s)",
              flush=True)
        if vm["roc_auc"] > best_auc:  # checkpoint selection on seen-generator val only
            best_auc = vm["roc_auc"]
            torch.save(model.state_dict(), out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "history": history, "best_auc": best_auc,
                    "rng": torch.get_rng_state()}, last)

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    vp, vy, vg = predict(model, val_dl, device)
    probs, labels, gens = predict(model, test_dl, device)
    results = evaluate_groups(probs, labels, gens, args.holdout)
    # threshold calibrated on seen-generator validation data (never looks at unseen generators)
    thr = youden_threshold(vy, vp)
    results["calibrated_threshold"] = thr
    results["calibrated"] = evaluate_groups(probs, labels, gens, args.holdout, thr)
    results["config"] = {**vars(args), "device": gpu, "n_train": len(train), "n_val": len(val),
                         "n_test": len(test), "train_minutes": (time.time() - t_start) / 60}
    np.savez(out / "predictions.npz", probs=probs, labels=labels, gens=gens)
    np.savez(out / "val_predictions.npz", probs=vp, labels=vy, gens=vg)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    last.unlink(missing_ok=True)  # finished; free ~300 MB of Drive space
    print(f"seen   acc {results['seen']['accuracy']:.4f} auc {results['seen']['roc_auc']:.4f}")
    print(f"unseen acc {results['unseen']['accuracy']:.4f} auc {results['unseen']['roc_auc']:.4f} "
          f"recall {results['unseen']['recall']:.4f} (calibrated thr {thr:.3f}: "
          f"recall {results['calibrated']['unseen']['recall']:.4f})")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()