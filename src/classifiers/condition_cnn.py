"""
src/classifiers/condition_cnn.py

Lightweight scratch CNN for weather-condition classification.
Classifies each image into: fog | rain | snow | night

All hyperparameters and paths are read from src/settings.py.
Metrics are logged via src/tracker.py.

Architecture — ConditionCNN
---------------------------
4 conv blocks (each: Conv→BN→ReLU→Conv→BN→ReLU→MaxPool2d)
Channels: 3 → 32 → 64 → 128 → 256
AdaptiveAvgPool2d(1) → Flatten → Dropout(0.4) → Linear(256, 4)
~1.2M parameters

Usage:
  python -m src.classifiers.condition_cnn              # train
  python -m src.classifiers.condition_cnn --eval-only \
      --checkpoint models/condition_clf/best.pt

Outputs → models/condition_clf/
  best.pt        highest val accuracy checkpoint
  last.pt        final epoch checkpoint
"""

import argparse
import sys
import time
from pathlib import Path

from src.settings import CFG
from src.tracker import Tracker, _make_run_id

CONDITIONS   = list(CFG.dataset.conditions)
LABEL_TO_IDX = {c: i for i, c in enumerate(CONDITIONS)}
IDX_TO_LABEL = {i: c for c, i in LABEL_TO_IDX.items()}
NUM_CLASSES  = CFG.condition.num_classes   # 4
IMG_SIZE     = CFG.condition.img_size      # 224


# ── Architecture ──────────────────────────────────────────────────────────────

def _conv_block(in_ch, out_ch):
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),
    )


def build_model():
    import torch.nn as nn

    class ConditionCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                _conv_block(3,   64),
                _conv_block(64,  128),
                _conv_block(128,  256),
                _conv_block(256, 512),
            )
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(CFG.condition.dropout),
                nn.Linear(512, NUM_CLASSES),
            )

        def forward(self, x):
            return self.classifier(self.pool(self.features(x)))

    return ConditionCNN()


# ── Transforms ────────────────────────────────────────────────────────────────

def build_transforms(train: bool):
    from torchvision import transforms
    jitter = CFG.condition.color_jitter
    if train:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(*jitter),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])


# ── Dataset ───────────────────────────────────────────────────────────────────

class ConditionDataset:
    """
    Walks rgb_anon/{condition}/{split}/{scene}/*.png.
    Label is inferred from the condition folder name.
    Only train and val splits (not _ref).
    """
    def __init__(self, split: str, transform=None):
        assert split in ("train", "val"), f"Unknown split: {split}"
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        for cond in CONDITIONS:
            split_dir = CFG.paths.rgb_root / cond / split
            if not split_dir.exists():
                continue
            label = LABEL_TO_IDX[cond]
            for scene_dir in sorted(split_dir.iterdir()):
                if not scene_dir.is_dir():
                    continue
                for img_path in sorted(scene_dir.glob("*.png")):
                    self.samples.append((img_path, label))

        if not self.samples:
            raise FileNotFoundError(
                f"No images found under {CFG.paths.rgb_root} / split='{split}'. "
                "Check ACDC data lives in data/raw/rgb_anon/."
            )

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        from PIL import Image
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

    def class_counts(self) -> dict:
        from collections import Counter
        c = Counter(lbl for _, lbl in self.samples)
        return {IDX_TO_LABEL[k]: v for k, v in sorted(c.items())}


# ── Train / eval helper ───────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    import torch
    model.train(training)
    total_loss = correct = total = 0
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += len(labels)
    return total_loss / total, correct / total


# ── Training ──────────────────────────────────────────────────────────────────

def train(run_id: str | None = None):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    device  = torch.device(CFG.device)
    out_dir = CFG.paths.condition_clf
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id  = run_id or _make_run_id()

    train_ds = ConditionDataset("train", build_transforms(True))
    val_ds   = ConditionDataset("val",   build_transforms(False))

    print(f"[condition_cnn] profile={CFG.profile.name}  "
          f"train={len(train_ds)}  val={len(val_ds)}")
    print(f"  train dist: {train_ds.class_counts()}")
    print(f"  val   dist: {val_ds.class_counts()}")

    train_loader = DataLoader(
        train_ds, batch_size=CFG.profile.cond_batch, shuffle=True,
        num_workers=CFG.num_workers, pin_memory=CFG.pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=CFG.profile.cond_batch, shuffle=False,
        num_workers=CFG.num_workers, pin_memory=CFG.pin_memory
    )

    model     = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=CFG.condition.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max   = CFG.condition.epochs,
        eta_min = CFG.condition.lr * CFG.condition.lr_min_ratio,
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  params={n_params:,}  device={device}  "
          f"epochs={CFG.condition.epochs}  batch={CFG.profile.cond_batch}  "
          f"lr={CFG.condition.lr}\n")

    best_val_acc = 0.0

    with Tracker(stage="condition_clf", run_id=run_id) as tracker:

        for epoch in range(1, CFG.condition.epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = run_epoch(
                model, train_loader, criterion, optimizer, device, True)
            vl_loss, vl_acc = run_epoch(
                model, val_loader, criterion, optimizer, device, False)
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]

            tracker.log_epoch(epoch,
                train_loss=tr_loss, train_acc=tr_acc,
                val_loss=vl_loss,   val_acc=vl_acc,
                lr=current_lr,
            )
            print(f"    ({time.time()-t0:.1f}s)")

            ckpt = {
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_acc":     vl_acc,
                "conditions":  CONDITIONS,
                "img_size":    IMG_SIZE,
            }
            torch.save(ckpt, out_dir / "last.pt")
            if vl_acc > best_val_acc:
                best_val_acc = vl_acc
                torch.save(ckpt, out_dir / "best.pt")
                print(f"    ↑ best val_acc={vl_acc:.4f}")

        # confusion matrix
        all_preds, all_labels = [], []
        model.eval()
        with torch.no_grad():
            for imgs, labels in val_loader:
                preds = model(imgs.to(device)).argmax(1).cpu()
                all_preds.extend(preds.tolist())
                all_labels.extend(labels.tolist())

        cm = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
        for t, p in zip(all_labels, all_preds):
            cm[t][p] += 1
        tracker.log_confusion(cm, CONDITIONS)
        tracker.summary()

    print(f"\n[condition_cnn] Done.  best val_acc={best_val_acc:.4f}")
    print(f"  {out_dir / 'best.pt'}")


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(checkpoint: Path):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    device = torch.device(CFG.device)
    ckpt   = torch.load(checkpoint, map_location=device)
    model  = build_model().to(device)
    model.load_state_dict(ckpt["model_state"])

    val_ds     = ConditionDataset("val", build_transforms(False))
    val_loader = DataLoader(val_ds, batch_size=CFG.profile.cond_batch,
                            shuffle=False, num_workers=CFG.num_workers)

    vl_loss, vl_acc = run_epoch(model, val_loader, nn.CrossEntropyLoss(),
                                None, device, False)
    print(f"\n[condition_cnn] {checkpoint.name}  "
          f"val_loss={vl_loss:.4f}  val_acc={vl_acc:.4f}")

    all_preds, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for imgs, labels in val_loader:
            preds = model(imgs.to(device)).argmax(1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    cm = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1

    print(f"\n  Confusion matrix (rows=true, cols=pred):")
    print("  " + " " * 10 + "  ".join(f"{c:>6}" for c in CONDITIONS))
    for i, row in enumerate(cm):
        total = sum(row)
        print(f"  {CONDITIONS[i]:>8}:  "
              + "  ".join(f"{v:>6}" for v in row)
              + f"   acc={cm[i][i]/max(total,1):.3f}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only",  action="store_true")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--run-id",     default=None)
    args = ap.parse_args()

    try:
        import torch; import torchvision; from PIL import Image  # noqa
    except ImportError as e:
        print(f"[error] {e}\n  pip install torch torchvision Pillow")
        sys.exit(1)

    if args.eval_only:
        if not args.checkpoint:
            print("[error] --eval-only requires --checkpoint")
            sys.exit(1)
        evaluate(Path(args.checkpoint))
    else:
        train(run_id=args.run_id)


if __name__ == "__main__":
    main()
