"""
src/classifiers/severity_cnn.py

Per-condition severity classifier: low | high.
One model is trained per weather condition (4 total), each reading
the severity labels produced by src/labelling/severity_score.py.

Architecture
------------
Identical to ConditionCNN but with 2 output classes instead of 4.
Shared _conv_block builder keeps the two files consistent.

Dataset — SeverityDataset
--------------------------
Reads master_labels.csv (produced by label_writer.py), filters to
the requested condition and split, and loads images from rgb_path.

Training all four conditions
-----------------------------
  python -m src.classifiers.severity_cnn --root . --condition fog
  python -m src.classifiers.severity_cnn --root . --condition rain
  python -m src.classifiers.severity_cnn --root . --condition snow
  python -m src.classifiers.severity_cnn --root . --condition night

  # or train all at once:
  python -m src.classifiers.severity_cnn --root . --condition all

Evaluation
----------
  python -m src.classifiers.severity_cnn --root . --condition fog \
      --eval-only --checkpoint models/severity_clf/fog/best.pt

Outputs → models/severity_clf/{condition}/
  best.pt        highest val accuracy checkpoint
  last.pt        final epoch checkpoint
  train_log.csv  epoch metrics
"""

import argparse
import csv
import sys
import time
from pathlib import Path

from src.settings import CFG

CONDITIONS  = list(CFG.dataset.conditions)
SEVERITIES  = list(CFG.dataset.severities)
SEV_TO_IDX  = {s: i for i, s in enumerate(SEVERITIES)}
IDX_TO_SEV  = {i: s for s, i in SEV_TO_IDX.items()}
NUM_CLASSES = CFG.severity.num_classes   # 2
IMG_SIZE    = CFG.severity.img_size      # 224


# ── Architecture (reuses same block as condition_cnn) ─────────────────────────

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

    class SeverityCNN(nn.Module):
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
                nn.Dropout(CFG.severity.dropout),
                nn.Linear(512, NUM_CLASSES),
            )

        def forward(self, x):
            return self.classifier(self.pool(self.features(x)))

    return SeverityCNN()


# ── Transforms ────────────────────────────────────────────────────────────────

def build_transforms(train: bool):
    from torchvision import transforms
    jitter = CFG.severity.color_jitter
    if train:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(*jitter),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# ── Dataset ───────────────────────────────────────────────────────────────────

class SeverityDataset:
    """
    Reads master_labels.csv, filters by condition and split.
    Each row provides rgb_path and severity label.
    """
    def __init__(self, condition: str, split: str, transform=None):
        assert condition in CONDITIONS, f"Unknown condition: {condition}"
        assert split in ("train", "val")
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        master_csv = CFG.paths.label_dir / "master_labels.csv"
        if not master_csv.exists():
            raise FileNotFoundError(
                f"master_labels.csv not found at {master_csv}. "
                "Run label_writer.py first."
            )

        import csv as _csv
        with open(master_csv, newline="") as f:
            for row in _csv.DictReader(f):
                if row["condition"] != condition or row["split"] != split:
                    continue
                self.samples.append((
                    Path(row["rgb_path"]),
                    SEV_TO_IDX[row["severity"]]
                ))

        if not self.samples:
            raise ValueError(
                f"No samples for condition='{condition}' split='{split}'. "
                "Check master_labels.csv exists and labelling pipeline ran."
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
        return {IDX_TO_SEV[k]: v for k, v in sorted(c.items())}


# ── Train / eval ──────────────────────────────────────────────────────────────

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


def train_condition(condition: str, run_id: str):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from src.tracker import Tracker

    device  = torch.device(CFG.device)
    out_dir = CFG.paths.severity_clf / condition
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SeverityDataset(condition, "train", build_transforms(True))
    val_ds   = SeverityDataset(condition, "val",   build_transforms(False))

    print(f"\n[severity_cnn] condition={condition}  "
          f"train={len(train_ds)}  val={len(val_ds)}")
    print(f"  train dist: {train_ds.class_counts()}")
    print(f"  val   dist: {val_ds.class_counts()}")

    train_loader = DataLoader(
        train_ds, batch_size=CFG.profile.sev_batch, shuffle=True,
        num_workers=CFG.num_workers, pin_memory=CFG.pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=CFG.profile.sev_batch, shuffle=False,
        num_workers=CFG.num_workers, pin_memory=CFG.pin_memory
    )

    model     = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=CFG.severity.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CFG.severity.epochs,
        eta_min=CFG.severity.lr * CFG.severity.lr_min_ratio
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  params={n_params:,}  device={device}  "
          f"epochs={CFG.severity.epochs}  batch={CFG.profile.sev_batch}")

    best_val_acc = 0.0

    with Tracker(stage=f"severity_clf_{condition}", run_id=run_id) as tracker:

        for epoch in range(1, CFG.severity.epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
            vl_loss, vl_acc = run_epoch(model, val_loader,   criterion, optimizer, device, False)
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]

            tracker.log_epoch(epoch,
                train_loss=tr_loss, train_acc=tr_acc,
                val_loss=vl_loss,   val_acc=vl_acc,
                lr=current_lr
            )
            print(f"    ({time.time()-t0:.1f}s)")

            ckpt = {
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_acc":     vl_acc,
                "condition":   condition,
                "severities":  SEVERITIES,
                "img_size":    IMG_SIZE,
            }
            torch.save(ckpt, out_dir / "last.pt")
            if vl_acc > best_val_acc:
                best_val_acc = vl_acc
                torch.save(ckpt, out_dir / "best.pt")
                print(f"    ↑ best val_acc={vl_acc:.4f}")

        # confusion matrix on val set
        all_preds, all_labels = [], []
        model.eval()
        with torch.no_grad():
            for imgs, labels in val_loader:
                preds = model(imgs.to(device)).argmax(1).cpu()
                all_preds.extend(preds.tolist())
                all_labels.extend(labels.tolist())

        cm = [[0]*NUM_CLASSES for _ in range(NUM_CLASSES)]
        for t, p in zip(all_labels, all_preds):
            cm[t][p] += 1
        tracker.log_confusion(cm, SEVERITIES)
        tracker.summary()

    print(f"[severity_cnn] {condition} done.  best val_acc={best_val_acc:.4f}")


def eval_checkpoint(condition: str, checkpoint: Path):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    device  = torch.device(CFG.device)
    ckpt    = torch.load(checkpoint, map_location=device)
    model   = build_model().to(device)
    model.load_state_dict(ckpt["model_state"])

    val_ds     = SeverityDataset(condition, "val", build_transforms(False))
    val_loader = DataLoader(val_ds, batch_size=CFG.profile.sev_batch,
                            shuffle=False, num_workers=CFG.num_workers)

    vl_loss, vl_acc = run_epoch(model, val_loader, nn.CrossEntropyLoss(),
                                None, device, False)
    print(f"\n[severity_cnn] {condition}  {checkpoint.name}  "
          f"val_loss={vl_loss:.4f}  val_acc={vl_acc:.4f}")

    all_preds, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for imgs, labels in val_loader:
            preds = model(imgs.to(device)).argmax(1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    cm = [[0]*NUM_CLASSES for _ in range(NUM_CLASSES)]
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1

    print(f"\n  Confusion matrix (rows=true, cols=pred):")
    print("  " + " "*10 + "  ".join(f"{s:>8}" for s in SEVERITIES))
    for i, row in enumerate(cm):
        total = sum(row)
        print(f"  {SEVERITIES[i]:>8}:  "
              + "  ".join(f"{v:>8}" for v in row)
              + f"   acc={cm[i][i]/max(total,1):.3f}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",       default=".")
    ap.add_argument("--condition",  default="all",
                    help="fog|rain|snow|night|all")
    ap.add_argument("--run-id",     default=None,
                    help="Shared run ID across conditions (auto if not set)")
    ap.add_argument("--eval-only",  action="store_true")
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()

    try:
        import torch; import torchvision; from PIL import Image  # noqa
    except ImportError as e:
        print(f"[error] {e}\n  pip install torch torchvision Pillow")
        sys.exit(1)

    from src.tracker import _make_run_id
    run_id = args.run_id or _make_run_id()

    targets = CONDITIONS if args.condition == "all" else [args.condition]

    for cond in targets:
        if args.eval_only:
            if args.checkpoint is None:
                print("[error] --eval-only requires --checkpoint")
                sys.exit(1)
            eval_checkpoint(cond, Path(args.checkpoint))
        else:
            train_condition(cond, run_id)


if __name__ == "__main__":
    main()
