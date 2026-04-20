from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import albumentations as A  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import (  # noqa: E402
    RTDetrImageProcessor,
    RTDetrV2Config,
    RTDetrV2ForObjectDetection,
)

from dataset import DigitDetectionDataset  # noqa: E402

torch.multiprocessing.set_sharing_strategy("file_system")

PROCESSOR_ID = "PekingU/rtdetr_v2_r50vd"

SEED = 42
BATCH_SIZE = 28
GRAD_ACCUM_STEPS = 2
NUM_EPOCHS = 20
LR = 1e-4
LR_BACKBONE = 1e-5
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 12
NUM_QUERIES = 300
CKPT_EVERY_N = 1
LR_DROP_RATIO = 0.8
LR_DROP_FACTOR = 0.1
GRAD_CLIP_MAX_NORM = 0.1
EMA_DECAY = 0.999

IMAGE_SIZE = 640
AMP_DTYPE = torch.bfloat16


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class EMA:

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(
                    param.detach(), alpha=1.0 - self.decay
                )

    def ema_state_dict(self, model: torch.nn.Module) -> dict:
        state = {k: v.clone() for k, v in model.state_dict().items()}
        for name, shadow_val in self.shadow.items():
            if name in state:
                state[name] = shadow_val.clone()
        return state

    def apply_shadow(
        self, model: torch.nn.Module
    ) -> dict[str, torch.Tensor]:
        backup: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])
        return backup

    def restore(
        self, model: torch.nn.Module, backup: dict[str, torch.Tensor]
    ) -> None:
        for name, param in model.named_parameters():
            if name in backup:
                param.data.copy_(backup[name])


def build_train_transform() -> A.Compose:
    return A.Compose(
        [
            A.Affine(
                translate_percent=(-0.03, 0.03),
                scale=(1.0, 1.15),
                rotate=(-3, 3),
                fit_output=False,
                p=0.5,
            ),
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.02,
                p=0.5,
            ),
        ],
        bbox_params=A.BboxParams(
            format="coco",
            label_fields=["category_ids"],
            min_visibility=0.5,
            clip=True,
            filter_invalid_bboxes=True,
        ),
    )


def save_loss_plot(
    train_losses: list[float], val_losses: list[float], out_dir: Path
) -> None:
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="train")
    plt.plot(epochs, val_losses, label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss ({out_dir.name})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=120)
    plt.close()

    with open(out_dir / "losses.json", "w") as f:
        json.dump({"train": train_losses, "val": val_losses}, f, indent=2)


def build_model() -> RTDetrV2ForObjectDetection:
    config = RTDetrV2Config(num_labels=10, num_queries=NUM_QUERIES)
    model = RTDetrV2ForObjectDetection(config)

    pretrained = RTDetrV2ForObjectDetection.from_pretrained(
        PROCESSOR_ID,
        num_labels=10,
        ignore_mismatched_sizes=True,
    )
    backbone_state = {
        k: v for k, v in pretrained.state_dict().items() if "backbone" in k
    }
    model.load_state_dict(backbone_state, strict=False)
    del pretrained

    print(f"Loaded {len(backbone_state)} pretrained backbone tensors.")
    return model


def build_collate_fn(processor: RTDetrImageProcessor):
    def collate_fn(batch):
        images = [item[0] for item in batch]
        targets = [item[1] for item in batch]
        encoding = processor(
            images=images,
            annotations=targets,
            return_tensors="pt",
        )
        return {
            "pixel_values": encoding["pixel_values"],
            "labels": encoding["labels"],
        }

    return collate_fn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(".data"))
    parser.add_argument(
        "--fold", type=int, required=True,
        help="Which fold to train (0, 1, 2, ...)",
    )
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data
    fold = args.fold
    num_epochs = args.epochs

    fold_seed = SEED + fold
    seed_everything(fold_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Training fold {fold}")

    output_dir = Path(f".checkpoints_kfold/fold_{fold}")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {output_dir}")

    fold_dir = data_root / "folds"
    train_json = fold_dir / f"fold_{fold}_train.json"
    val_json = fold_dir / f"fold_{fold}_val.json"

    if not train_json.exists():
        raise FileNotFoundError(
            f"{train_json} not found. Run create_folds.py first."
        )

    processor = RTDetrImageProcessor.from_pretrained(
        PROCESSOR_ID,
        size={"height": IMAGE_SIZE, "width": IMAGE_SIZE},
    )

    train_transform = build_train_transform()
    train_ds = DigitDetectionDataset(
        img_dir=data_root / "train",
        ann_file=train_json,
        transform=train_transform,
    )
    valid_ds = DigitDetectionDataset(
        img_dir=data_root / "train",
        ann_file=val_json,
    )
    print(f"Fold {fold}: train={len(train_ds)}, val={len(valid_ds)}")

    collate_fn = build_collate_fn(processor)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
    )

    model = build_model()
    model.to(device)
    model.train()
    ema = EMA(model, decay=EMA_DECAY)
    print(f"EMA initialized (decay={EMA_DECAY})")

    param_dicts = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if "backbone" not in n and p.requires_grad
            ],
            "lr": LR,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if "backbone" in n and p.requires_grad
            ],
            "lr": LR_BACKBONE,
        },
    ]
    optimizer = torch.optim.AdamW(param_dicts, weight_decay=WEIGHT_DECAY)

    lr_drop_epoch = max(1, int(num_epochs * LR_DROP_RATIO))
    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=lr_drop_epoch, gamma=LR_DROP_FACTOR
    )

    best_val_loss = float("inf")
    train_losses: list[float] = []
    val_losses: list[float] = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(
            train_loader,
            desc=f"Fold {fold} Epoch {epoch + 1}/{num_epochs}",
        )

        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(pbar):
            pixel_values = batch["pixel_values"].to(device)
            labels = [
                {k: v.to(device) for k, v in t.items()}
                for t in batch["labels"]
            ]
            with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss / GRAD_ACCUM_STEPS

            loss.backward()

            is_last_step = (step + 1) == len(train_loader)
            if (step + 1) % GRAD_ACCUM_STEPS == 0 or is_last_step:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=GRAD_CLIP_MAX_NORM
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)

            # Report the unscaled per-batch loss for readability
            batch_loss = loss.item() * GRAD_ACCUM_STEPS
            running_loss += batch_loss
            pbar.set_postfix(loss=f"{batch_loss:.4f}")

        avg_train_loss = running_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        lr_scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        if (epoch + 1) % CKPT_EVERY_N == 0:
            # Save raw weights every epoch
            torch.save(
                model.state_dict(),
                output_dir / f"epoch_{epoch + 1}.pt",
            )
            # Also save EMA weights for this epoch
            torch.save(
                ema.ema_state_dict(model),
                output_dir / f"epoch_{epoch + 1}_ema.pt",
            )

        backup = ema.apply_shadow(model)
        try:
            model.eval()
            val_loss_sum = 0.0
            with torch.no_grad():
                for batch in tqdm(
                    valid_loader,
                    desc=f"  valid fold {fold} {epoch + 1}/{num_epochs}",
                ):
                    pixel_values = batch["pixel_values"].to(device)
                    labels = [
                        {k: v.to(device) for k, v in t.items()}
                        for t in batch["labels"]
                    ]
                    with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
                        outputs = model(
                            pixel_values=pixel_values, labels=labels
                        )
                    val_loss_sum += outputs.loss.item()
            avg_val_loss = val_loss_sum / len(valid_loader)
        finally:
            ema.restore(model, backup)
        val_losses.append(avg_val_loss)

        print(
            f"Fold {fold} Epoch {epoch + 1}: "
            f"train_loss={avg_train_loss:.4f} "
            f"val_loss={avg_val_loss:.4f} (EMA) lr={current_lr:.2e}"
        )

        save_loss_plot(train_losses, val_losses, output_dir)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            # Save both raw and EMA at this checkpoint
            torch.save(model.state_dict(), output_dir / "best.pt")
            torch.save(ema.ema_state_dict(model), output_dir / "best_ema.pt")
            print(f"  New best (val_loss={avg_val_loss:.4f})")

    print(
        f"Fold {fold} complete. Best val_loss: {best_val_loss:.4f}"
    )


if __name__ == "__main__":
    main()
