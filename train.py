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
from torch.utils.data import ConcatDataset, DataLoader  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import (  # noqa: E402
    RTDetrImageProcessor,
    RTDetrV2Config,
    RTDetrV2ForObjectDetection,
)

from dataset import DigitDetectionDataset  # noqa: E402

torch.multiprocessing.set_sharing_strategy("file_system")

OUTPUT_DIR = Path(".checkpoints")
PROCESSOR_ID = "PekingU/rtdetr_v2_r50vd"

SEED = 42
BATCH_SIZE = 28
NUM_EPOCHS = 15
LR = 1e-4
LR_BACKBONE = 1e-5
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 8
PATIENCE = NUM_EPOCHS
NUM_QUERIES = 300
CKPT_EVERY_N = 1
LR_DROP_RATIO = 0.8
LR_DROP_FACTOR = 0.1

IMAGE_SIZE = 640
AMP_DTYPE = torch.bfloat16


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
    plt.title("Training / Validation Loss (RT-DETR ResNet50-vd)")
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
    del pretrained  # free memory

    print(
        f"Loaded {len(backbone_state)} pretrained backbone tensors. "
        "Encoder/decoder/heads are randomly initialized."
    )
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
    parser.add_argument(
        "--data", type=Path, default=Path(".data"),
        help="Dataset root (train/, valid/, *.json)",
    )
    parser.add_argument(
        "--use-valid-in-train",
        action="store_true",
        help=(
            "Merge valid into training data. "
            "No validation, no early stopping."
        ),
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override NUM_EPOCHS.",
    )
    parser.add_argument(
        "--resume", type=Path, default=None,
        help="Path to a checkpoint (.pt) to load before training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data
    use_valid_in_train = args.use_valid_in_train
    num_epochs = args.epochs if args.epochs is not None else NUM_EPOCHS

    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    output_dir = (
        OUTPUT_DIR.with_name(OUTPUT_DIR.name + "_refit")
        if use_valid_in_train
        else OUTPUT_DIR
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {output_dir}")

    processor = RTDetrImageProcessor.from_pretrained(
        PROCESSOR_ID,
        size={"height": IMAGE_SIZE, "width": IMAGE_SIZE},
    )

    train_transform = build_train_transform()
    train_ds = DigitDetectionDataset(
        img_dir=data_root / "train",
        ann_file=data_root / "train.json",
        transform=train_transform,
    )
    valid_ds = DigitDetectionDataset(
        img_dir=data_root / "valid",
        ann_file=data_root / "valid.json",
        transform=train_transform if use_valid_in_train else None,
    )
    print(f"train: {len(train_ds)} samples, valid: {len(valid_ds)} samples")

    collate_fn = build_collate_fn(processor)
    if use_valid_in_train:
        combined_ds = ConcatDataset([train_ds, valid_ds])
        print(
            f"Refit mode: merged into {len(combined_ds)} samples. "
            "No validation loss, no early stopping."
        )
        train_loader = DataLoader(
            combined_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            collate_fn=collate_fn,
        )
        valid_loader = None
    else:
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
    if args.resume is not None:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(state)
        print(f"Resumed from: {args.resume}")
    model.to(device)
    model.train()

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
    print(
        f"LR scheduler: step at epoch {lr_drop_epoch}, "
        f"multiply LR by {LR_DROP_FACTOR}"
    )

    best_val_loss = float("inf")
    epochs_no_improve = 0
    train_losses: list[float] = []
    val_losses: list[float] = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")

        for batch in pbar:
            pixel_values = batch["pixel_values"].to(device)
            labels = [
                {k: v.to(device) for k, v in t.items()}
                for t in batch["labels"]
            ]
            with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = running_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        lr_scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        if (epoch + 1) % CKPT_EVERY_N == 0:
            ckpt_path = output_dir / f"epoch_{epoch + 1}.pt"
            torch.save(model.state_dict(), ckpt_path)

        if valid_loader is None:
            print(
                f"Epoch {epoch + 1}: train_loss={avg_train_loss:.4f} "
                f"lr={current_lr:.2e} (refit mode, no validation)"
            )
            save_loss_plot(train_losses, train_losses, output_dir)
            final_path = output_dir / "final.pt"
            torch.save(model.state_dict(), final_path)
            continue

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            vpbar = tqdm(
                valid_loader, desc=f"  valid {epoch + 1}/{num_epochs}"
            )
            for batch in vpbar:
                pixel_values = batch["pixel_values"].to(device)
                labels = [
                    {k: v.to(device) for k, v in t.items()}
                    for t in batch["labels"]
                ]
                with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
                    outputs = model(pixel_values=pixel_values, labels=labels)
                val_loss_sum += outputs.loss.item()
                vpbar.set_postfix(loss=f"{outputs.loss.item():.4f}")
        avg_val_loss = val_loss_sum / len(valid_loader)
        val_losses.append(avg_val_loss)

        print(
            f"Epoch {epoch + 1}: train_loss={avg_train_loss:.4f} "
            f"val_loss={avg_val_loss:.4f} lr={current_lr:.2e}"
        )

        save_loss_plot(train_losses, val_losses, output_dir)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            best_path = output_dir / "best.pt"
            torch.save(model.state_dict(), best_path)
            print(f"New best (val_loss={avg_val_loss:.4f}) -> {best_path}")
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve}/{PATIENCE} epochs")
            if epochs_no_improve >= PATIENCE:
                print("Early stopping triggered.")
                break

    if valid_loader is None:
        print("Refit complete.")
    else:
        print(f"Training complete. Best val_loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
