from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    RTDetrImageProcessor,
    RTDetrV2Config,
    RTDetrV2ForObjectDetection,
)

from dataset import DigitTestDataset

torch.multiprocessing.set_sharing_strategy("file_system")

PROCESSOR_ID = "PekingU/rtdetr_v2_r50vd"
BATCH_SIZE = 32
NUM_WORKERS = 4
NUM_QUERIES = 300
IMAGE_SIZE = 640


def build_model() -> RTDetrV2ForObjectDetection:
    config = RTDetrV2Config(num_labels=10, num_queries=NUM_QUERIES)
    model = RTDetrV2ForObjectDetection(config)
    return model


def build_collate_fn(processor: RTDetrImageProcessor):
    def collate_fn(batch):
        images = [item[0] for item in batch]
        image_ids = [item[1] for item in batch]
        original_sizes = [(img.height, img.width) for img in images]
        encoding = processor(images=images, return_tensors="pt")
        return {
            "pixel_values": encoding["pixel_values"],
            "image_ids": image_ids,
            "original_sizes": original_sizes,
        }

    return collate_fn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", type=Path, default=Path(".data"),
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path(".checkpoints/best.pt"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("pred.json"),
    )
    parser.add_argument(
        "--threshold", type=float, default=0.05,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    processor = RTDetrImageProcessor.from_pretrained(
        PROCESSOR_ID,
        size={"height": IMAGE_SIZE, "width": IMAGE_SIZE},
    )

    model = build_model()
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint}")

    test_ds = DigitTestDataset(img_dir=args.data / "test")
    print(f"test: {len(test_ds)} images")

    collate_fn = build_collate_fn(processor)
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
    )

    predictions: list[dict] = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            pixel_values = batch["pixel_values"].to(device)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(pixel_values=pixel_values)

            target_sizes = torch.tensor(
                batch["original_sizes"], device=device
            )
            results = processor.post_process_object_detection(
                outputs,
                target_sizes=target_sizes,
                threshold=args.threshold,
            )

            for image_id, result in zip(batch["image_ids"], results):
                boxes = result["boxes"].cpu().float().tolist()
                scores = result["scores"].cpu().float().tolist()
                labels = result["labels"].cpu().tolist()

                for box, score, label in zip(boxes, scores, labels):
                    x1, y1, x2, y2 = box
                    predictions.append({
                        "image_id": int(image_id),
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(score),
                        "category_id": int(label) + 1,
                    })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(predictions, f)
    print(f"Wrote {len(predictions)} detections to {args.output}")


if __name__ == "__main__":
    main()
