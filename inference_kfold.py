from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import nms as torchvision_nms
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


def build_model() -> RTDetrV2ForObjectDetection:
    config = RTDetrV2Config(num_labels=10, num_queries=NUM_QUERIES)
    return RTDetrV2ForObjectDetection(config)


def per_class_nms(
    boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray,
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(scores) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.int64),
        )
    keep_b, keep_s, keep_l = [], [], []
    for cls in np.unique(labels):
        m = labels == cls
        b, s = boxes[m], scores[m]
        if len(b) == 1:
            keep_b.append(b)
            keep_s.append(s)
            keep_l.append(np.array([cls], dtype=np.int64))
            continue
        idx = torchvision_nms(
            torch.tensor(b, dtype=torch.float32),
            torch.tensor(s, dtype=torch.float32),
            iou_threshold=iou_threshold,
        ).numpy()
        keep_b.append(b[idx])
        keep_s.append(s[idx])
        keep_l.append(np.full(len(idx), cls, dtype=np.int64))
    return (
        np.concatenate(keep_b, axis=0),
        np.concatenate(keep_s, axis=0),
        np.concatenate(keep_l, axis=0),
    )


def infer_one_pass(
    model: RTDetrV2ForObjectDetection,
    processor: RTDetrImageProcessor,
    test_ds: DigitTestDataset,
    device: torch.device,
    threshold: float,
    batch_size: int,
    num_workers: int,
    desc: str,
) -> dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Run inference and return {image_id: [(boxes, scores, labels)]}."""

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

    loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    results_by_id: dict[
        int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    ] = defaultdict(list)

    with torch.no_grad():
        for batch in tqdm(loader, desc=desc):
            pixel_values = batch["pixel_values"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(pixel_values=pixel_values)

            target_sizes = torch.tensor(
                batch["original_sizes"], device=device
            )
            results = processor.post_process_object_detection(
                outputs, target_sizes=target_sizes, threshold=threshold,
            )

            for image_id, result in zip(batch["image_ids"], results):
                boxes = result["boxes"].cpu().float().numpy()
                scores = result["scores"].cpu().float().numpy()
                labels = result["labels"].cpu().numpy()
                if len(scores) > 0:
                    results_by_id[int(image_id)].append(
                        (boxes, scores, labels)
                    )

    return results_by_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(".data"))
    parser.add_argument(
        "--checkpoints", type=Path, nargs="+", required=True,
        help=(
            "Paths to K fold checkpoints "
            "(e.g., fold_0/best.pt fold_1/best.pt ...)"
        ),
    )
    parser.add_argument("--output", type=Path, default=Path("pred.json"))
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument(
        "--scales", type=int, nargs="+", default=[640],
        help="Input sizes for TTA. Default [640] = no TTA.",
    )
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument(
        "--cross-class-nms-iou", type=float, default=0.9
    )
    parser.add_argument("--max-dets", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoints: {len(args.checkpoints)} models")
    print(f"Scales: {args.scales}")
    print(
        f"Total forward passes: "
        f"{len(args.checkpoints)} models × {len(args.scales)} scales = "
        f"{len(args.checkpoints) * len(args.scales)}"
    )

    processors = {}
    for scale in args.scales:
        processors[scale] = RTDetrImageProcessor.from_pretrained(
            PROCESSOR_ID, size={"height": scale, "width": scale},
        )

    test_ds = DigitTestDataset(img_dir=args.data / "test")
    print(f"test: {len(test_ds)} images")

    all_results: dict[
        int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    ] = defaultdict(list)

    for ckpt_idx, ckpt_path in enumerate(args.checkpoints):
        model = build_model()
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        print(f"\nLoaded model {ckpt_idx}: {ckpt_path}")

        for scale in args.scales:
            desc = f"  model {ckpt_idx} scale {scale}"
            scale_results = infer_one_pass(
                model, processors[scale], test_ds, device,
                args.threshold, args.batch_size, args.num_workers, desc,
            )
            for img_id, preds in scale_results.items():
                all_results[img_id].extend(preds)

        del model
        torch.cuda.empty_cache()

    # Merge + NMS per image
    predictions: list[dict] = []
    for image_id, preds_list in tqdm(
        sorted(all_results.items()), desc="Merge + NMS"
    ):
        all_boxes = np.concatenate([p[0] for p in preds_list], axis=0)
        all_scores = np.concatenate([p[1] for p in preds_list], axis=0)
        all_labels = np.concatenate([p[2] for p in preds_list], axis=0)

        all_boxes, all_scores, all_labels = per_class_nms(
            all_boxes, all_scores, all_labels, args.nms_iou,
        )

        # Second pass: class-agnostic NMS at high IoU to drop cross-class
        # duplicates (e.g., same digit predicted as both 3 and 9).
        if args.cross_class_nms_iou < 1.0 and len(all_scores) > 0:
            idx = torchvision_nms(
                torch.tensor(all_boxes, dtype=torch.float32),
                torch.tensor(all_scores, dtype=torch.float32),
                iou_threshold=args.cross_class_nms_iou,
            ).numpy()
            all_boxes = all_boxes[idx]
            all_scores = all_scores[idx]
            all_labels = all_labels[idx]

        if len(all_scores) > args.max_dets:
            top_k = np.argsort(all_scores)[::-1][: args.max_dets]
            all_boxes = all_boxes[top_k]
            all_scores = all_scores[top_k]
            all_labels = all_labels[top_k]

        for box, score, label in zip(all_boxes, all_scores, all_labels):
            x1, y1, x2, y2 = box.tolist()
            predictions.append({
                "image_id": int(image_id),
                "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                "score": float(score),
                "category_id": int(label) + 1,
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(predictions, f)
    print(f"\nWrote {len(predictions)} detections to {args.output}")


if __name__ == "__main__":
    main()
