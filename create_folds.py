from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(".data"))
    parser.add_argument("--k", type=int, default=5, help="Number of folds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out", type=Path, default=Path("/home/luluboy/vrdl/hw2/data/folds"),
        help="Output directory for fold JSONs",
    )
    parser.add_argument(
        "--include-valid", action="store_true"
    )
    args = parser.parse_args()

    with open(args.data / "train.json", "r") as f:
        coco = json.load(f)

    images = list(coco["images"])
    annotations = list(coco["annotations"])
    categories = coco["categories"]

    if args.include_valid:
        valid_path = args.data / "valid.json"
        if not valid_path.exists():
            raise FileNotFoundError(
                f"{valid_path} not found but --include-valid was set"
            )
        with open(valid_path, "r") as f:
            valid_coco = json.load(f)

        # Remap valid IDs to avoid collisions with train IDs
        img_id_offset = max((i["id"] for i in images), default=-1) + 1
        ann_id_offset = max((a["id"] for a in annotations), default=-1) + 1
        img_id_remap: dict[int, int] = {}

        for img in valid_coco["images"]:
            new_id = img["id"] + img_id_offset
            img_id_remap[img["id"]] = new_id
            images.append({
                **img,
                "id": new_id,
                "file_name": f"../valid/{img['file_name']}",
            })
        for ann in valid_coco["annotations"]:
            annotations.append({
                **ann,
                "id": ann["id"] + ann_id_offset,
                "image_id": img_id_remap[ann["image_id"]],
            })

        print(
            f"Merged: {len(coco['images'])} train + "
            f"{len(valid_coco['images'])} valid = {len(images)} total"
        )

    # Build image_id -> annotations lookup
    ann_by_image = defaultdict(list)
    for ann in annotations:
        ann_by_image[ann["image_id"]].append(ann)

    # Shuffle image IDs deterministically
    image_ids = [img["id"] for img in images]
    rng = random.Random(args.seed)
    rng.shuffle(image_ids)

    # Assign each image to a fold
    fold_assignments: dict[int, int] = {}
    for i, img_id in enumerate(image_ids):
        fold_assignments[img_id] = i % args.k

    # Build image lookup
    image_by_id = {img["id"]: img for img in images}

    # Create fold JSONs
    args.out.mkdir(parents=True, exist_ok=True)

    for fold in range(args.k):
        val_images = []
        train_images = []
        val_anns = []
        train_anns = []

        for img_id, assigned_fold in fold_assignments.items():
            img_info = image_by_id[img_id]
            img_anns = ann_by_image[img_id]

            if assigned_fold == fold:
                val_images.append(img_info)
                val_anns.extend(img_anns)
            else:
                train_images.append(img_info)
                train_anns.extend(img_anns)

        train_coco = {
            "images": sorted(train_images, key=lambda x: x["id"]),
            "annotations": train_anns,
            "categories": categories,
        }
        val_coco = {
            "images": sorted(val_images, key=lambda x: x["id"]),
            "annotations": val_anns,
            "categories": categories,
        }

        train_path = args.out / f"fold_{fold}_train.json"
        val_path = args.out / f"fold_{fold}_val.json"

        with open(train_path, "w") as f:
            json.dump(train_coco, f)
        with open(val_path, "w") as f:
            json.dump(val_coco, f)

        print(
            f"Fold {fold}: train={len(train_images)} images "
            f"({len(train_anns)} anns), "
            f"val={len(val_images)} images ({len(val_anns)} anns)"
        )

    print(f"\nWrote {args.k} folds to {args.out}/")


if __name__ == "__main__":
    main()
