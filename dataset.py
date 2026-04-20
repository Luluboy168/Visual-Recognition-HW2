from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class DigitDetectionDataset(Dataset):

    def __init__(
        self,
        img_dir: str | Path,
        ann_file: str | Path,
        transform: Callable | None = None,
    ) -> None:
        self.img_dir = Path(img_dir)
        self.transform = transform
        with open(ann_file, "r") as f:
            coco = json.load(f)

        self.images: list[dict[str, Any]] = sorted(
            coco["images"], key=lambda img: img["id"]
        )

        self.ann_by_image_id: dict[
            int, list[dict[str, Any]]
        ] = defaultdict(list)
        for ann in coco["annotations"]:
            self.ann_by_image_id[ann["image_id"]].append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[Image.Image, dict[str, Any]]:
        img_info = self.images[idx]
        image_id = img_info["id"]

        img = Image.open(self.img_dir / img_info["file_name"]).convert("RGB")

        anns_raw = self.ann_by_image_id[image_id]
        bboxes = [a["bbox"] for a in anns_raw]
        category_ids = [a["category_id"] - 1 for a in anns_raw]

        if self.transform is not None and bboxes:
            np_img = np.array(img)
            transformed = self.transform(
                image=np_img, bboxes=bboxes, category_ids=category_ids
            )
            img = Image.fromarray(transformed["image"])
            bboxes = list(transformed["bboxes"])
            category_ids = list(transformed["category_ids"])

        annotations = [
            {
                "bbox": list(bbox),
                "category_id": int(cat),
                "area": float(bbox[2] * bbox[3]),
                "iscrowd": 0,
            }
            for bbox, cat in zip(bboxes, category_ids)
        ]

        target = {"image_id": image_id, "annotations": annotations}
        return img, target


class DigitTestDataset(Dataset):
    """Test split — images only, no annotations."""

    def __init__(self, img_dir: str | Path) -> None:
        self.img_dir = Path(img_dir)
        self.files: list[Path] = sorted(
            self.img_dir.glob("*.png"), key=lambda p: int(p.stem)
        )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[Image.Image, int]:
        path = self.files[idx]
        image_id = int(path.stem)
        img = Image.open(path).convert("RGB")
        return img, image_id


if __name__ == "__main__":
    DATA_ROOT = Path(".data")

    train_ds = DigitDetectionDataset(
        img_dir=DATA_ROOT / "train",
        ann_file=DATA_ROOT / "train.json",
    )
    print(f"train: {len(train_ds)} images")

    img, target = train_ds[0]
    print(f"first sample: image={img!r} target_keys={list(target)}")
    print(
        f"image_id={target['image_id']} "
        f"num_anns={len(target['annotations'])} "
        "first_ann="
        f"{target['annotations'][0] if target['annotations'] else None}"
    )

    valid_ds = DigitDetectionDataset(
        img_dir=DATA_ROOT / "valid",
        ann_file=DATA_ROOT / "valid.json",
    )
    print(f"valid: {len(valid_ds)} images")

    test_ds = DigitTestDataset(img_dir=DATA_ROOT / "test")
    _, first_id = test_ds[0]
    print(f"test: {len(test_ds)} images, first id={first_id}")
