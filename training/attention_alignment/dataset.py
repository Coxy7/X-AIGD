"""Load the prepared detector training, validation and test splits."""

import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset

from configs.attention_alignment import canonical_split, image_transform

MANIFEST_DIR = Path(__file__).resolve().parent / "manifests"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sample_key(row):
    return row["generator"], row["uid"]


def local_path(root, field):
    path = Path(field)
    if not field or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a nonempty path relative to the CSV directory {root} "
                         f"with no '..' components, got {field!r}")
    return root / path


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Unable to decode {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class BenchmarkDataset(Dataset):
    """Evaluate an independently obtained benchmark in manifest row order.

    Expects a CSV with columns `uid,generator,label,image_path` (and optional
    zero-based `index`). Real images use generator='real' and label=0;
    generated images use the generator name and label=1.
    """

    def __init__(self, manifest):
        self.root = Path(manifest).parent
        self.rows = read_rows(manifest)
        if not self.rows or not {"uid", "generator", "label", "image_path"} <= self.rows[0].keys():
            raise ValueError("Benchmark CSV requires uid, generator, label and image_path")
        for i, row in enumerate(self.rows):
            if (row["label"] not in {"0", "1"} or not row["uid"] or not row["generator"]
                    or not row["image_path"] or int(row.get("index", i)) != i
                    or int(row["label"]) != int(row["generator"] != "real")):
                raise ValueError(f"Invalid sample in benchmark manifest at index {i}")
        self.transform = image_transform("test")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = read_rgb(self.root / row["image_path"])
        return row["uid"], row["generator"], self.transform(image=image)["image"], int(row["label"])


class PreparedDataset(Dataset):
    """Load a prepared X-AIGD split and align it with the bundled seed/evaluation manifests.

    Supported roles:
    - 'train' / 'checkpoint_validation': per-seed subsets of `prepared/train/pool.csv`
      (returns uid, generator, image, mask, label).
    - 'validation' / 'test': held-out pools in `prepared/{validation,test}/pool.csv`
      (returns uid, generator, image, label).
    """

    def __init__(self, root, role, *, seed=None, manifest_dir=MANIFEST_DIR, mask_manifest=None):
        role = canonical_split(role)
        training = role in {"train", "checkpoint_validation"}
        if not training and role not in {"validation", "test"}:
            raise ValueError(f"Unknown sample role: {role}")
        self.root = Path(root) / ("train" if training else role)
        if role == "validation" and not self.root.exists():
            legacy_root = Path(root) / "val_new"
            if legacy_root.is_dir():
                self.root = legacy_root
        pool = read_rows(self.root / "pool.csv")
        by_key = {sample_key(r): r for r in pool}
        if len(by_key) != len(pool):
            raise ValueError(f"Duplicate sample IDs in {self.root}")
        self.mask_root = self.root
        if mask_manifest is not None:
            if not training:
                raise ValueError("An alignment mask manifest applies only to the training pool")
            mask_manifest = Path(mask_manifest)
            masks = read_rows(mask_manifest)
            if not masks or not {"generator", "uid", "mask_path"} <= masks[0].keys():
                raise ValueError("Mask manifest must have generator, uid and mask_path columns")
            mask_rows = {sample_key(r): r for r in masks}
            expected = {key for key in by_key if key[0] != "real"}
            if len(mask_rows) != len(masks) or mask_rows.keys() != expected:
                raise ValueError("Mask manifest must contain exactly one row per fake training-pool image")
            self.mask_root = mask_manifest.parent
            for key, row in mask_rows.items():
                path = local_path(self.mask_root, row["mask_path"])
                if not path.is_file():
                    raise FileNotFoundError(f"Missing alignment mask for {key}: {path}")
                if "mask_sha256" in row:
                    with path.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != row["mask_sha256"]:
                            raise ValueError(f"Mask checksum mismatch for {key}: {path}")
                by_key[key]["mask_path"] = row["mask_path"]
        if training:
            manifest = read_rows(Path(manifest_dir) / "main_training_by_seed.csv")
            listed = [r for r in manifest if int(r["seed"]) == seed]
            ordered = sorted(listed, key=lambda r: int(r["pool_index"]))
            if [sample_key(r) for r in pool] != [sample_key(r) for r in ordered]:
                raise ValueError(f"Prepared training pool differs from the manifest for seed {seed}")
            selected = sorted((r for r in listed if r["role"] == role),
                              key=lambda r: int(r["subset_position"]))
            self.rows = [by_key[sample_key(r)] for r in selected]
        else:
            manifest = read_rows(Path(manifest_dir) / "main_evaluation.csv")
            selected = sorted((r for r in manifest if canonical_split(r["role"]) == role),
                              key=lambda r: int(r["historical_position"]))
            if [sample_key(r) for r in pool] != [sample_key(r) for r in selected]:
                raise ValueError(f"Prepared {role} pool differs from the evaluation manifest")
            self.rows = pool
        if not self.rows:
            raise ValueError(f"No samples for {role}, seed {seed}")
        stage = role if training else "test"
        self.transforms = {fake: image_transform(stage, fake) for fake in (False, True)}
        self.training = training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        fake = row["generator"] != "real"
        path = local_path(self.root, row["image_path"])
        image = read_rgb(path)
        if not self.training:
            return row["uid"], row["generator"], self.transforms[fake](image=image)["image"], int(fake)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        if fake:
            path = local_path(self.mask_root, row["mask_path"])
            raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if raw is None or raw.shape != mask.shape:
                raise ValueError(f"Unreadable mask or image/mask size mismatch: {path}")
            mask = (raw > 0).astype(np.uint8)
        transformed = self.transforms[fake](image=image, mask=mask)
        return row["uid"], row["generator"], transformed["image"], transformed["mask"], int(fake)
