"""Prepare the training, validation and test images for the X-AIGD detector."""

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from configs.attention_alignment import canonical_split


REPO_ID = "Coxy7/X-AIGD"
REVISION = "92180f32030507ab54a40d6f1b88f39d6cec8178"
REAL_METADATA_SHA256 = "a9f3c390d146e357b0b2ca907cf5030cea1631329efc4b68af05d61d59e38feb"
MANIFESTS = Path(__file__).with_name("manifests")
SOURCE_SPLITS = {
    "train": "labeled_train",
    "validation": "unlabeled_train",
    "test": "labeled_test",
}
POOL_COUNTS = {"train": (918, 918), "validation": (1000, 4998), "test": (1290, 2419)}
VALIDATION_EXCLUDED_POSITIONS = {4013, 4363}
SUBSET_COUNTS = {"train": 1652, "checkpoint_validation": 183, "unused_rounding": 1}
TRAIN_GENERATORS = (
    "real", "Lumina_Next-raw", "PA_alpha-raw", "SD_1.4-raw",
    "SD_1.5_realistic_vision-raw", "SD_3-raw",
)
CATEGORY_DIRS = {
    "high-level-semantics": "high-level",
    "cognitive-level-commonsense": "commonsense",
    "cognitive-level-physics": "physical-law",
    "low-level-texture": "low-level-texture",
    "low-level-edge_shape": "low-level-distortion",
    "low-level-color": "low-level-color",
    "low-level-symbol": "low-level-text",
}
IMAGE_SUFFIX = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
SAFE_COMPONENT = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\Z")
POOL_FIELDS = ("position", "generator", "uid", "source_split", "image_path", "mask_path", "encoded_image_sha256")


@dataclass(frozen=True)
class Sample:
    generator: str
    uid: str
    source_split: str

    @property
    def key(self):
        return self.generator, self.uid


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def sample_from_row(row, pool):
    sample = Sample(row["generator"], row["uid"], row["source_split"])
    if not all(SAFE_COMPONENT.fullmatch(value) for value in sample.key):
        raise ValueError(f"Invalid sample key in {pool}: {sample.key!r}")
    expected_split = "real" if sample.generator == "real" else SOURCE_SPLITS[pool]
    if sample.source_split != expected_split:
        raise ValueError(f"Unexpected source for {pool} sample {sample.key}: {sample.source_split}")
    return sample


def read_training_pool():
    import torch

    pool = {}
    subsets = defaultdict(dict)
    for row in csv_rows(MANIFESTS / "main_training_by_seed.csv"):
        seed, position, index = map(int, (row["seed"], row["subset_position"], row["pool_index"]))
        sample = sample_from_row(row, "train")
        prior = pool.setdefault(index, sample)
        if prior != sample:
            raise ValueError(f"Training pool index {index} has conflicting samples: {prior.key}, {sample.key}")
        subset = subsets[seed, row["role"]]
        if position in subset:
            raise ValueError(f"Duplicate subset position for seed {seed}, {row['role']}: {position}")
        subset[position] = index

    size = sum(SUBSET_COUNTS.values())
    if sorted(pool) != list(range(size)):
        raise ValueError("Training pool indices must cover the complete zero-based index range")
    expected_subsets = {(seed, role) for seed in range(1, 11) for role in SUBSET_COUNTS}
    if subsets.keys() != expected_subsets:
        raise ValueError("Training manifest must include all three roles for seeds 1 to 10")
    for seed in range(1, 11):
        perm = torch.randperm(size, generator=torch.Generator(device="cpu").manual_seed(seed), device="cpu").tolist()
        offset = 0
        for role, count in SUBSET_COUNTS.items():
            expected = dict(enumerate(perm[offset : offset + count]))
            if subsets[seed, role] != expected:
                raise ValueError(f"Training manifest {role} indices disagree with CPU torch.randperm for seed {seed}")
            offset += count
    return [(position, pool[position]) for position in range(size)]


def read_pools(requested):
    pools = {canonical_split(pool): [] for pool in requested}
    if "train" in pools:
        pools["train"] = read_training_pool()
    if pools.keys() - {"train"}:
        for row in csv_rows(MANIFESTS / "main_evaluation.csv"):
            role = canonical_split(row["role"])
            if role in pools and role != "train":
                pools[role].append((int(row["historical_position"]), sample_from_row(row, role)))
    for pool, rows in pools.items():
        rows.sort(key=lambda row: row[0])
        positions = [position for position, _ in rows]
        expected = list(range(sum(POOL_COUNTS[pool]) + (2 if pool == "validation" else 0)))
        if pool == "validation":
            expected = [position for position in expected if position not in VALIDATION_EXCLUDED_POSITIONS]
        if positions != expected:
            raise ValueError(f"Unexpected, missing or duplicate positions in {pool} manifest")
        keys = Counter(sample.key for _, sample in rows)
        duplicates = sorted(key for key, count in keys.items() if count > 1)
        if duplicates:
            raise ValueError(f"Duplicate {pool} manifest keys: {duplicates}")
        real = sum(sample.generator == "real" for _, sample in rows)
        if (real, len(rows) - real) != POOL_COUNTS[pool]:
            raise ValueError(f"Unexpected real/fake totals in {pool} manifest")
    return pools


def training_references(rows):
    expected = {sample.key: pos for pos, sample in rows if sample.generator != "real"}
    refs = {}
    for row in csv_rows(MANIFESTS / "main_training_reference_sha256.csv"):
        key = row["generator"], row["uid"]
        if key in refs or expected.get(key) != int(row["pool_index"]):
            raise ValueError(f"Unexpected or duplicate training checksum row: {key}")
        refs[key] = row
    if refs.keys() != expected.keys():
        raise ValueError(f"Missing training checksum rows: {sorted(expected.keys() - refs.keys())}")
    return refs


def real_checksums(path, required):
    if hashlib.sha256(path.read_bytes()).hexdigest() != REAL_METADATA_SHA256:
        raise ValueError(f"Real-image metadata SHA-256 disagrees with the pinned Hub file: {path}")
    checksums = {}
    for row in csv_rows(path):
        uid = row["uid"]
        if uid not in required:
            continue
        if uid in checksums:
            raise ValueError(f"Duplicate UID in real-image checksum metadata: {uid}")
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError(f"Invalid SHA-256 for real image {uid}")
        checksums[uid] = row["sha256"]
    if missing := required - checksums.keys():
        raise ValueError(f"Missing real-image metadata for {len(missing)} UIDs: {', '.join(sorted(missing))}")
    return checksums


def index_real_images(roots, required):
    matches = defaultdict(set)
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Real-image directory does not exist: {root}")
        for path in root.rglob("*"):
            if (path.stem in required and path.suffix.lower() in {"", ".jpg", ".jpeg", ".png", ".webp"}
                    and path.is_file()):
                matches[path.stem].add(path.absolute())
    missing = sorted(required - matches.keys())
    duplicates = {uid: sorted(str(path) for path in paths) for uid, paths in matches.items() if len(paths) > 1}
    if missing or duplicates:
        raise ValueError(f"Real images: {len(missing)} missing UIDs {missing}, "
                         f"{len(duplicates)} duplicate UIDs {dict(sorted(duplicates.items()))}")
    return {uid: next(iter(paths)) for uid, paths in matches.items()}


def local_shards(directory, split):
    if not directory.is_dir():
        raise ValueError(f"Parquet directory does not exist: {directory}")
    packed = []
    shards = []
    pattern = re.compile(rf"{split}-\d+-of-\d+\.parquet\Z")
    for root in (directory, directory / "data"):
        path = root / f"{split}.parquet"
        if path.is_file():
            packed.append(path)
        shards.extend(path for path in root.glob(f"{split}-*.parquet") if pattern.fullmatch(path.name))
    if len(packed) > 1 or (packed and shards):
        raise ValueError(f"Ambiguous {split} input. Supply a single packed file or just its shards")
    if not (packed or shards):
        raise ValueError(f"No Parquet input for {split} in {directory} or its data subdirectory")
    return sorted(packed or shards)


class FakeSource:
    def __init__(self, directory, cache_dir, real_metadata):
        self.directory = directory
        self.cache_dir = cache_dir
        self.real_metadata = real_metadata
        self.filesystem = None

    def download(self, filename):
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(REPO_ID, filename, repo_type="dataset", revision=REVISION,
                                    cache_dir=self.cache_dir, token=False))

    def metadata(self):
        if self.real_metadata is not None:
            return self.real_metadata
        if self.directory is not None:
            path = self.directory / "real_image_metadata.csv"
            if path.is_file():
                return path
        return self.download("real_image_metadata.csv")

    def paths(self, split):
        if self.directory is not None:
            return local_shards(self.directory, split)
        if split != "unlabeled_train":
            return [self.download(f"data/{split}-00000-of-00001.parquet")]

        # Read the small key columns before fetching any image column chunks.
        from huggingface_hub import HfFileSystem

        self.filesystem = HfFileSystem(token=False)
        prefix = f"datasets/{REPO_ID}@{REVISION}/data"
        paths = [f"{prefix}/{split}-{index:05d}-of-00018.parquet" for index in range(18)]
        return paths

    @contextmanager
    def open(self, path):
        if isinstance(path, Path):
            with pq.ParquetFile(path, memory_map=True) as parquet:
                yield parquet
        else:
            with self.filesystem.open(path, "rb", cache_type="none") as remote:
                with pq.ParquetFile(remote, pre_buffer=True) as parquet:
                    yield parquet


def relevant_rows(parquet, wanted):
    generators_wanted = {generator for generator, _ in wanted}
    generator_column = next(index for index in range(len(parquet.schema))
                            if parquet.schema.column(index).path == "generator")
    for group in range(parquet.num_row_groups):
        stats = parquet.metadata.row_group(group).column(generator_column).statistics
        if stats is not None and stats.has_min_max:
            if not any(stats.min <= generator <= stats.max for generator in generators_wanted):
                continue
        rows = parquet.read_row_group(group, columns=["generator", "uid"], use_threads=False)
        generators, uids = (column.to_pylist() for column in rows.columns)
        matches = {index: key for index, key in enumerate(zip(generators, uids)) if key in wanted}
        if matches:
            yield group, matches


def iter_fake_rows(source, split, wanted, masks):
    for path in source.paths(split):
        print(f"Scanning {split} shard {Path(path).name}", flush=True)
        with source.open(path) as parquet:
            names = parquet.schema_arrow.names
            image_column = "image_bytes" if "image_bytes" in names else "image"
            columns = [image_column, "labels"] if masks else [image_column]
            required = {"generator", "uid", *columns}
            if missing := required - set(names):
                raise ValueError(f"Missing Parquet columns in {Path(path).name}: {sorted(missing)}")
            for group, matches in relevant_rows(parquet, wanted):
                start = 0
                for batch in parquet.iter_batches(
                    row_groups=[group], columns=columns, batch_size=16, use_threads=False,
                ):
                    end = start + batch.num_rows
                    for index in range(start, end):
                        key = matches.get(index)
                        if key is None:
                            continue
                        image = batch.column(0)[index - start].as_py()
                        if image_column == "image" and isinstance(image, dict):
                            image = image.get("bytes")
                        if not isinstance(image, bytes) or not image:
                            raise ValueError(f"Missing embedded image bytes for {split} {key}")
                        labels = batch.column(1)[index - start].as_py() if masks else None
                        yield key, image, labels
                    start = end


def image_details(image_bytes):
    with Image.open(io.BytesIO(image_bytes)) as image:
        suffix = IMAGE_SUFFIX.get(image.format)
        if suffix is None:
            raise ValueError(f"Unsupported encoded image format: {image.format}")
        size = image.size
        image.verify()
    return suffix, size


def image_path(pool, sample, suffix):
    prefix = Path("clean-image") if pool == "train" else Path()
    return prefix / sample.generator / f"{sample.uid}{suffix}"


def write_image(directory, relative, image_bytes):
    path = directory / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(image_bytes)


def save_mask(path, mask):
    if not cv2.imwrite(str(path), mask * 255):
        raise OSError(f"Could not write mask to {path}")


def write_masks(directory, sample, size, labels):
    if not isinstance(labels, list):
        raise ValueError(f"Expected a list of polygons for {sample.key}")
    width, height = size
    root = directory / "human-label-mask" / sample.generator
    directories = {label: root / name / sample.uid for label, name in CATEGORY_DIRS.items()}
    for path in directories.values():
        path.mkdir(parents=True)
    union = np.zeros((height, width), np.uint8)
    for index, annotation in enumerate(labels):
        category = directories.get(annotation["label"])
        if category is None:
            raise ValueError(f"Unknown polygon category for {sample.key}: {annotation['label']}")
        points = np.asarray(annotation["points"], dtype=np.float64)
        limits = np.iinfo(np.int32)
        if (points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2
                or not np.isfinite(points).all() or points.min() < limits.min or points.max() > limits.max):
            raise ValueError(f"Invalid polygon {index} for {sample.key}")
        mask = np.zeros_like(union)
        # Drawing one contour at a time preserves the union in overlapping regions.
        cv2.fillPoly(mask, [points.astype(np.int32)], 1, lineType=cv2.LINE_8)
        union |= mask
        save_mask(category / f"{index:05d}.png", mask)
    relative = Path("union-mask") / sample.generator / f"{sample.uid}.png"
    path = directory / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    save_mask(path, union)
    return relative, hashlib.sha256(union.tobytes()).hexdigest()


def pool_row(position, sample, relative, checksum, mask_path=None):
    return {
        "position": position,
        "generator": sample.generator,
        "uid": sample.uid,
        "source_split": sample.source_split,
        "image_path": relative.as_posix(),
        "mask_path": mask_path.as_posix() if mask_path is not None else "",
        "encoded_image_sha256": checksum,
    }


def write_pool(directory, pool, rows, source, real_paths, real_hashes, refs):
    report = {}
    wanted = {}
    for position, sample in rows:
        if sample.generator != "real":
            wanted[sample.key] = (position, sample)
            continue
        image = real_paths[sample.uid].read_bytes()
        checksum = hashlib.sha256(image).hexdigest()
        if checksum != real_hashes[sample.uid]:
            raise ValueError(f"Real image SHA-256 mismatch for {sample.uid}: {real_paths[sample.uid]}")
        suffix, _ = image_details(image)
        relative = image_path(pool, sample, suffix)
        write_image(directory, relative, image)
        report[sample.key] = pool_row(position, sample, relative, checksum)

    masks = pool == "train"
    duplicates = set()
    for key, image, labels in iter_fake_rows(source, SOURCE_SPLITS[pool], wanted, masks):
        if key in report:
            duplicates.add(key)
            continue
        position, sample = wanted[key]
        checksum = hashlib.sha256(image).hexdigest()
        suffix, size = image_details(image)
        mask_path = None
        if masks:
            ref = refs[key]
            if (checksum != ref["encoded_image_sha256"] or size != (int(ref["width"]), int(ref["height"]))
                    or not isinstance(labels, list) or len(labels) != int(ref["polygon_count"])):
                raise ValueError(f"Training image or annotation metadata disagrees with reference for {key}")
            mask_path, mask_checksum = write_masks(directory, sample, size, labels)
            if mask_checksum != ref["union_mask_uint8_01_sha256"]:
                raise ValueError(f"Training union mask SHA-256 mismatch for {key} with OpenCV {cv2.__version__}")
        relative = image_path(pool, sample, suffix)
        write_image(directory, relative, image)
        report[key] = pool_row(position, sample, relative, checksum, mask_path)

    missing = wanted.keys() - report.keys()
    if missing or duplicates:
        raise ValueError(f"{pool} fake images: {len(missing)} missing keys {sorted(missing)}, "
                         f"{len(duplicates)} duplicate keys {sorted(duplicates)}")
    ordered = [report[sample.key] for _, sample in rows]
    if masks:
        generator_rank = {generator: rank for rank, generator in enumerate(TRAIN_GENERATORS)}
        observed = sorted(ordered, key=lambda row: (generator_rank[row["generator"]], row["image_path"]))
        if ordered != observed:
            raise ValueError("Training pool order disagrees with the historical sorted image tree")
    with (directory / "pool.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=POOL_FIELDS)
        writer.writeheader()
        writer.writerows(ordered)


@contextmanager
def staged_output(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Choose a new directory")
    staged = output.with_name(f".{output.name}.prepare-data")
    staged.mkdir(mode=0o700)
    try:
        yield staged
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output appeared during conversion: {output}")
        staged.rename(output)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise


def convert(args):
    with staged_output(args.output.absolute()) as staged:
        pools = read_pools(args.pools)
        required = {sample.uid for rows in pools.values() for _, sample in rows if sample.generator == "real"}
        refs = training_references(pools["train"]) if "train" in pools else {}
        source = FakeSource(args.parquet_dir, args.cache_dir, args.real_metadata)
        paths = index_real_images(args.real_root, required)
        hashes = real_checksums(source.metadata(), required)
        for pool, rows in pools.items():
            print(f"Preparing {pool}", flush=True)
            write_pool(staged / pool, pool, rows, source, paths, hashes, refs)
            real, fake = POOL_COUNTS[pool]
            print(f"Verified {pool}: {real} real and {fake} fake images", flush=True)
        provenance = {
            "dataset": REPO_ID,
            "manifest_reference_revision": REVISION,
            "real_metadata_sha256": REAL_METADATA_SHA256,
            "parquet_source": "pinned_hub" if args.parquet_dir is None else "local_parquet",
            "pools": {pool: dict(zip(("real", "fake"), POOL_COUNTS[pool])) for pool in pools},
            "verified_real_images": len(required),
            "verified_reference_training_images_and_union_masks": len(refs),
        }
        if "train" in pools:
            provenance["mask_rasterizer_opencv_version"] = cv2.__version__
        (staged / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="new output directory for prepared splits and provenance.json")
    parser.add_argument("--real-root", action="append", type=Path, required=True,
                        help="directory containing UID-named real photos (repeat for multiple directories)")
    parser.add_argument("--pools", nargs="+", type=canonical_split, choices=tuple(SOURCE_SPLITS), default=["train"],
                        help="splits to prepare: train, validation, and/or test "
                             "(default: train; pass 'train validation test' for full experiments)")
    parser.add_argument("--parquet-dir", type=Path,
                        help="local directory of packed Parquets or Hub shards for offline conversion "
                             "(downloads from Hugging Face Hub if omitted)")
    parser.add_argument("--real-metadata", type=Path,
                        help="local copy of real_image_metadata.csv for offline conversion")
    parser.add_argument("--cache-dir", type=Path,
                        help="Hugging Face Hub cache directory for downloaded metadata and Parquet shards")
    args = parser.parse_args()
    try:
        convert(args)
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(1, f"Conversion failed: {exc}\n")
    print(f"Prepared {', '.join(dict.fromkeys(args.pools))} in {args.output}")


if __name__ == "__main__":
    main()
