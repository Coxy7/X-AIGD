"""Evaluate a detector, select an alignment weight on the validation set, or summarize benchmark scores."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile

import cv2
import torch
from torch.utils.data import DataLoader

from collection import DEFAULT_CHECKPOINT_ROLE, DEFAULT_SELECTION_METRIC, METRICS, collect, select
from configs.attention_alignment import canonical_split
from dataset import BenchmarkDataset, MANIFEST_DIR, PreparedDataset
from model import Detector


def score(args):
    split = canonical_split(args.split)
    device = torch.device(args.device)
    if args.benchmark_manifest:
        dataset = BenchmarkDataset(args.benchmark_manifest)
        manifest = pool = args.benchmark_manifest
        source = {"parquet_source": "external_manifest"}
    else:
        dataset = PreparedDataset(args.data_dir, split, manifest_dir=args.manifest_dir)
        manifest = args.manifest_dir / "main_evaluation.csv"
        pool = dataset.root / "pool.csv"
        provenance = args.data_dir / "provenance.json"
        source = json.loads(provenance.read_text()) if provenance.is_file() else {}
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new evaluation directory: {args.output_dir}")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if (args.checkpoint_role == "final" and "epochs" in checkpoint.get("recipe", {})
            and checkpoint["epoch"] + 1 != checkpoint["recipe"]["epochs"]):
        raise ValueError("Final checkpoint epoch differs from the training recipe")
    detector = Detector(pretrained=False)
    detector.load_state_dict(checkpoint["model"], strict=True)
    detector.to(device).eval()
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
    counts = [[0, 0], [0, 0]]
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as tmp:
        output = Path(tmp) / "evaluation"
        output.mkdir()
        with (output / "predictions.csv").open("w", newline="") as stream, torch.inference_mode():
            writer = csv.writer(stream)
            columns = ("uid", "generator", "label", "fake_probability")
            writer.writerow((*columns, "index") if args.benchmark_manifest else columns)
            position = 0
            for uids, generators, images, labels in loader:
                probabilities = detector(images.to(device)).flatten().sigmoid().cpu().tolist()
                for uid, generator, label, probability in zip(uids, generators, labels.tolist(), probabilities):
                    if not math.isfinite(probability):
                        raise ValueError(f"Non-finite prediction for {generator}/{uid}")
                    counts[label][int(probability > 0.5)] += 1
                    row = (uid, generator, label, probability)
                    writer.writerow((*row, position) if args.benchmark_manifest else row)
                    position += 1
        (tn, fp), (fn, tp) = counts
        if not (tn + fp and fn + tp):
            raise ValueError("Balanced accuracy requires both real and fake examples")
        recipe = checkpoint.get("recipe", {})
        with manifest.open("rb") as stream:
            split_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        with args.checkpoint.open("rb") as stream:
            checkpoint_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        with pool.open("rb") as stream:
            pool_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        metrics = dict(checkpoint_role=args.checkpoint_role, pool_sha256=pool_sha,
                       dataset_revision=(source.get("manifest_reference_revision")
                                         if source.get("parquet_source") == "pinned_hub" else None),
                       manifest_reference_revision=source.get("manifest_reference_revision"),
                       data_source=source.get("parquet_source", "unspecified"),
                       threshold=0.5, tn=tn, fp=fp, fn=fn, tp=tp,
                       fake_precision=tp / (tp + fp) if tp + fp else 0.0, fake_recall=tp / (tp + fn),
                       split=split, epoch=checkpoint["epoch"] + 1,
                       seed=recipe.get("seed"), method=recipe.get("method"),
                       gradient_policy=recipe.get("gradient_policy"),
                       mask_source=recipe.get("mask_source", recipe.get("method")),
                       mask_manifest_sha256=recipe.get("mask_manifest_sha256"),
                       benign_weight=recipe.get("benign_weight"), real_count=tn + fp,
                       fake_count=fn + tp, balanced_accuracy=(tn / (tn + fp) + tp / (tp + fn)) / 2,
                       fake_f1=2 * tp / (2 * tp + fp + fn), manifest_sha256=split_sha,
                       checkpoint_sha256=checkpoint_sha)
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        output.rename(args.output_dir)
    print(json.dumps(metrics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser(
        "score",
        help="score a trained detector on a prepared split or external benchmark manifest",
    )
    inputs = evaluate.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--data-dir", type=Path,
                        help="prepared data directory created by prepare_data.py (for validation/test)")
    inputs.add_argument("--benchmark-manifest", type=Path,
                        help="ordered benchmark CSV with uid,generator,label,image_path (for external datasets)")
    evaluate.add_argument("--manifest-dir", type=Path, default=MANIFEST_DIR,
                          help="directory containing evaluation manifests (default: bundled manifests/)")
    evaluate.add_argument("--split", type=canonical_split, required=True,
                          help="X-AIGD validation or test (required --data-dir), or the external dataset name (required --benchmark-manifest)")
    checkpoints = evaluate.add_mutually_exclusive_group(required=True)
    checkpoints.add_argument("--run-dir", type=Path,
                             help=f"training output directory (loads {DEFAULT_CHECKPOINT_ROLE}_model.pth by default)")
    checkpoints.add_argument("--checkpoint", type=Path,
                             help="explicit trained detector checkpoint file (.pth)")
    evaluate.add_argument("--checkpoint-role", choices=("final", "best"),
                          help="checkpoint to load from --run-dir, or role label when scoring a renamed --checkpoint "
                               "(default: best with --run-dir)")
    evaluate.add_argument("--output-dir", type=Path, required=True,
                          help="new directory for predictions.csv and metrics.json")
    evaluate.add_argument("--batch-size", type=int, default=8,
                          help="evaluation batch size (default: %(default)s)")
    evaluate.add_argument("--workers", type=int, default=4,
                          help="DataLoader worker processes (default: %(default)s)")
    evaluate.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                          help="torch device for inference, e.g. cuda or cpu (default: %(default)s)")
    selection = commands.add_parser(
        "select",
        help="choose the benign-region weight among trained runs using validation metrics.json files",
    )
    selection.add_argument("metrics", type=Path, nargs="+",
                           help="validation metrics.json files for all six candidate benign-region weights")
    summary = commands.add_parser(
        "collect",
        help="select benign-region weights on validation and aggregate benchmark scores across seeds",
    )
    summary.add_argument("metrics", type=Path, nargs="+",
                         help="validation and benchmark metrics.json files produced by 'evaluate.py score'")
    for cmd in (selection, summary):
        cmd.add_argument("--selection-metric", choices=METRICS, default=DEFAULT_SELECTION_METRIC,
                         help="validation metric used to select benign-region weight lambda (default: %(default)s)")
        cmd.add_argument("--checkpoint-role", choices=("final", "best"), default=DEFAULT_CHECKPOINT_ROLE,
                         help="checkpoint role to include: best (highest checkpoint_validation) or final (last epoch) "
                              "(default: %(default)s)")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.command == "score":
        if not args.split.strip():
            parser.error("--split requires a nonempty dataset name")
        if bool(args.data_dir) != (args.split in {"validation", "test"}):
            parser.error("Use --data-dir for validation/test and --benchmark-manifest for external splits")
        if args.run_dir:
            args.checkpoint_role = args.checkpoint_role or DEFAULT_CHECKPOINT_ROLE
            args.checkpoint = args.run_dir / f"{args.checkpoint_role}_model.pth"
        else:
            known = {"best_model.pth": "best", "final_model.pth": "final"}.get(args.checkpoint.name)
            if known and args.checkpoint_role and args.checkpoint_role != known:
                parser.error("Checkpoint role conflicts with the checkpoint filename")
            args.checkpoint_role = args.checkpoint_role or known or "explicit"
        score(args)
    elif args.command == "select":
        select(args.metrics, args.selection_metric, args.checkpoint_role)
    else:
        print(json.dumps(collect(args.metrics, args.selection_metric, args.checkpoint_role), indent=2))


if __name__ == "__main__":
    main()
