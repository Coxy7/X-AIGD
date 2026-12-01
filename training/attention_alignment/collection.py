"""Select an alignment weight on the validation set and summarize held-out scores."""
from collections import defaultdict
import json
import math
from statistics import mean

from configs.attention_alignment import BENIGN_WEIGHTS, canonical_split

DEFAULT_SELECTION_METRIC = "balanced_accuracy"
DEFAULT_CHECKPOINT_ROLE = "best"
METRICS = ("balanced_accuracy", "fake_f1")
POLICY = ("method", "mask_source", "mask_manifest_sha256", "gradient_policy")
SAMPLES = ("manifest_sha256", "pool_sha256", "real_count", "fake_count", "dataset_revision",
           "manifest_reference_revision", "data_source", "threshold")


def read_score(path):
    row = json.loads(path.read_text())
    row["split"] = canonical_split(row["split"])
    return row


def choose(candidates, metric):
    """Pick the winning benign-region weight across all six candidate runs for one seed.

    Validates that all candidates share the same seed, method, mask source,
    gradient policy, checkpoint role, and validation split. Ties break toward
    the smaller benign-region weight.
    """
    if (len(candidates) != len(BENIGN_WEIGHTS)
            or {r["benign_weight"] for r in candidates} != set(BENIGN_WEIGHTS)):
        raise ValueError("Supply one validation score for each candidate benign-region weight")
    fields = ("seed", "checkpoint_role", *POLICY, *SAMPLES)
    if (len({tuple(r.get(k) for k in fields) for r in candidates}) != 1
            or candidates[0].get("seed") is None
            or any(r["split"] != "validation" or r["method"] not in {"artifact", "saliency", "custom"}
                   for r in candidates)):
        raise ValueError("Select within one seed, mask, gradient and checkpoint policy on the same validation pool")
    if candidates[0].get("checkpoint_role") == "final" and len({r["epoch"] for r in candidates}) != 1:
        raise ValueError("Final checkpoints must have the same training duration")
    for row in candidates:
        value = row.get(metric)
        if not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Expected a finite {metric} in [0, 1]")
    return max(candidates, key=lambda r: (r[metric], -r["benign_weight"]))


def select(paths, metric=DEFAULT_SELECTION_METRIC, checkpoint_role=DEFAULT_CHECKPOINT_ROLE):
    """Select the best benign-region weight from validation metrics.json files and print JSON."""
    rows = [read_score(path) for path in paths]
    # Old score files omitted the role. Keep an entirely legacy sweep usable
    # with its role unspecified, without assigning a checkpoint role.
    if checkpoint_role and any("checkpoint_role" in row for row in rows):
        if any("checkpoint_role" not in row for row in rows):
            raise ValueError("Cannot combine role-tagged and legacy untagged scores")
        rows = [row for row in rows if row["checkpoint_role"] == checkpoint_role]
    winner = choose(rows, metric)
    print(json.dumps({**winner, "selection_metric": metric}, indent=2))


def collect(paths, metric=DEFAULT_SELECTION_METRIC, checkpoint_role=DEFAULT_CHECKPOINT_ROLE):
    """Select per-seed benign-region weights on validation and aggregate test scores across seeds."""
    groups = defaultdict(list)
    samples = {}
    recipes = {}
    epochs = set()
    for path in paths:
        row = read_score(path)
        if "checkpoint_role" not in row:
            raise ValueError(f"Missing checkpoint role in {path}. Rescore or use select on the original validation records.")
        if row["checkpoint_role"] != checkpoint_role:
            continue
        if any(not isinstance(row.get(k), (int, float)) or not 0 <= row[k] <= 1
               for k in (*METRICS, "fake_precision", "fake_recall")):
            raise ValueError(f"Expected finite score fractions in {path}")
        split, method, seed = row["split"], row["method"], row["seed"]
        if seed is None or method not in {"baseline", "artifact", "saliency", "custom"}:
            raise ValueError(f"Missing or invalid training recipe in {path}")
        signature = tuple(row.get(k) for k in SAMPLES)
        if samples.setdefault(split, signature) != signature:
            raise ValueError(f"Inconsistent evaluation inputs for {split}")
        policy = tuple(row.get(k) for k in POLICY)
        if recipes.setdefault(method, policy) != policy:
            raise ValueError(f"Mixed masks or gradient policies for {method}")
        epochs.add(row["epoch"])
        groups[method, seed].append(row)
    if not groups or not samples.keys() - {"validation"}:
        raise ValueError(f"Supply benchmark and validation metrics for the {checkpoint_role} checkpoint policy")
    if checkpoint_role == "final" and len(epochs) != 1:
        raise ValueError("Cannot average final checkpoints with different training durations")
    all_seeds = {seed for _, seed in groups}
    selected = []
    for (method, seed), rows in sorted(groups.items()):
        validation = [r for r in rows if r["split"] == "validation"]
        if method == "baseline":
            if len(validation) != 1 or validation[0]["benign_weight"] is not None:
                raise ValueError(f"Expected one no-alignment validation score for seed {seed}")
            winner = validation[0]
        else:
            winner = choose(validation, metric)
        scores = [r for r in rows if r["checkpoint_sha256"] == winner["checkpoint_sha256"]]
        if (len(scores) != len(samples) or {r["split"] for r in scores} != samples.keys()
                or any((r["epoch"], r["benign_weight"]) != (winner["epoch"], winner["benign_weight"]) for r in scores)):
            raise ValueError(f"Missing, duplicate or inconsistent selected scores for {method} seed {seed}")
        selected.append({**{k: winner.get(k) for k in (*POLICY, "seed", "epoch", "benign_weight", "checkpoint_sha256")},
                         "scores": {r["split"]: {k: r[k] for k in (*METRICS, "fake_precision", "fake_recall")}
                                    for r in scores}})
    averages = {}
    for method in sorted(recipes):
        runs = [r for r in selected if r["method"] == method]
        if {r["seed"] for r in runs} != all_seeds:
            raise ValueError("Each method must cover the same seeds")
        averages[method] = {s: {k: mean(r["scores"][s][k] for r in runs)
                                for k in (*METRICS, "fake_precision", "fake_recall")} for s in sorted(samples)}
    external = ("synthbuster", "chameleon", "community_forensics")
    benchmark_means = {
        test: {method: {k: mean(per_split[s][k] for s in (test, *external)) for k in METRICS}
               for method, per_split in averages.items()}
        for test in ("test",) if {test, *external} <= samples.keys()}
    return dict(checkpoint_role=checkpoint_role, selection_metric=metric, units="fraction",
                datasets={s: dict(zip(SAMPLES, sig)) for s, sig in samples.items()},
                selected=selected, seed_means=averages, four_benchmark_means=benchmark_means)
