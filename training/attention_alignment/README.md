# Attention Alignment for X-AIGD

Training and evaluation code for the fine-tuning a DINOv2 ViT-B/14 detector via the proposed attention alignment method on X-AIGD labeled data.

- **Baseline** trains the detector with binary cross-entropy loss on real vs. AI-generated (fake) image labels.
- **Attention alignment** adds an attention-alignment loss that guides gradient-weighted attention rollout toward human-annotated artifact masks during training.
- Both detectors take only an RGB image at inference.

## Code Structure

```text
training/attention_alignment/
├── prepare_data.py               # Download/verify X-AIGD splits and rasterize artifact masks
├── train.py                      # Detector training (baseline or attention alignment)
├── evaluate.py                   # CLI to evaluate checkpoints, select lambda, and collect summaries
├── collection.py                 # Validation-based weight selection and multi-seed aggregation logic
├── model.py                      # DINOv2 backbone + linear detection head
├── grad_rollout.py               # Gradient attention rollout and patch target pooling
├── dataset.py                    # Loading prepared data splits
├── configs/attention_alignment.py # Training hyperparameters
├── benchmarks/                   # Image lists for the external benchmarks
├── manifests/                    # Fixed data splits
├── third_party/dinov2/           # Bundled subset of DINOv2 code with attention hooks
└── tests/                        # Unit tests
```

## Environment Setup

All commands in this guide assume you are inside `training/attention_alignment/`:

```bash
cd training/attention_alignment
```

This release was tested with Python 3.12.11. The code requires Python 3.11 or newer. First install a `torch==2.7.1` / `torchvision==0.22.1` build matching your CUDA version (see [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/#v271)), then install the remaining pinned dependencies:

```bash
# Example for Linux + CUDA 12.6
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

- **Backbone source:** The required DINOv2 modules and eager-attention hooks are bundled in [third_party/dinov2/](third_party/dinov2/UPSTREAM.json); no separate DINOv2 installation is needed.
- **Hardware reference:** The release was tested using two RTX 3090 GPUs with `--batch-size 4` per GPU (global batch size 8). On a single GPU, use `--batch-size 8` to match the global batch size.

## Data Preparation

### Step 1. Obtain the X-AIGD real images

Due to licensing, real photographs are not bundled in [Coxy7/X-AIGD](https://huggingface.co/datasets/Coxy7/X-AIGD) Parquet shards. To obtain the exact real images, please request access to [Coxy7/X-AIGD-real](https://huggingface.co/datasets/Coxy7/X-AIGD-real), and follow the instructions provided there. All real images should be placed in a single directory.

### Step 2. Prepare the X-AIGD data splits

Run the one-time converter with a new output directory:

```bash
python prepare_data.py \
    --real-root /path/to/uid-named-photos \
    --pools train validation test \
    --output prepared
```

- The converter reads [Coxy7/X-AIGD](https://huggingface.co/datasets/Coxy7/X-AIGD) from Hugging Face, downloads the required generated images and metadata, rasterizes the artifact polygons, and verifies checksums. Use `--cache-dir` to control the Hugging Face download cache.
- **Offline conversion:** Pass `--parquet-dir` (containing local Parquet files or `data/` shards) and `--real-metadata` (`real_image_metadata.csv`). See `python prepare_data.py --help`.
- **Disk usage & outputs:** All three prepared splits occupy ~14 GiB on disk (excluding download caches) and produce `prepared/{train,validation,test}/pool.csv`, images, rasterized masks (for `train`), and `prepared/provenance.json`.

#### Data splits & roles

The bundled manifests fix the exact image pools used across experiments:

| Split | Images | Role in the pipeline |
|---|---:|---|
| `train` | 918 real / 918 generated | Randomly split into **1,652** training images and **183** internal `checkpoint_validation` images (1 image unused due to rounding; split is determined by the seed). Within each run, `best_model.pth` is the first epoch attaining the highest `checkpoint_validation` balanced accuracy. |
| `validation` | 1,000 real / 4,998 generated | Held-out split used **after training** to select the benign-region weight $\lambda$. |
| `test` | 1,290 real / 2,419 generated | X-AIGD test set. |

### Step 3. Prepare the external benchmarks

Obtain [Synthbuster](https://zenodo.org/records/10066460) with its real photos from [RAISE-1k](https://loki.disi.unitn.it/RAISE/download.html), [Chameleon](https://github.com/shilinyan99/AIDE#-chameleon), and the [Community Forensics evaluation set](https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval). The [benchmark CSVs](benchmarks/) list the images used for each dataset.

The evaluator resolves each `image_path` relative to its CSV. Place or symlink your image directories at `benchmarks/synthbuster/`, `benchmarks/chameleon/`, and `benchmarks/community_forensics/` so the paths match. For example, the Community Forensics directory should contain `Firefly_Image2/real/` and `Firefly_Image2/generated/`. If your extracted layout or filenames differ, update only `image_path` to point to the corresponding local file. Use the same CSVs for every method and seed.

## Training and Evaluation

### Training recipe at a glance

- **Schedule:** 20 epochs total. Epochs 1–5 train only the linear detection head with a frozen backbone; epochs 6–20 unfreeze the backbone and enable the attention-alignment loss.
- **Pretrained weights:** `train.py` downloads pretrained DINOv2 ViT-B/14 weights automatically on first run, or loads a local copy via `--weights /path/to/dinov2_vitb14_pretrain.pth`.
- **Randomness:** `--seed` selects the fixed `train`/`checkpoint_validation` split and initializes RNGs; data augmentation RNGs are drawn independently for each run, so exact per-seed scores can vary.
- **Outputs & metrics:**
  - `train.py` writes `best_model.pth`, `final_model.pth`, and `metrics.jsonl` into a fresh `--output-dir`.
  - `evaluate.py score` writes `predictions.csv` (per-image probabilities) and `metrics.json` into a fresh `--output-dir`.
  - Generated images are the positive class (`label=1`, predicted generated when `fake_probability > 0.5`). JSON outputs report scores as fractions in `[0, 1]` using `fake_f1`, `fake_precision`, and `fake_recall`.

### Quick start: train and score a single model

To train and score a single artifact-alignment detector on 2 GPUs (or replace `torchrun ...` with `python train.py --batch-size 8 ...` on 1 GPU):

```bash
torchrun --standalone --nproc-per-node=2 train.py \
    --data-dir prepared \
    --method artifact \
    --seed 1 \
    --benign-weight 0.8 \
    --output-dir runs/quickstart/artifact-0.8

# Evaluate on the X-AIGD test split
python evaluate.py score \
    --data-dir prepared \
    --split test \
    --run-dir runs/quickstart/artifact-0.8 \
    --output-dir scores/quickstart/artifact-0.8/test

# Evaluate on the three external benchmarks
for benchmark in synthbuster chameleon community_forensics; do
    python evaluate.py score \
        --benchmark-manifest "benchmarks/$benchmark.csv" \
        --split "$benchmark" \
        --run-dir runs/quickstart/artifact-0.8 \
        --output-dir "scores/quickstart/artifact-0.8/$benchmark"
done
```

For the no-alignment baseline, use `--method baseline`, omit `--benign-weight`, and replace `artifact-0.8` with `baseline` in the run and score paths.

### Reproducing the main results

<details>
<summary>Show full instructions and commands</summary>

Each seed trains **7 models**: one baseline and six artifact-alignment models sweeping the benign-region weight $\lambda \in \{0.0, 0.2, 0.4, 0.6, 0.8, 1.0\}$ (`--benign-weight` scales alignment loss on patches with zero mask coverage).

```bash
seed=1
run="runs/seed-${seed}"
scores="scores/seed-${seed}"

# 1. Train and score baseline
torchrun --standalone --nproc-per-node=2 train.py \
    --data-dir prepared --method baseline --seed "$seed" --output-dir "$run/baseline"
for split in validation test; do
    python evaluate.py score --data-dir prepared --split "$split" \
        --run-dir "$run/baseline" --output-dir "$scores/baseline/$split"
done

# 2. Train six artifact-alignment candidates and score each on validation
for weight in 0.0 0.2 0.4 0.6 0.8 1.0; do
    torchrun --standalone --nproc-per-node=2 train.py \
        --data-dir prepared --method artifact --seed "$seed" \
        --benign-weight "$weight" --output-dir "$run/artifact-$weight"
    python evaluate.py score --data-dir prepared --split validation \
        --run-dir "$run/artifact-$weight" --output-dir "$scores/artifact-$weight/validation"
done

# 3. Select lambda on validation and score the selected model on the X-AIGD test
python evaluate.py select "$scores"/artifact-*/validation/metrics.json > "$scores/artifact-selected.json"
weight=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["benign_weight"])' "$scores/artifact-selected.json")
python evaluate.py score --data-dir prepared --split test \
    --run-dir "$run/artifact-$weight" --output-dir "$scores/artifact-$weight/test"

# 4. Score both models on all three external benchmarks
for benchmark in synthbuster chameleon community_forensics; do
    for model in baseline "artifact-$weight"; do
        python evaluate.py score --benchmark-manifest "benchmarks/$benchmark.csv" \
            --split "$benchmark" --run-dir "$run/$model" \
            --output-dir "$scores/$model/$benchmark"
    done
done

# 5. Collect per-benchmark scores and the four-benchmark mean
python evaluate.py collect "$scores"/*/*/metrics.json > "$scores/summary.json"
```

**Scaling to 10 seeds:** Run the block above once for each seed from 1 to 10, changing `seed=1` on the first line, then aggregate all seeds into a single summary:

```bash
python evaluate.py collect scores/seed-*/*/*/metrics.json > scores/summary.json
```

</details>

## DDP-Training Correction and Updated Results

In the original implementation, the attention-alignment trainer called `.backward()` twice (first for the attention gradients, then for the training loss) after a DDP forward pass, which could consume DDP's gradient synchronization before the optimizer-loss backward pass, due to ([PyTorch issue #47260](https://github.com/pytorch/pytorch/issues/47260)). This release corrects the intended behavior by computing attention gradients with `torch.autograd.grad` ([grad_rollout.py](grad_rollout.py)), leaving parameter-gradient synchronization to the training-loss backward pass. With gradient synchronization corrected, our reruns achieved higher performance for artifact alignment than that reported in the paper.

The table below reports 10-seed reruns after this fix following the paper setup. Each cell shows **balanced accuracy / F1-score (%)** averaged over seeds:

| Method | X-AIGD test | Synthbuster | Chameleon | Community Forensics |
|---|---:|---:|---:|---:|
| Baseline | 86.68 / 85.48 | 68.53 / 54.09 | 71.70 / 62.82 | 69.20 / 56.98 |
| Artifact alignment | 89.44 / 89.23 | 73.03 / 63.29 | 72.75 / 64.73 | 71.72 / 62.77 |

## Advanced Usage

<details>
<summary>Show instructions for custom evaluation, custom alignment masks, and other advanced options</summary>

### Evaluating on a custom dataset

Create an ordered CSV with one row per image. Include both real photos (`generator=real`, `label=0`) and generated images (generator name, `label=1`) so the evaluator can compute balanced accuracy. Image paths may be absolute or relative to the CSV’s directory. If you include an `index` column, number the rows consecutively from zero. For example, save the following as `benchmarks/my_dataset.csv`:

```csv
uid,generator,label,image_path
photo_001,real,0,images/photo_001.jpg
generated_001,my_generator,1,images/generated_001.png
```

Use `--split` to name the dataset in the results. Choose a distinct name for each custom dataset, such as `my_dataset`. The names `validation` and `test` refer to the prepared X-AIGD splits. To evaluate the detector from the quick start:

```bash
python evaluate.py score \
    --benchmark-manifest benchmarks/my_dataset.csv \
    --split my_dataset \
    --run-dir runs/quickstart/artifact-0.8 \
    --output-dir scores/quickstart/artifact-0.8/my_dataset
```

`predictions.csv` follows the manifest row order, and `metrics.json` contains the dataset scores. To include a custom dataset in a multi-seed summary, score it for the baseline and each validation-selected model using the same manifest and split name, then pass those metrics to `collect` alongside the existing results. The four-benchmark mean uses only the X-AIGD test, Synthbuster, Chameleon, and Community Forensics.

### Custom alignment masks

Replace `--method artifact` with `--method custom` and pass `--mask-manifest masks.csv`.

- Provide one row per generated image in the training pool with columns `generator,uid,mask_path` (and optional `mask_sha256`).
- Each `mask_path` must be relative to the CSV directory and cannot contain a `..` path component. Each mask must match its image dimensions. Nonzero pixels mark foreground; real images receive an all-zero mask automatically.

### Checkpoint, storage, and selection options

| Option | Default | Alternative & purpose |
|---|---|---|
| `--checkpoint-format` (`train.py`) | `weights` (~330 MiB, model weights, epoch, and recipe metadata) | `full` also saves AdamW state (~990 MiB after backbone fine-tuning) |
| `--checkpoint-role` (`evaluate.py`) | `best` (loads `best_model.pth`) | `final` evaluates/collects `final_model.pth` (pass to `score`, `select`, and `collect`) |
| `--selection-metric` (`evaluate.py`) | `balanced_accuracy` | `fake_f1` selects $\lambda$ by F1-score (pass to `select` and `collect`) |
| `--gradient-policy` (`train.py`) | `synchronized` (fixed DDP gradients) | `historical` reproduces the archived two-backward behavior for comparison |

Both formats support evaluation. Training starts a fresh run each time. The trainer does not currently support resuming an interrupted run from either format.

You can also pass an explicit `--checkpoint /path/to/model.pth` to `evaluate.py score` instead of `--run-dir` (specify `--checkpoint-role best|final` if the file was renamed and will be passed to `collect`). For full CLI details, run `--help` on `prepare_data.py`, `train.py`, or `evaluate.py` (`score`, `select`, `collect`).

</details>

## Acknowledgments

We adapted code from the following implementations and thank their authors for sharing their work.

- **Gradient Attention Rollout** (Gildenblat, 2020). [Article](https://jacobgil.github.io/deeplearning/vision-transformer-explainability); [Implementation](https://github.com/jacobgil/vit-explain)
- **DINOv2** (Oquab et al., 2023). [Paper](https://arxiv.org/abs/2304.07193); [Implementation](https://github.com/facebookresearch/dinov2/tree/4d83ffd4f4b39df112cef7ed7833de7ebf3a202e)
