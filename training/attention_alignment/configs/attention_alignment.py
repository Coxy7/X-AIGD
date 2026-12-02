"""Training configuration and image transforms for X-AIGD attention alignment."""

EPOCHS = 20                     # Total training epochs
FROZEN_EPOCHS = 5               # Stage 1: train linear detection head with frozen backbone
BATCH_PER_WORKER = 4            # Default per-GPU batch size (global batch size = 8 on 2 GPUs)
LEARNING_RATE = 1e-5            # AdamW learning rate
WEIGHT_DECAY = 0.01             # AdamW weight decay
MAX_GRAD_NORM = 1.0             # Global gradient-norm clipping threshold
ALIGNMENT_WEIGHT = 0.1          # Weight on the attention-alignment loss term
BENIGN_WEIGHTS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)  # Candidate benign-region weights (lambda)
IMAGE_SIZE = 518                # Input resolution (37 * 14 patches)
PATCH_SIZE = 14                 # ViT-B/14 patch size


def canonical_split(name):
    """Map the legacy validation split name ('val_new') to 'validation'."""
    return "validation" if name == "val_new" else name


def image_transform(stage, fake=False):
    """Build Albumentations preprocessing for train, checkpoint_validation, or test.

    Generated images (fake=True) receive random JPEG compression (quality 60-100)
    during training and checkpoint validation. All stages resize the shorter side
    to IMAGE_SIZE, crop (random + symmetry for train; center crop otherwise), and
    apply ImageNet normalization.
    """
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    if stage not in {"train", "checkpoint_validation", "test"}:
        raise ValueError(f"Unknown transform stage: {stage}")
    steps = []
    if fake and stage != "test":
        steps.append(A.ImageCompression(quality_range=(60, 100), p=1.0))
    steps.append(A.SmallestMaxSize(max_size=IMAGE_SIZE, p=1.0))
    if stage == "train":
        steps.extend([
            A.RandomCrop(height=IMAGE_SIZE, width=IMAGE_SIZE, p=1.0),
            A.SquareSymmetry(p=0.5),
        ])
    else:
        steps.append(A.CenterCrop(height=IMAGE_SIZE, width=IMAGE_SIZE, p=1.0))
    steps.extend([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    return A.Compose(steps)
