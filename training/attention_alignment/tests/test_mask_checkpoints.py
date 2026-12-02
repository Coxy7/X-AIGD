import hashlib
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.attention_alignment import BENIGN_WEIGHTS
from dataset import PreparedDataset
from collection import collect, select
from train import save_checkpoint


class MaskAndCheckpointTests(unittest.TestCase):
    def test_validation_reads_older_pool_and_manifest(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            legacy = root / "val_new"
            legacy.mkdir()
            (legacy / "pool.csv").write_text("generator,uid\nreal,photo\n")
            (root / "main_evaluation.csv").write_text(
                "role,historical_position,generator,uid\nval_new,0,real,photo\n")
            validation = PreparedDataset(root, "validation", manifest_dir=root)
            self.assertEqual(validation.root, legacy)
            self.assertEqual(validation.rows, [{"generator": "real", "uid": "photo"}])

            legacy.rename(root / "validation")
            validation = PreparedDataset(root, "val_new", manifest_dir=root)
            self.assertEqual(validation.root, root / "validation")

    def test_external_targets_follow_generator_and_uid_for_both_splits(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            train = root / "train"
            train.mkdir()
            masks = root / "saliency"
            masks.mkdir()
            pixels = np.zeros((32, 32), np.uint8)
            cv2.imwrite(str(train / "image.png"), pixels)
            cv2.imwrite(str(masks / "foreground.png"), pixels + 255)
            cv2.imwrite(str(masks / "empty.png"), pixels)
            (train / "pool.csv").write_text(
                "generator,uid,image_path,mask_path\na,same,image.png,image.png\nb,same,image.png,image.png\n"
            )
            (root / "main_training_by_seed.csv").write_text(
                "seed,role,pool_index,subset_position,generator,uid\n"
                "1,train,0,0,a,same\n1,checkpoint_validation,1,0,b,same\n"
            )
            manifest = masks / "masks.csv"
            header = "generator,uid,mask_path,mask_sha256\n"
            fg = hashlib.sha256((masks / "foreground.png").read_bytes()).hexdigest()
            bg = hashlib.sha256((masks / "empty.png").read_bytes()).hexdigest()
            rows = f"b,same,empty.png,{bg}\na,same,foreground.png,{fg}\n"
            manifest.write_text(header + rows)
            for role, expected in (("train", 1), ("checkpoint_validation", 0)):
                data = PreparedDataset(root, role, seed=1, manifest_dir=root, mask_manifest=manifest)
                self.assertTrue((data[0][3] == expected).all())
            original = PreparedDataset(root, "train", seed=1, manifest_dir=root)
            self.assertTrue((original[0][3] == 0).all())
            for text, message in ((rows.replace(fg, bg), "checksum"),
                                  (rows + rows, "one row"), (rows.splitlines()[0], "one row")):
                manifest.write_text(header + text)
                with self.assertRaisesRegex(ValueError, message):
                    PreparedDataset(root, "train", seed=1, manifest_dir=root, mask_manifest=manifest)

    def test_both_checkpoint_formats_preserve_identical_predictions(self):
        model = torch.nn.Linear(3, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        x = torch.ones(2, 3)
        model(x).sum().backward()
        optimizer.step()
        recipe = {"method": "saliency", "mask_manifest_sha256": "example"}
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.pth"
            for fmt in ("full", "weights"):
                save_checkpoint(path, model, optimizer, 19, recipe, checkpoint_format=fmt)
                state = torch.load(path, map_location="cpu", weights_only=True)
                self.assertEqual(state["epoch"], 19)
                self.assertEqual(state["recipe"], recipe)
                if fmt == "full":
                    self.assertTrue(state["opt"]["state"])
                else:
                    self.assertEqual(set(state), {"model", "epoch", "recipe"})
                reloaded = torch.nn.Linear(3, 1)
                reloaded.load_state_dict(state["model"], strict=True)
                torch.testing.assert_close(reloaded(x), model(x), rtol=0, atol=0)

    def test_select_keeps_saliency_and_artifact_sweeps_separate(self):
        with TemporaryDirectory() as temporary:
            paths = []
            for weight in BENIGN_WEIGHTS:
                row = dict(method="saliency", seed=1, gradient_policy="synchronized", split="validation",
                           manifest_sha256="pool", mask_manifest_sha256="masks",
                           real_count=3, fake_count=5, benign_weight=weight, balanced_accuracy=weight,
                           fake_f1=1.0 if weight in (0.2, 0.4) else 0.0, checkpoint_role="best",
                           epoch=5 + int(weight * 10), checkpoint_sha256=str(weight),
                           fake_precision=0.5, fake_recall=0.5)
                path = Path(temporary) / f"{weight}.json"
                # Older score files used val_new for the same validation split.
                path.write_text(json.dumps({**row, "split": "val_new"} if weight == 1.0 else row))
                paths.append(path)
            stdout = StringIO()
            with redirect_stdout(stdout):
                select(paths)
            self.assertEqual(json.loads(stdout.getvalue())["benign_weight"], 1.0)
            self.assertEqual(json.loads(stdout.getvalue())["split"], "validation")
            stdout = StringIO()
            with redirect_stdout(stdout):
                select(paths, "fake_f1")
            self.assertEqual(json.loads(stdout.getvalue())["benign_weight"], 0.2)
            winner = json.loads(paths[1].read_text())
            test_path = Path(temporary) / "test.json"
            test_path.write_text(json.dumps({**winner, "split": "test"}))
            with self.assertRaises(ValueError):
                collect([*paths, test_path])
            result = collect([*paths, test_path], metric="fake_f1")
            self.assertEqual(result["selected"][0]["epoch"], 7)
            self.assertEqual(result["selected"][0]["checkpoint_sha256"], str(0.2))
            test_path.write_text(json.dumps({**row, "split": "test"}))
            result = collect([*paths, test_path])
            self.assertEqual(result["checkpoint_role"], "best")
            self.assertEqual(result["selection_metric"], "balanced_accuracy")
            self.assertEqual(set(result["selected"][0]["scores"]), {"validation", "test"})
            self.assertEqual(result["selected"][0]["benign_weight"], 1.0)
            for change in ({"method": "artifact"}, {"mask_manifest_sha256": "other"}):
                paths[-1].write_text(json.dumps({**row, **change}))
                with self.assertRaises(ValueError):
                    select(paths)
