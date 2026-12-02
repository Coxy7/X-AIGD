import csv
import hashlib
import io
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_data as data


def png():
    stream = io.BytesIO()
    Image.new("RGB", (9, 9), (123, 45, 67)).save(stream, format="PNG")
    return stream.getvalue()


class PrepareDataTests(unittest.TestCase):
    def test_release_manifest_order_and_totals(self):
        pools = data.read_pools(tuple(data.SOURCE_SPLITS))
        self.assertEqual({pool: len(rows) for pool, rows in pools.items()},
                         {"train": 1836, "validation": 5998, "test": 3709})
        self.assertEqual(len(data.training_references(pools["train"])), 918)
        omitted = set(range(6000)) - {position for position, _ in pools["validation"]}
        self.assertEqual(omitted, {4013, 4363})
        for pool, rows in pools.items():
            counts = Counter(sample.source_split for _, sample in rows)
            self.assertEqual((counts["real"], counts[data.SOURCE_SPLITS[pool]]), data.POOL_COUNTS[pool])

    def test_reads_packed_and_hub_arrow_schemas(self):
        image = png()
        wanted = {("generator", "chosen")}
        for public in (True, False):
            with self.subTest(public=public), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                columns = {"generator": ["generator", "other"], "uid": ["chosen", "discarded"]}
                if public:
                    path = directory / "data" / "unlabeled_train-00000-of-00001.parquet"
                    path.parent.mkdir()
                    columns["image"] = [{"bytes": image, "path": None}, {"bytes": None, "path": "ignored"}]
                else:
                    path = directory / "unlabeled_train.parquet"
                    columns["image_bytes"] = [image, None]
                pq.write_table(pa.table(columns), path, row_group_size=1)
                source = data.FakeSource(directory, None, None)
                rows = list(data.iter_fake_rows(source, "unlabeled_train", wanted, masks=False))
                self.assertEqual(rows, [(('generator', 'chosen'), image, None)])

    def test_overlapping_shapes_and_empty_masks(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            label = "high-level-semantics"
            first = [[1.9, 1.9], [5.9, 1.9], [5.9, 5.9], [1.9, 5.9]]
            second = [[3.9, 3.9], [7.9, 3.9], [7.9, 7.9], [3.9, 7.9]]
            sample = data.Sample("generator", "overlap", "labeled_train")
            relative, checksum = data.write_masks(directory, sample, (9, 9), [
                {"label": label, "points": first}, {"label": label, "points": second},
            ])
            expected = np.zeros((9, 9), np.uint8)
            expected[1:6, 1:6] = 1
            expected[3:8, 3:8] = 1
            observed = cv2.imread(str(directory / relative), cv2.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(observed, expected * 255)
            self.assertEqual(checksum, hashlib.sha256(expected.tobytes()).hexdigest())
            mask_root = directory / "human-label-mask" / "generator"
            self.assertEqual(len(list((mask_root / "high-level" / "overlap").glob("*.png"))), 2)
            self.assertEqual({path.name for path in mask_root.iterdir()}, set(data.CATEGORY_DIRS.values()))
            empty = data.Sample("generator", "empty", "labeled_train")
            relative, checksum = data.write_masks(directory, empty, (9, 9), [])
            observed = cv2.imread(str(directory / relative), cv2.IMREAD_GRAYSCALE)
            self.assertFalse(observed.any())
            self.assertEqual(checksum, hashlib.sha256(bytes(81)).hexdigest())

    def test_preserves_manifest_order_and_image_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            image = png()
            source = data.FakeSource(directory, None, None)
            pq.write_table(pa.table({"generator": ["fake", "fake"], "uid": ["b", "a"],
                                     "image_bytes": [image, image]}), directory / "unlabeled_train.parquet")
            output = directory / "converted"
            rows = [(3, data.Sample("fake", "a", "unlabeled_train")),
                    (5, data.Sample("fake", "b", "unlabeled_train"))]
            data.write_pool(output, "validation", rows, source, {}, {}, {})
            with (output / "pool.csv").open(newline="", encoding="utf-8") as stream:
                report = list(csv.DictReader(stream))
            self.assertEqual([(row["position"], row["uid"]) for row in report], [("3", "a"), ("5", "b")])
            for row in report:
                self.assertEqual((output / row["image_path"]).read_bytes(), image)
                self.assertEqual(row["encoded_image_sha256"], hashlib.sha256(image).hexdigest())
                self.assertEqual(row["mask_path"], "")

    def test_missing_duplicates_and_failed_output_are_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            image = png()
            source = data.FakeSource(directory, None, None)
            pq.write_table(pa.table({"generator": ["fake", "fake"], "uid": ["a", "a"],
                                     "image_bytes": [image, image]}), directory / "unlabeled_train.parquet")
            rows = [(0, data.Sample("fake", "a", "unlabeled_train")),
                    (1, data.Sample("fake", "b", "unlabeled_train"))]
            output = directory / "converted"
            with self.assertRaisesRegex(ValueError, r"1 missing keys .*1 duplicate keys"):
                with data.staged_output(output) as stage:
                    data.write_pool(stage, "validation", rows, source, {}, {}, {})
            self.assertFalse(output.exists())
            self.assertFalse((directory / ".converted.prepare-data").exists())
            output.mkdir()
            existing = output / "previous"
            existing.write_bytes(image)
            with self.assertRaises(FileExistsError):
                with data.staged_output(output):
                    self.fail("A previous output directory must be refused")
            self.assertEqual(existing.read_bytes(), image)
            (directory / "real").mkdir()
            (directory / "real" / "a.png").write_bytes(image)
            (directory / "real" / "a.jpg").write_bytes(image)
            with self.assertRaisesRegex(ValueError, r"1 missing UIDs .*1 duplicate UIDs"):
                data.index_real_images([directory / "real"], {"a", "b"})


if __name__ == "__main__":
    unittest.main()
