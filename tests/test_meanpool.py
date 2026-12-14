"""Validate raw patch pooling, slide selection and restart identity."""

import json
import tempfile
import unittest
from pathlib import Path

import h5py
import lance
import numpy as np
import pandas as pd
import pyarrow as pa

from bp26.inference.meanpool import DIMENSION, export, pool_bag, select_slides
from bp26.probing.patches import from_lance


class MeanPoolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bag = self.root / "features.h5"
        self.values = np.repeat(np.array([1, 2, 3, 4, 10], dtype="f4")[:, None], DIMENSION, axis=1)
        with h5py.File(self.bag, "w") as handle:
            features = handle.create_dataset("features", data=self.values)
            features.attrs["encoder"] = "virchow2"
        self.index = self.root / "index.csv"
        self.row = dict(
            slide_id="S1",
            encoder="virchow2",
            resolution="20x_224px_0px_overlap",
            path="features.h5",
            timestamp="2026-10-01",
            refused="",
            id_conflict="False",
        )
        pd.DataFrame([self.row]).to_csv(self.index, index=False)

    def test_all_patches_equal_weight_with_partial_chunk(self):
        vector, count = pool_bag(self.bag, "cpu", 2)
        np.testing.assert_allclose(vector, self.values.mean(axis=0))
        self.assertEqual(count, 5)

    def test_selection_uses_newest_usable_without_stain_filter(self):
        rows = [
            self.row,
            dict(self.row, timestamp="2026-10-02", path="new.h5"),
            dict(self.row, timestamp="2026-10-03", refused="bad"),
            dict(self.row, slide_id="S2", id_conflict="True"),
            dict(self.row, slide_id="S3_IHC", path="other.h5"),
        ]
        pd.DataFrame(rows).to_csv(self.index, index=False)
        frame = select_slides(self.index, self.row["resolution"])
        self.assertEqual(frame.slide_id.tolist(), ["S1", "S3_IHC"])
        self.assertEqual(frame.path.iloc[0], str(self.root / "new.h5"))

    def test_export_resume_and_changed_index(self):
        out = self.root / "out"
        export(self.index, out, self.row["resolution"], chunk_size=2)
        with h5py.File(out / "slides.h5") as handle:
            np.testing.assert_allclose(handle["embeddings"][0], self.values.mean(axis=0))
            self.assertEqual(handle["completed"][:].tolist(), [True])
            self.assertEqual(handle["n_patches"][:].tolist(), [5])
        # A finished row is skipped on restart, even if its source is temporarily unavailable.
        self.bag.unlink()
        export(self.index, out, self.row["resolution"], chunk_size=2)
        self.assertEqual(json.loads((out / "run.json").read_text())["status"], "complete")
        with self.index.open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "Resume identity"):
            export(self.index, out, self.row["resolution"])

    def write_lance(self, ids, dim=2):
        table = pa.table(
            {
                "slide_id": ids,
                "feature_path": ["one.h5", str(self.root / "two.h5"), "old.h5"],
                "n_patches": [2, 4, 6],
                "mean": pa.array([[2, 3], [3, 5], [6, 8]], type=pa.list_(pa.float32(), 2)),
                "max": pa.array([[4, 5], [5, 6], [7, 9]], type=pa.list_(pa.float32(), 2)),
            },
            metadata={b"encoder": b"other", b"dim": str(dim).encode()},
        )
        lance.write_dataset(table, str(self.root / "other.lance"))

    def test_lance_follows_requested_order_and_excludes_stale_paths(self):
        row = dict(self.row, encoder="other")
        rows = [
            self.row,
            dict(row, path="one.h5"),
            dict(row, slide_id="S2", path="two.h5"),
            dict(row, slide_id="S3", path="old.h5"),
            dict(row, slide_id="S3", path="new.h5", timestamp="2026-10-02"),
        ]
        pd.DataFrame(rows).to_csv(self.index, index=False)
        self.write_lance(["S1", "S2", "S3"])
        ids = pd.Series(["absent", "S2", "S1", "S3"], index=[6, 8, 1, 4])
        pools = from_lance(self.root, self.index, row["resolution"], "other", ids)
        np.testing.assert_equal(pools["mean"][1:3], [[3, 5], [2, 3]])
        np.testing.assert_equal(pools["max"][1:3], [[5, 6], [4, 5]])
        for values in pools.values():
            self.assertTrue(np.isnan(values[[0, 3]]).all())

    def test_lance_rejects_duplicate_ids(self):
        self.write_lance(["S1", "S1", "S3"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            from_lance(self.root, self.index, self.row["resolution"], "other", pd.Series(["S1"]))

    def test_lance_rejects_incorrect_dimension(self):
        self.write_lance(["S1", "S2", "S3"], dim=3)
        with self.assertRaisesRegex(ValueError, "dimension"):
            from_lance(self.root, self.index, self.row["resolution"], "other", pd.Series(["S1"]))

    def test_invalid_bags_fail_without_marking_complete(self):
        with h5py.File(self.bag, "a") as handle:
            handle["features"][0, 0] = np.nan
        out = self.root / "out"
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            export(self.index, out, self.row["resolution"])
        with h5py.File(out / "slides.h5") as handle:
            self.assertFalse(handle["completed"][0])
        self.assertEqual(json.loads((out / "run.json").read_text())["status"], "failed")
        with h5py.File(self.bag, "a") as handle:
            del handle["features"]
            features = handle.create_dataset("features", shape=(0, DIMENSION), dtype="f4")
            features.attrs["encoder"] = "virchow2"
        with self.assertRaisesRegex(ValueError, "Invalid Virchow2 bag shape"):
            pool_bag(self.bag, "cpu", 2)


if __name__ == "__main__":
    unittest.main()
