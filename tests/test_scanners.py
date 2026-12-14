"""Synthetic scanner labels. No WSI files are opened."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from bp26.probing.scanners import scanner_labels


class ScannerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        manifest = self.root / "manifest"
        manifest.mkdir()
        self.cfg = dict(
            inventory=manifest / "wsi_inventory.csv",
            feature_index=manifest / "index.csv",
            resolution="20x",
            hamamatsu_mpp=[0.22, 0.44],
        )
        ids = [" A ", "B", "C", "D", "E", "F"]
        self.slides = pd.DataFrame(dict(slide_id=ids, case_id="patient"), index=[7, 5, 6, 3, 1, 0])
        self.info = pd.DataFrame(
            dict(
                slide_id=ids,
                wsi_path=[f"{i}.svs" for i in range(6)],
                id_conflict=False,
                probe_error="",
                mpp_x=["", 0.221, 0.443, 0.25, 0.22, ""],
            )
        )
        self.features = self.info[["slide_id", "wsi_path", "id_conflict"]].assign(
            champs_deid="patient",
            path=ids,
            encoder="virchow2",
            resolution="20x",
            timestamp="2026-01-01",
            refused="",
        )

    def labels(self):
        self.info.to_csv(self.cfg["inventory"], index=False)
        self.features.to_csv(self.cfg["feature_index"], index=False)
        return scanner_labels(self.cfg, self.slides)

    @patch("bp26.probing.scanners.openslide.OpenSlide.detect_format")
    def test_explicit_vendor_and_spacing(self, detect):
        detect.side_effect = ["aperio", "hamamatsu", "hamamatsu", "hamamatsu", None, OSError()]
        labels = self.labels()
        self.assertTrue(labels.index.equals(self.slides.index))
        self.assertEqual(labels.dropna().tolist(), ["Aperio", "Hamamatsu 0.22", "Hamamatsu 0.44"])
        detect.assert_any_call(str(self.root / "0.svs"))

    @patch("bp26.probing.scanners.openslide.OpenSlide.detect_format")
    def test_exclude_mismatches_errors_and_ambiguity_before_detection(self, detect):
        self.info.loc[0, "slide_id"] = "A"
        self.info.loc[1, "id_conflict"] = True
        self.info.loc[2, "probe_error"] = "error"
        self.features.loc[3, "champs_deid"] = "other"
        self.features.loc[4, "wsi_path"] = "unrelated.svs"
        self.info = pd.concat([self.info, self.info.iloc[[5]]])
        self.assertTrue(self.labels().isna().all())
        detect.assert_not_called()
