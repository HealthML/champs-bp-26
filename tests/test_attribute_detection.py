"""Scanner and stain labels, and the case-grouped probe on synthetic embeddings."""

import unittest

import numpy as np

from bp26.attribute_detection.data import scanner_label, stain_label
from bp26.attribute_detection.probe import probe

CFG = {"seed": 0, "folds": 5, "n_pcs": 4, "max_iter": 500}


class LabelTests(unittest.TestCase):
    def test_scanner_groups(self):
        self.assertEqual(scanner_label("Kenya/Cases/A/x.svs", 0.2519), "Aperio svs 0.25")
        self.assertEqual(scanner_label("Kenya/Cases/A/x.ndpi", 0.4419), "Hamamatsu ndpi 0.44")
        self.assertEqual(scanner_label("Kenya/Cases/A/x.ndpi", 0.2209), "Hamamatsu ndpi 0.22")
        self.assertEqual(scanner_label("Kenya/Cases/A/x.svs", 0.5), "other")
        self.assertEqual(scanner_label("Kenya/Cases/A/x.ndpi", float("nan")), "other")

    def test_stain_tag(self):
        self.assertEqual(stain_label("2017-0008-A_HE_MZAA00003_M00038.042"), "HE")
        self.assertEqual(stain_label("2017-2114-B_GRAM"), "GRAM")
        self.assertEqual(stain_label("M00409.041_BDAA00153"), "unknown")


class ProbeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.cases = np.repeat(np.arange(100), 2)  # two slides per case
        self.noise = rng.normal(size=(200, 8))

    def test_signal_is_found(self):
        y = np.where(self.cases % 2 == 0, "a", "b")
        x = self.noise + (y == "a")[:, None] * 3.0
        result = probe(x, y, self.cases, "signal", CFG)
        self.assertGreater(result["balanced_accuracy"], 0.95)
        self.assertEqual(result["cases"], 100)

    def test_noise_stays_near_chance(self):
        y = np.where(self.cases % 2 == 0, "a", "b")
        result = probe(self.noise, y, self.cases, "noise", CFG)
        self.assertLess(result["balanced_accuracy"], 0.7)

    def test_rare_classes_are_dropped(self):
        y = np.where(self.cases % 2 == 0, "a", "b").astype(object)
        y[:4] = "rare"
        result = probe(self.noise, y, self.cases, "rare", CFG, min_class=10)
        self.assertEqual(result["classes"], 2)
        self.assertEqual(result["slides"], 196)


if __name__ == "__main__":
    unittest.main()
