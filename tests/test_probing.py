"""Synthetic multi-organ, multi-case data. Never read project data in these tests."""

import json
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from bp26.probing.__main__ import run
from bp26.probing.data import metadata, representations
from bp26.probing.evaluate import evaluate, matched_sample, patient_folds, score


class ProbeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.root, self.out = base / "inputs", base / "results"
        self.model = self.root / "virchow2"
        self.model.mkdir(parents=True)
        self.cfg = tomllib.loads(Path("configs/probing.toml").read_text())
        self.cfg.update(
            root=str(self.root),
            mapping=str(base / "mapping.csv"),
            demographics=str(base / "demographics.csv"),
            folds=3,
            iterations=15,
        )
        patient = np.repeat(np.arange(60), 2)
        site, age = patient % 2, patient // 2 % 2
        self.slides = pd.DataFrame(
            dict(
                slide_id=[f"slide-{i:03}" for i in range(len(patient))],
                case_id=[f"case-{i:03}" for i in range(len(patient))],
                site=np.where(site, "a", "b"),
                age_group=np.where(age, "child", "infant"),
                organ=np.tile(["lung", "liver"], len(patient) // 2),
                sex=np.where(patient % 3, "F", "M"),
                slide_source=np.where(patient % 5, "x", "y"),
            )
        )
        self.slides.to_csv(self.root / "slides.csv", index=False)
        self.mapping = pd.DataFrame(
            dict(study_id=self.slides.case_id, champs_deid=[f"person-{i}" for i in patient])
        )
        self.mapping.to_csv(self.cfg["mapping"], index=False)
        pd.DataFrame(
            dict(champs_deid=self.mapping.champs_deid, site_iso_code=np.where(age, "AA", "BB"))
        ).to_csv(self.cfg["demographics"], index=False)
        self.x = np.stack([site, age, patient % 5, np.ones_like(age)], axis=1).astype("f4")
        np.save(self.model / "mean.npy", self.x)

    def test_common_rows_reordered_vectors_and_patient_folds(self):
        self.cfg.update(encoders=["virchow2", "second"], targets=["site", "country"])
        self.cfg["sources"]["second"] = {"provenance": "frozen"}
        folder = self.root / "second"
        folder.mkdir()
        subset = self.slides.iloc[:0:-1]
        subset[["slide_id"]].to_csv(folder / "slides.csv", index=False)
        x = self.x[subset.index]
        x[0] = np.nan
        np.save(folder / "mean.npy", x)
        self.slides.loc[3, "site"] = " Unknown "
        self.slides.to_csv(self.root / "slides.csv", index=False)
        frame, vectors, _ = representations(self.cfg, metadata(self.cfg))
        self.assertEqual(len(frame), 118)
        self.assertEqual(frame.site.isna().sum(), 1)
        self.assertEqual(set(frame.country), {"AA", "BB"})
        np.testing.assert_equal(
            vectors["second", "mean", "frozen"][frame.index], self.x[frame.index]
        )
        labelled = frame.dropna(subset=["site"])
        k = patient_folds(labelled, "site", 3, 42)
        np.testing.assert_array_equal(k, patient_folds(labelled, "site", 3, 42))
        self.assertEqual(labelled.assign(k=k).groupby("patient").k.nunique().max(), 1)
        summary, folds, _, _ = evaluate(self.cfg, frame, vectors)
        self.assertEqual(summary.slides.tolist(), [117, 117, 118, 118])
        self.assertTrue(summary.groupby("target").split_sha256.nunique().eq(1).all())
        self.assertEqual(len(folds), 12)
        self.assertTrue(summary.balanced_accuracy.gt(0.95).all())
        self.assertTrue(summary.majority_ba.eq(summary.chance).all())

    def test_training_statistics_and_majority_exclude_test_fold(self):
        x = np.array([[10], [11], [14], [0], [1], [2]], dtype="f4")
        y = np.array([0, 0, 1, 0, 1, 1])
        cfg = self.cfg | {"folds": 2}
        with patch(
            "bp26.probing.evaluate.fit_linear", return_value=(np.zeros((1, 2)), np.zeros(2))
        ) as fit:
            _, rows = score(x, y, np.repeat([0, 1], 3), cfg)
        for call in fit.call_args_list:
            np.testing.assert_allclose(call.args[0].mean(axis=0), [0], atol=1e-5)
            self.assertTrue(call.kwargs["balanced"])
        self.assertEqual([row["majority_accuracy"] for row in rows], [1 / 3, 1 / 3])

    def test_partial_patient_sets_are_matched_without_reusing_patients(self):
        frame = metadata(self.cfg | {"targets": ["age_group"]})
        restricted = frame.iloc[:60:2]
        matched = matched_sample(frame, restricted, "age_group", 42)
        self.assertEqual(len(matched), 30)
        self.assertEqual(matched.patient.nunique(), 30)
        self.assertEqual(
            matched.age_group.value_counts().to_dict(),
            restricted.age_group.value_counts().to_dict(),
        )

    def test_controls_preserve_counts_and_emit_only_aggregates(self):
        self.cfg.update(targets=["age_group"], within=["site"], poolings=["mean", "max"])
        np.save(self.model / "max.npy", self.x)
        frame = metadata(self.cfg)
        group = frame[frame.site == "a"]
        sample = matched_sample(frame, group, "age_group", 42)
        self.assertEqual(
            sample.age_group.value_counts().to_dict(), group.age_group.value_counts().to_dict()
        )
        self.assertTrue(sample.groupby("patient").size().eq(2).all())
        self.assertEqual(sample.site.nunique(), 2)
        run(self.cfg, self.out)
        summary = pd.read_csv(self.out / "comparison.csv")
        self.assertEqual(len(summary), 10)
        self.assertEqual(set(summary.patients), {30, 60})
        for name in ("comparison.png", "controls.png"):
            self.assertTrue((self.out / name).read_bytes().startswith(b"\x89PNG"))
        for name in ("comparison.csv", "folds.csv", "classes.csv", "run.json"):
            content = (self.out / name).read_text()
            for token in ("case-001", "person-0", "slide-001"):
                self.assertNotIn(token, content)
        with self.assertRaises(FileExistsError):
            run(self.cfg, self.out)

    def test_ambiguous_mapping_unknown_labels_and_unsupported_folds(self):
        self.mapping.loc[0, "study_id"] = self.mapping.loc[2, "study_id"]
        self.mapping.to_csv(self.cfg["mapping"], index=False)
        self.slides["site"] = "a"
        self.slides.loc[3, "site"] = "b"
        self.slides.loc[4, "site"] = "unknown"
        self.slides.to_csv(self.root / "slides.csv", index=False)
        with patch("bp26.probing.evaluate.fit_linear") as fit:
            run(self.cfg, self.out, check_only=True)
            fit.assert_not_called()
        report = json.loads((self.out / "run.json").read_text())
        self.assertEqual(report["unmapped_slides"], 2)
        self.assertEqual(report["missing_labels"]["site"], 1)
        self.assertEqual(len(report["skipped"]), 1)
        self.assertFalse((self.out / "comparison.csv").exists())

    def test_invalid_inputs_and_unsafe_outputs_fail_closed(self):
        for bad in (self.root / "out", "/sc/projects/sci-lippert/champs/outputs"):
            with self.assertRaisesRegex(ValueError, "outside"):
                run(self.cfg, bad)
        with self.assertRaisesRegex(ValueError, "metadata"):
            run(self.cfg | {"targets": ["label_finding"]}, self.out)
        for column in ("case_id", "label_steatosis"):
            with self.assertRaisesRegex(ValueError, "unsupported metadata"):
                run(self.cfg | {"columns": {"site": column}}, self.out)
        with self.assertRaisesRegex(ValueError, "Missing or unsupported"):
            run(self.cfg | {"targets": ["stain"]}, self.out)
        np.save(self.model / "mean.npy", self.x[1:])
        with self.assertRaisesRegex(ValueError, "manifest"):
            run(self.cfg, self.out)

    def test_ambiguous_slides_are_excluded_without_shifting_rows(self):
        del self.cfg["mapping"]
        self.slides.loc[1, "slide_id"] = self.slides.loc[0, "slide_id"]
        self.slides.loc[3, "slide_id"] = ""
        self.slides.loc[5, "slide_id"] = self.slides.loc[4, "slide_id"] + " "
        self.slides.to_csv(self.root / "slides.csv", index=False)
        frame, vectors, _ = representations(self.cfg, metadata(self.cfg))
        self.assertEqual(frame.index.tolist(), [2, *range(4, 120)])
        self.assertTrue(frame.patient.equals(frame.case_id))
        np.testing.assert_equal(
            vectors["virchow2", "mean", "frozen"][frame.index], self.x[frame.index]
        )

    def test_provenance_and_attention_gate(self):
        frame = metadata(self.cfg)
        cfg = self.cfg | {"poolings": ["attention"]}
        with self.assertRaisesRegex(ValueError, "Attention"):
            representations(cfg, frame)
        cfg["sources"]["virchow2"]["attention_training"] = "independent"
        np.save(self.model / "attention.npy", self.x)
        with self.assertRaisesRegex(ValueError, "slides.csv"):
            representations(cfg, frame)
        independent = self.root / "independent"
        independent.mkdir()
        cfg["sources"]["virchow2"]["attention_dir"] = str(independent)
        cfg["poolings"] = ["mean", "attention"]
        self.slides[["slide_id"]].iloc[::-1].to_csv(independent / "slides.csv", index=False)
        np.save(independent / "attention.npy", self.x[::-1])
        _, vectors, _ = representations(cfg, frame)
        np.testing.assert_equal(vectors["virchow2", "attention", "independent"], self.x)
        np.testing.assert_equal(vectors["virchow2", "mean", "frozen"], self.x)
        for origin, name in (("oof", "virchow2_lora"), ("allcases", "virchow2_lora_allcases")):
            folder = self.root / name
            folder.mkdir()
            np.save(folder / "mean.npy", self.x)
            _, vectors, _ = representations(self.cfg | {"encoders": [name]}, frame)
            self.assertIn((name, "mean", origin), vectors)
            with self.assertRaisesRegex(ValueError, "Attention"):
                representations(cfg | {"encoders": [name]}, frame)
        cfg["sources"]["virchow2_lora_allcases"]["provenance"] = "frozen"
        with self.assertRaisesRegex(ValueError, "allcases"):
            representations(cfg | {"encoders": ["virchow2_lora_allcases"]}, frame)
