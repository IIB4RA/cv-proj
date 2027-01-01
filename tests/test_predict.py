"""Unit tests for Stage 5 delivery. Synthetic arrays are TEST FIXTURES only."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from predict import coverage_rows, render_outputs, save_outputs, resolve_model, CONFIG, PALETTE, validate_model, load_final_config


class PredictTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.array([[0,1,2,3,4],[0,0,1,4,4]], dtype=np.uint8)
        self.rgb = np.full((2,5,3), 100, dtype=np.uint8)

    def test_coverage(self):
        rows=coverage_rows(self.labels)
        self.assertEqual([r[2] for r in rows],[3,2,1,1,3])
        self.assertAlmostEqual(sum(r[3] for r in rows),100.0)
        self.assertEqual([r[3] for r in rows],[30,20,10,10,30])

    def test_invalid_labels(self):
        for bad in (np.array([[255]]), np.array([[5]]), np.array([[0.2]]), np.empty((0,0),int), np.array([1,2])):
            with self.assertRaises(ValueError): coverage_rows(bad)

    def test_colour_overlay(self):
        colour, overlay, _=render_outputs(self.labels,self.rgb)
        np.testing.assert_array_equal(colour,PALETTE[self.labels])
        expected=np.rint(55+0.45*PALETTE[0].astype(float)).astype(np.uint8)
        np.testing.assert_array_equal(overlay[0,0],expected)
        with self.assertRaises(ValueError): render_outputs(self.labels,self.rgb[:1])

    def test_save_and_read(self):
        with tempfile.TemporaryDirectory() as temp:
            dest=Path(temp)/"out"
            info={"synthetic_fixture":True}
            save_outputs(self.labels,self.rgb,dest,info)
            self.assertEqual({p.name for p in dest.iterdir()},
                             {"labels.png","mask.png","overlay.png","coverage.csv","prediction_info.json"})
            with Image.open(dest/"labels.png") as im:
                np.testing.assert_array_equal(np.asarray(im), self.labels)
            with Image.open(dest/"mask.png") as im:
                np.testing.assert_array_equal(np.asarray(im),PALETTE[self.labels])
            with (dest/"coverage.csv").open(newline="") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(sum(int(r["pixel_count"]) for r in rows),self.labels.size)
            self.assertEqual(json.loads((dest/"prediction_info.json").read_text()),info)
            with self.assertRaises(FileExistsError): save_outputs(self.labels,self.rgb,dest,info)

    def test_missing_explicit_model(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(FileNotFoundError): resolve_model(Path(t)/"missing.joblib")

    def test_configuration_matches_repository(self):
        original=json.loads((ROOT/"outputs/slic_repro/slic_1000_c20_balanced/config.json").read_text())
        self.assertEqual(CONFIG,original)

    def test_final_frozen_config(self):
        frozen=load_final_config()
        self.assertEqual(frozen["methods"]["slic_rf"]["model"],"outputs/slic_repro/slic_1000_c20_balanced/slic_rf.joblib")
        self.assertEqual(frozen["n_test_images"],472)

    def test_model_structure(self):
        # This tiny forest exists only in memory for checking guards; it is NOT
        # the reef model and is not saved or used for expected outputs.
        from sklearn.ensemble import RandomForestClassifier
        X=np.random.default_rng(42).random((25,22))
        y=np.tile(np.arange(5),5)
        f=RandomForestClassifier(n_estimators=100,max_depth=20,class_weight="balanced",random_state=42).fit(X,y)
        self.assertIs(validate_model(f),f)
        f.random_state=0
        with self.assertRaises(ValueError): validate_model(f)


if __name__=="__main__":
    unittest.main()
