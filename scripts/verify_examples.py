"""Re-run all five shipped examples in a temporary folder and compare outputs."""
from __future__ import annotations
import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from predict import load_frozen_model, predict_one, sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--examples", type=Path, default=ROOT/"examples")
    a=p.parse_args()
    with (a.examples/"manifest.csv").open(newline="",encoding="utf-8") as f:
        cases=list(csv.DictReader(f))
    if len(cases)!=5 or len({r["input_file"] for r in cases})!=5:
        raise ValueError("Manifest must list five distinct examples.")
    model,path=load_frozen_model(a.model)
    digest=sha256(path)
    with tempfile.TemporaryDirectory() as temp:
        for r in cases:
            image=a.examples/"input"/r["input_file"]
            expected=a.examples/"expected"/r["expected_dir"]
            if sha256(image)!=r["input_sha256"] or digest!=r["model_sha256"]:
                raise ValueError("Input or frozen model hash mismatch.")
            generated=Path(temp)/r["expected_dir"]
            predict_one(image,generated,model,path,digest)
            old_info=json.loads((expected/"prediction_info.json").read_text())
            new_info=json.loads((generated/"prediction_info.json").read_text())
            for key in ("configuration","final_config_sha256","input_sha256","model_sha256","versions"):
                if old_info[key]!=new_info[key]:
                    raise ValueError(f"{image.name}: {key} differs; use the original environment.")
            for n in ("mask.png","overlay.png","labels.png"):
                with Image.open(expected/n) as im1, Image.open(generated/n) as im2:
                    if not np.array_equal(np.asarray(im1),np.asarray(im2)):
                        raise ValueError(f"{image.name}: {n} mismatch.")
            if (expected/"coverage.csv").read_bytes()!=(generated/"coverage.csv").read_bytes():
                # Compare CSV content, ignoring only OS newline conventions.
                if (expected/"coverage.csv").read_text()!=(generated/"coverage.csv").read_text():
                    raise ValueError(f"{image.name}: coverage mismatch.")
            print(f"PASS: {image.name}")
    print("PASS: all five real examples reproduced.")


if __name__=="__main__":
    main()
