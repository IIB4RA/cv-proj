# Stage 5 clean-environment verification — Suhaib

**Status: partial verification complete; final fresh GitHub clone NOT RUN.** Complete this only after Albara integrates the final README, distributes the frozen model and commits five verified examples.

## Procedure (Windows PowerShell)

Use a new directory, not an existing working project; ensure the Python version documented in the final README is installed.

```powershell
git clone https://github.com/IIB4RA/cv-proj.git reefvision-clean
cd reefvision-clean
git rev-parse HEAD
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip freeze
```

On macOS/Linux the venv interpreter is `.venv/bin/python`. Follow the **updated README** for obtaining the exact frozen model and any data required. Do not copy untracked working files or change source code to make the clean checkout run; any missing instructions are failures to report.

Example commands to be present in the final README once integrated:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/verify_examples.py
.\.venv\Scripts\python.exe src/evaluation.py --test
.\.venv\Scripts\python.exe src/coverage.py --test
```

Run the single-image prediction command with one of the README's actual example filenames. Also execute the final README's documented full evaluation command on the official final predictions and ground-truth data. Merely running the evaluation unit tests is not a substitute for the full evaluation. Do not retune using test data.

## Local inference verification completed

All 12 unit tests passed in a new Python 3.12 venv, the real frozen model loaded, 5 examples were generated and reproduced, the single-image CLI succeeded, and evaluation/coverage unit tests passed. See stage5_evidence/ for logs. The full README-based clean-clone procedure below remains to be performed once the team merges the final files and documentation.

## Record actual results

| Step | Result | Evidence / errors / missing README instructions |
|---|---|---|
| Clone final commit | Pending | commit SHA: |
| Fresh venv and dependency install | Pending | Python version, pip freeze |
| Obtain frozen model as documented | Pending | SHA-256 |
| Single image predict.py command | Pending | output directory and console log |
| Reproduce 5 expected examples | Pending | 5 PASS lines or failures |
| Evaluation and coverage unit tests | Pending | console log |
| Full evaluation using README | Pending | command, output path and summary |

Send every failure, command and error message to Albara, then repeat from a clean checkout after documentation is fixed. If the README does not tell a grader how to obtain the frozen model or dataset, this is a documentation blocker, not a reason to silently copy an old cache.

## Findings from the supplied Bara branch snapshot

- Models and processed images are excluded by .gitignore; a clean clone has no frozen model or original image collection.
- The branch includes frozen configs/final.json and final test summaries, but the current README is still Stage 4 oriented; it has not yet documented predict.py or a release/download mechanism for the frozen artifact.
- The model must load under the pinned scikit-learn 1.7.1. Confirm all Python/package pins install on the actual clean system; installation was not verified here.
- This is evidence of the local inference verification, not evidence that the complete clean-clone requirement has passed.
