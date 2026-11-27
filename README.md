# ProstaShift benchmark review code

Code accompanying *Aggregate benchmark scores conceal reliability gaps in surgical interaction recognition*, submission snapshot 2026-11-28 v3.

## Run the example

Use Python 3.13.14 and NumPy 2.5.3. From the repository root run:

```sh
python -m pip install numpy==2.5.3
python example.py
```

Expected output: `AP=0.500, error AUROC=0.750, expected-tie AURC=0.138889`. The example supplies its own synthetic labels and scores. The metric functions are in `metrics.py`.

## Recalculate the saved benchmark comparisons

```sh
python review_saved_benchmarks.py --archive PATH_TO_PREDICTIONS --reference PATH_TO_REFERENCES --output NEW_OUTPUT_FOLDER
```

This command requires authorized access to the frozen prediction and reference bundles. The archive contains fold definitions and paired ID and blur predictions for ResNet-50/ProstaTD, Swin-T/ProstaTD and ResNet-50/CholecT50. The reference bundle contains the frozen benchmark summary, seed table, class and procedure resampling schedules, and comparison tables. The output directory must be new. Inspect `run_receipt.json` for input hashes, discrepancies and schedule checks.

Model checkpoints are available to the handling editor and referees through confidential arrangements with the corresponding author, Lingwu Chen (chenlwu@mail.sysu.edu.cn). Requests may be routed through the editorial office. The public repository contains the review scripts and the synthetic example. The saved study predictions, reference tables and institutional data are outside the public release.
