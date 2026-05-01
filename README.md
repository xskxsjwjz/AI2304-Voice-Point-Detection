# Project1 Voice Activity Detection

This repository implements both tasks in the course project:

- Task1: short-time features (energy, ZCR, spectral entropy) + threshold / logistic classifier.
- Task2: frequency-domain features (MFCC/FBank) + GMM and DNN classifiers.

## Project structure

- `common/`: shared data, feature, metric, postprocess utilities.
- `task1/run_task1.py`: Task1 training, dev evaluation, and test label generation.
- `task2/run_gmm.py`: Task2-GMM training, dev evaluation, and test label generation.
- `task2/run_dnn.py`: Task2-DNN training, dev evaluation, and test label generation.
- `evaluate_models.py`: merge dev metrics to markdown/csv summary.
- `report/report.tex`: LaTeX report template.

## Environment

```bash
pip install -r requirements.txt
```

## Run Task1

```bash
python task1/run_task1.py --mode logistic
# or
python task1/run_task1.py --mode threshold
```

Outputs in `task1/`:
- `dev_metrics_task1.json`
- `test_label.txt`

## Run Task2-GMM

```bash
python task2/run_gmm.py --feature-type mfcc --n-components 8
# or
python task2/run_gmm.py --feature-type fbank --n-components 8
```

Outputs in `task2/`:
- `dev_metrics_task2_gmm.json`
- `test_label_gmm.txt`

## Run Task2-DNN

```bash
python task2/run_dnn.py --feature-type mfcc --epochs 10 --max-train-frames 1200000
# or
python task2/run_dnn.py --feature-type fbank --epochs 10
```

Outputs in `task2/`:
- `dev_metrics_task2_dnn.json`
- `test_label_dnn.txt`
- `test_label.txt` (default final task2 submission label)

## Collect metric summary

```bash
python evaluate_models.py
```

Generates:
- `metrics_summary.md`
- `metrics_summary.csv`

## Quick sanity run

To quickly verify code paths without full training:

```bash
python task1/run_task1.py --utt-limit 20
python task2/run_gmm.py --utt-limit 20
python task2/run_dnn.py --utt-limit 20 --epochs 1 --max-train-frames 20000
python evaluate_models.py
```

## Submission packaging

Your final zip should contain:
- report (PDF/TeX)
- `task1/` (code + `test_label.txt`)
- `task2/` (code + `test_label.txt`)

Zip name format:
`Project1-学号-姓名.zip`
