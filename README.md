[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25331512.svg)](https://doi.org/10.5281/zenodo.25331512)

# Adversarial Evasion Attacks Against Image Classifiers (FGSM / PGD)

Reproducible experimental pipeline accompanying the book chapter *"AI-Enabled
Cyberattacks: A Review of Five Techniques and an Experimental Study of
Adversarial Examples"*. Implements the Fast Gradient Sign Method (FGSM) and
Projected Gradient Descent (PGD) evasion attacks, and PGD-based adversarial
training as a defence, against a fully-connected image classifier.

## Features
- Classifier and both attacks implemented **from scratch in NumPy** (no deep
  learning framework dependency; forward pass, loss, and input-gradient
  computation are fully transparent).
- FGSM (single-step) and PGD (iterative, L∞-projected) evasion attacks.
- PGD-based adversarial training as a defensive baseline.
- Reproducible benchmark: 10 runs with fixed seeds, as required by the course
  template, reporting clean accuracy, adversarial accuracy, Attack Success
  Rate (ASR), L∞ perturbation magnitude and inference time, with 95%
  confidence intervals and paired significance tests (t-test, Wilcoxon).
- Grayscale, ≥300 dpi figures (architecture diagram and accuracy-vs-epsilon
  curve), as required by the chapter's typographic style guide.

## Dataset
Uses scikit-learn's bundled **UCI ML handwritten digits dataset**
(`sklearn.datasets.load_digits`, 1797 samples, 8×8 grayscale images, 10
classes) instead of full-resolution MNIST. This keeps the artefact
self-contained (no network access or GPU required) while preserving the same
classification task structure. See `data/download_mnist.py` for the rationale
and for how to switch to MNIST in an environment with internet/GPU access.

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```bash
# run the unit tests
pytest tests/ -v

# run the full benchmark (10 seeds + epsilon sweep), ~20 seconds on CPU
python benchmarks/run_benchmark.py
```

Exact library versions are pinned in `requirements-lock.txt` (Python 3.14). With Docker:
```bash
docker build -f docker/Dockerfile -t adversarial-benchmark .
docker run --rm adversarial-benchmark
```

Results are written to `benchmarks/results/`:
- `benchmark_runs.csv` — one row per seed (E1–E4 metrics).
- `epsilon_sweep.csv` — accuracy vs. perturbation budget (ε), for the figure.
- `summary_stats.json` — means, 95% CIs, and significance tests.
- `config.json` — experimental configuration.
- `figure_X2_accuracy_vs_epsilon.png` — drawn from `epsilon_sweep.csv`.

`figure_X1_architecture.png` is a static diagram and is not regenerated.
`environment.txt` records the hardware and software used for the published results.

## Repository structure
```
├── data/                 # dataset loading (see note above)
├── src/
│   ├── models/mlp.py     # NumPy MLP classifier (forward/backward + input gradient)
│   ├── attacks/fgsm.py   # FGSM
│   ├── attacks/pgd.py    # PGD
│   ├── defenses/adversarial_training.py
│   ├── training/train.py
│   └── evaluation/metrics.py
├── tests/                # unit tests (pytest)
├── benchmarks/
│   ├── run_benchmark.py
│   └── results/
├── docker/Dockerfile
└── docs/architecture.md
```

## Ethical use
All experiments run entirely locally against a model trained by the authors
on a public benchmark dataset. No third-party system, service, or model was
targeted. See Section X.10 of the chapter for the full ethical statement.

## AI-use declaration
Parts of the background research, reference gathering, and early drafting for
this project were assisted by large language model tools (as declared in the
chapter's Acknowledgements and AI-Use Declaration section); all generated
content was reviewed, verified against primary sources, and rewritten by the
author. The code in this repository was implemented and executed as part of
the practical component of the chapter.

## Licence
MIT — see `LICENSE`.
