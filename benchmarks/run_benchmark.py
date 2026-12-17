"""
Reproducible benchmark: E1 (clean baseline), E2 (FGSM vs baseline),
E3 (PGD vs baseline), E4 (PGD vs adversarially-trained model).

Produces benchmarks/results/benchmark_runs.csv (one row per seed/run) and
benchmarks/results/epsilon_sweep.csv (accuracy vs. epsilon, for the figure).
"""
import sys, os, time, json
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from src.training.train import train_baseline
from src.defenses.adversarial_training import train_adversarial
from src.attacks.fgsm import fgsm_attack
from src.attacks.pgd import pgd_attack
from src.evaluation.metrics import clean_accuracy, adversarial_accuracy, attack_success_rate, linf_perturbation

# ---------------- fixed experimental configuration (documented in X.6) ----------------
EPSILON = 0.15
PGD_ALPHA = 0.05
PGD_ITER = 7
HIDDEN_DIM = 64
EPOCHS = 60
LR = 0.5
BATCH_SIZE = 32
N_RUNS = 10          # >= 10 as required by the template (X.6.4)
DATA_SPLIT_SEED = 42  # fixed train/test split across all runs

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)


def load_data():
    d = load_digits()
    X = d.data.astype(np.float64) / 16.0   # normalise pixel range to [0, 1]
    y = d.target.astype(np.int64)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=DATA_SPLIT_SEED, stratify=y
    )
    return X_train, X_test, y_train, y_test


def run_once(seed, X_train, X_test, y_train, y_test):
    row = {"seed": seed}

    # --- E1: baseline model, clean accuracy ---
    t0 = time.perf_counter()
    model = train_baseline(X_train, y_train, hidden_dim=HIDDEN_DIM, epochs=EPOCHS,
                            lr=LR, batch_size=BATCH_SIZE, seed=seed)
    train_time = time.perf_counter() - t0
    row["train_time_s"] = train_time
    row["clean_accuracy"] = clean_accuracy(model, X_test, y_test)

    # --- E2: FGSM against baseline ---
    t0 = time.perf_counter()
    X_fgsm = fgsm_attack(model, X_test, y_test, epsilon=EPSILON)
    fgsm_time = time.perf_counter() - t0
    row["fgsm_accuracy"] = adversarial_accuracy(model, X_fgsm, y_test)
    row["fgsm_asr"] = attack_success_rate(model, X_test, X_fgsm, y_test)
    row["fgsm_linf"] = linf_perturbation(X_test, X_fgsm)
    row["fgsm_time_s"] = fgsm_time

    # --- E3: PGD against baseline ---
    t0 = time.perf_counter()
    X_pgd = pgd_attack(model, X_test, y_test, epsilon=EPSILON, alpha=PGD_ALPHA,
                        num_iter=PGD_ITER, seed=seed)
    pgd_time = time.perf_counter() - t0
    row["pgd_accuracy"] = adversarial_accuracy(model, X_pgd, y_test)
    row["pgd_asr"] = attack_success_rate(model, X_test, X_pgd, y_test)
    row["pgd_linf"] = linf_perturbation(X_test, X_pgd)
    row["pgd_time_s"] = pgd_time

    # --- E4: adversarially-trained model, evaluated clean and under PGD ---
    t0 = time.perf_counter()
    defended = train_adversarial(X_train, y_train, hidden_dim=HIDDEN_DIM, epochs=EPOCHS,
                                  lr=LR, batch_size=BATCH_SIZE, epsilon=EPSILON,
                                  alpha=PGD_ALPHA, num_iter=PGD_ITER, seed=seed)
    row["adv_train_time_s"] = time.perf_counter() - t0
    row["defended_clean_accuracy"] = clean_accuracy(defended, X_test, y_test)
    X_pgd_def = pgd_attack(defended, X_test, y_test, epsilon=EPSILON, alpha=PGD_ALPHA,
                            num_iter=PGD_ITER, seed=seed)
    row["defended_pgd_accuracy"] = adversarial_accuracy(defended, X_pgd_def, y_test)
    row["defended_pgd_asr"] = attack_success_rate(defended, X_test, X_pgd_def, y_test)

    return row


def epsilon_sweep(X_train, X_test, y_train, y_test, seed=0, epsilons=None):
    if epsilons is None:
        epsilons = [0.0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3]
    model = train_baseline(X_train, y_train, hidden_dim=HIDDEN_DIM, epochs=EPOCHS,
                            lr=LR, batch_size=BATCH_SIZE, seed=seed)
    defended = train_adversarial(X_train, y_train, hidden_dim=HIDDEN_DIM, epochs=EPOCHS,
                                  lr=LR, batch_size=BATCH_SIZE, epsilon=EPSILON,
                                  alpha=PGD_ALPHA, num_iter=PGD_ITER, seed=seed)
    rows = []
    for eps in epsilons:
        X_fgsm = fgsm_attack(model, X_test, y_test, epsilon=eps)
        X_pgd = pgd_attack(model, X_test, y_test, epsilon=eps, alpha=PGD_ALPHA, num_iter=PGD_ITER, seed=seed)
        X_pgd_def = pgd_attack(defended, X_test, y_test, epsilon=eps, alpha=PGD_ALPHA, num_iter=PGD_ITER, seed=seed)
        rows.append({
            "epsilon": eps,
            "fgsm_accuracy": adversarial_accuracy(model, X_fgsm, y_test),
            "pgd_accuracy": adversarial_accuracy(model, X_pgd, y_test),
            "defended_pgd_accuracy": adversarial_accuracy(defended, X_pgd_def, y_test),
        })
    return rows


def main():
    X_train, X_test, y_train, y_test = load_data()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    rows = []
    for seed in range(N_RUNS):
        t0 = time.perf_counter()
        row = run_once(seed, X_train, X_test, y_train, y_test)
        rows.append(row)
        print(f"[seed {seed}] clean={row['clean_accuracy']:.4f} "
              f"fgsm={row['fgsm_accuracy']:.4f} pgd={row['pgd_accuracy']:.4f} "
              f"defended_pgd={row['defended_pgd_accuracy']:.4f} "
              f"({time.perf_counter()-t0:.1f}s)")

    # save raw per-seed results
    import csv
    keys = list(rows[0].keys())
    with open(os.path.join(OUT_DIR, "benchmark_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # epsilon sweep (single representative seed, used only for the figure)
    sweep_rows = epsilon_sweep(X_train, X_test, y_train, y_test, seed=0)
    with open(os.path.join(OUT_DIR, "epsilon_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)

    config = dict(EPSILON=EPSILON, PGD_ALPHA=PGD_ALPHA, PGD_ITER=PGD_ITER,
                  HIDDEN_DIM=HIDDEN_DIM, EPOCHS=EPOCHS, LR=LR, BATCH_SIZE=BATCH_SIZE,
                  N_RUNS=N_RUNS, DATA_SPLIT_SEED=DATA_SPLIT_SEED,
                  dataset="UCI ML handwritten digits (sklearn.datasets.load_digits)")
    with open(os.path.join(OUT_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("Done. Results written to", OUT_DIR)


if __name__ == "__main__":
    main()
