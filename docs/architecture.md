# Architecture

![Pipeline architecture](../benchmarks/results/figure_X1_architecture.png)

Two instances of the same MLP are trained on the same data, one on clean
minibatches and one on PGD-perturbed minibatches, and both are then compared
with the same metrics.

| Module | Role |
|---|---|
| `src/models/mlp.py` | Linear, ReLU, Linear, Softmax classifier. `input_gradient` returns the gradient of the loss with respect to the input. |
| `src/training/train.py` | Minibatch SGD on clean data (baseline). |
| `src/attacks/fgsm.py` | Single-step attack, clipped to [0, 1]. |
| `src/attacks/pgd.py` | Iterative attack with random start, projected onto the L∞ ball and clipped to [0, 1]. |
| `src/defenses/adversarial_training.py` | Trains a separate model; every minibatch is replaced by its PGD version. |
| `src/evaluation/metrics.py` | Accuracy, attack success rate and L∞ perturbation. |
| `benchmarks/run_benchmark.py` | Runs everything and writes `benchmarks/results/`. |

## Benchmark flow

1. Load `load_digits`, scale pixels to [0, 1], stratified 75/25 split (split seed 42).
2. For each seed 0 to 9: E1 (baseline, clean), E2 (baseline, FGSM), E3 (baseline,
   PGD), E4 (adversarially trained model, clean and PGD).
3. ε sweep with seed 0 only.
4. Compute means, standard deviations, 95% confidence intervals and paired tests
   from the runs of that same execution, and draw Figure X.2.

## Known limitations

- The attack functions do not validate their arguments.
- Attack times are for the whole test partition (450 images), without a warm-up call.
- The defended model is only evaluated against PGD.
