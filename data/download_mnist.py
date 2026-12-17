"""
NOTE on dataset choice (see Section X.4.3, Design Decisions and Alternatives):

The chapter originally considered MNIST, as used in the PyTorch FGSM tutorial
and in related work (e.g. Villegas-Ch et al.). In this implementation we use
scikit-learn's bundled UCI ML handwritten digits dataset instead
(`sklearn.datasets.load_digits`), which:
  - requires no external network access or GPU, making the artefact fully
    self-contained and reproducible from a clean environment;
  - preserves the same classification task structure (10-class grayscale
    handwritten digit images) and therefore the same FGSM/PGD methodology;
  - is smaller in resolution (8x8 vs. 28x28), which is documented as a
    limitation in Section X.8.

No download step is required: the dataset loads directly from scikit-learn.
This script is kept as a placeholder / extension point for anyone who wants
to swap in full-resolution MNIST (e.g. via torchvision) in an environment
with internet and GPU access.
"""
from sklearn.datasets import load_digits

def load():
    return load_digits()

if __name__ == "__main__":
    d = load()
    print(f"Loaded {d.data.shape[0]} samples, {d.data.shape[1]}-d features, "
          f"{len(set(d.target))} classes.")
