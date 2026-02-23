"""
Dataset loading and preprocessing utilities.

MNIST data is downloaded on first use via torchvision and cached under
``data_dir``.  All returned arrays are NumPy float32 and follow the
convention ``(n_samples, n_features)`` for features and
``(n_samples, n_classes)`` for one-hot labels.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import torchvision.datasets as tv_datasets
import torchvision.transforms as transforms

logger = logging.getLogger(__name__)


def load_mnist_split(
    data_dir: str,
    train: bool,
    limit: int,
    augment: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a split of the MNIST dataset.

    Parameters
    ----------
    data_dir : str
        Root directory for torchvision dataset storage / cache.
    train : bool
        ``True`` to load the training split (60 000 images),
        ``False`` for the test split (10 000 images).
    limit : int
        Maximum number of samples to return.  Must be > 0 and at most
        60 000 (train) or 10 000 (test).
    augment : bool
        When ``True``, apply random rotation and translation to training
        images.  Ignored when ``train=False``.

    Returns
    -------
    X : np.ndarray, shape ``(limit, 784)``
        Pixel values normalised to ``[0, 1]``.
    Y : np.ndarray, shape ``(limit, 10)``
        One-hot encoded class labels.

    Raises
    ------
    ValueError
        If ``limit`` is not in a valid range.
    RuntimeError
        If dataset download or loading fails.
    """
    max_samples = 60_000 if train else 10_000
    if limit <= 0 or limit > max_samples:
        raise ValueError(
            f"limit must be in [1, {max_samples}] for {'train' if train else 'test'} split, "
            f"got {limit}"
        )

    if augment and train:
        transform = transforms.Compose([
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
        ])
    else:
        transform = transforms.ToTensor()

    try:
        dataset = tv_datasets.MNIST(
            root=data_dir,
            train=train,
            download=True,
            transform=transform,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load MNIST from '{data_dir}': {exc}") from exc

    X = dataset.data[:limit].reshape(limit, -1).numpy().astype(np.float32) / 255.0
    y = dataset.targets[:limit].numpy()
    Y = np.eye(10, dtype=np.float32)[y]

    split_name = "train" if train else "test"
    logger.debug("Loaded MNIST %s split: X=%s, Y=%s", split_name, X.shape, Y.shape)
    return X, Y


def add_label_noise(Y: np.ndarray, noise_rate: float, rng: np.random.Generator) -> np.ndarray:
    """Randomly corrupt a fraction of one-hot labels.

    Corrupted labels are replaced with a uniformly random *incorrect* class.
    This simulates real-world label noise and tests model robustness.

    Parameters
    ----------
    Y : np.ndarray, shape ``(n_samples, n_classes)``
        Clean one-hot labels.
    noise_rate : float
        Fraction of samples to corrupt, in ``[0, 1)``.
    rng : np.random.Generator
        NumPy random generator for reproducibility.

    Returns
    -------
    np.ndarray, shape ``(n_samples, n_classes)``
        Copy of ``Y`` with ``noise_rate`` fraction of labels corrupted.
    """
    if noise_rate == 0.0:
        return Y.copy()

    n, n_classes = Y.shape
    num_noisy = int(n * noise_rate)
    noisy_indices = rng.choice(n, size=num_noisy, replace=False)

    Y_noisy = Y.copy()
    for i in noisy_indices:
        true_class = int(np.argmax(Y_noisy[i]))
        wrong_classes = [c for c in range(n_classes) if c != true_class]
        new_class = int(rng.choice(wrong_classes))
        Y_noisy[i] = np.eye(n_classes, dtype=np.float32)[new_class]

    logger.debug("Applied %.0f%% label noise to %d/%d samples", noise_rate * 100, num_noisy, n)
    return Y_noisy


def normalise(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardise features using training-set statistics.

    Computes mean and standard deviation from ``X_train`` only, then applies
    the same transformation to all three splits to prevent data leakage.

    Parameters
    ----------
    X_train, X_val, X_test : np.ndarray, shape ``(n_samples, n_features)``

    Returns
    -------
    Tuple of three standardised arrays with the same shapes as the inputs.
    """
    mean = X_train.mean()
    std = X_train.std()
    if std == 0:
        raise ValueError("Training set has zero standard deviation; cannot normalise.")
    logger.debug("Normalising: mean=%.4f, std=%.4f", mean, std)
    return (X_train - mean) / std, (X_val - mean) / std, (X_test - mean) / std


def train_val_split(
    X: np.ndarray,
    Y: np.ndarray,
    val_fraction: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split arrays into training and validation subsets.

    The split is done by index (no shuffling – caller should shuffle
    beforehand if needed).

    Parameters
    ----------
    X : np.ndarray, shape ``(n_samples, n_features)``
    Y : np.ndarray, shape ``(n_samples, n_classes)``
    val_fraction : float
        Fraction of samples to use for validation, in ``(0, 1)``.

    Returns
    -------
    X_train, X_val, Y_train, Y_val : four np.ndarray objects
    """
    n = X.shape[0]
    n_val = max(1, int(n * val_fraction))
    n_train = n - n_val
    return X[:n_train], X[n_train:], Y[:n_train], Y[n_train:]
