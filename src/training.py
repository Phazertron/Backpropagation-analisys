"""
Training loop, evaluation, and gradient verification utilities.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

from .layers import DenseLayer
from .network import NeuralNetwork

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(
    network: NeuralNetwork,
    X: np.ndarray,
    Y: np.ndarray,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    rng: np.random.Generator,
) -> List[float]:
    """Train the network using mini-batch SGD.

    Parameters
    ----------
    network : NeuralNetwork
    X : np.ndarray, shape ``(n_samples, n_features)``
        Training features (rows are samples).
    Y : np.ndarray, shape ``(n_samples, n_classes)``
        One-hot training labels.
    epochs : int
        Number of full passes over the training set.
    learning_rate : float
        Constant learning rate for weight updates.
    batch_size : int
        Number of samples per mini-batch.
    rng : np.random.Generator
        NumPy random generator used for per-epoch shuffling.

    Returns
    -------
    List[float]
        Mean cross-entropy loss recorded at the end of each epoch.
    """
    n = X.shape[0]
    epoch_losses: List[float] = []

    for epoch in range(1, epochs + 1):
        # Shuffle samples
        perm = rng.permutation(n)
        X_shuffled = X[perm]
        Y_shuffled = Y[perm]

        total_loss = 0.0
        n_batches = 0

        for start in range(0, n, batch_size):
            x_batch = X_shuffled[start : start + batch_size].T  # (features, batch)
            y_batch = Y_shuffled[start : start + batch_size].T  # (classes, batch)

            pred = network.forward(x_batch, training=True)
            loss = network.compute_loss(pred, y_batch)
            grad = network.compute_loss_gradient(pred, y_batch)

            network.backward(grad)
            network.update_weights(learning_rate)

            total_loss += loss
            n_batches += 1

        avg_loss = total_loss / n_batches
        epoch_losses.append(avg_loss)
        logger.info("Epoch %d/%d  loss=%.4f", epoch, epochs, avg_loss)

    return epoch_losses


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate(
    network: NeuralNetwork,
    X: np.ndarray,
    Y: np.ndarray,
    batch_size: int = 256,
) -> float:
    """Compute classification accuracy in batch mode.

    Parameters
    ----------
    network : NeuralNetwork
    X : np.ndarray, shape ``(n_samples, n_features)``
    Y : np.ndarray, shape ``(n_samples, n_classes)``
    batch_size : int
        Inference batch size (does not affect accuracy, only memory usage).

    Returns
    -------
    float
        Accuracy as a percentage in ``[0, 100]``.
    """
    n = X.shape[0]
    correct = 0

    for start in range(0, n, batch_size):
        x_batch = X[start : start + batch_size].T
        y_batch = Y[start : start + batch_size].T
        pred = network.forward(x_batch, training=False)
        correct += int(np.sum(np.argmax(pred, axis=0) == np.argmax(y_batch, axis=0)))

    accuracy = correct / n * 100.0
    logger.debug("Evaluation: %d/%d correct (%.2f%%)", correct, n, accuracy)
    return accuracy


# ---------------------------------------------------------------------------
# Gradient check
# ---------------------------------------------------------------------------


def gradient_check(
    network: NeuralNetwork,
    x: np.ndarray,
    y: np.ndarray,
    epsilon: float = 1e-5,
    tolerance: float = 1e-4,
    n_samples: int = 5,
    rng: np.random.Generator | None = None,
) -> bool:
    """Verify backpropagation against numerical finite-difference gradients.

    For each checked parameter, the relative error between the analytical
    gradient (from ``backward``) and the numerical estimate
    ``(f(w+eps) - f(w-eps)) / (2*eps)`` is computed.  If any relative error
    exceeds ``tolerance`` the check fails.

    This function should be called with a *small* batch (e.g. 8–16 samples)
    on a freshly built network before a full training run.

    Parameters
    ----------
    network : NeuralNetwork
    x : np.ndarray, shape ``(n_features, batch_size)``
        Small input batch (column vectors).
    y : np.ndarray, shape ``(n_classes, batch_size)``
        Corresponding one-hot labels.
    epsilon : float
        Finite-difference perturbation magnitude.
    tolerance : float
        Maximum allowable relative error.
    n_samples : int
        Number of weight indices to spot-check per ``DenseLayer``.
    rng : np.random.Generator or None
        Random generator; defaults to ``np.random.default_rng(0)``.

    Returns
    -------
    bool
        ``True`` if all checked gradients are within ``tolerance``.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    logger.info("Running gradient check (epsilon=%.0e, tolerance=%.0e)…", epsilon, tolerance)

    # --- Analytical gradients via backprop ---
    pred = network.forward(x, training=False)
    grad = network.compute_loss_gradient(pred, y)
    network.backward(grad)
    # Collect analytical gradients before update
    analytic: list[tuple[np.ndarray, np.ndarray]] = [
        (layer._dW.copy(), layer._dB.copy())
        for layer in network.layers
        if isinstance(layer, DenseLayer)
    ]

    # --- Numerical gradients via finite differences ---
    dense_layers = [l for l in network.layers if isinstance(l, DenseLayer)]
    all_passed = True

    for layer_idx, (layer, (a_dW, a_dB)) in enumerate(zip(dense_layers, analytic)):
        for param, a_grad, param_name in [
            (layer.weights, a_dW, "weights"),
            (layer.biases, a_dB, "biases"),
        ]:
            flat_size = param.size
            indices = rng.choice(flat_size, size=min(n_samples, flat_size), replace=False)

            for idx in indices:
                original = float(param.flat[idx])

                param.flat[idx] = original + epsilon
                loss_plus = network.compute_loss(network.forward(x, training=False), y)

                param.flat[idx] = original - epsilon
                loss_minus = network.compute_loss(network.forward(x, training=False), y)

                param.flat[idx] = original  # restore

                numerical = (loss_plus - loss_minus) / (2.0 * epsilon)
                analytical = float(a_grad.flat[idx])
                denom = abs(numerical) + abs(analytical) + 1e-12
                rel_error = abs(numerical - analytical) / denom

                if rel_error > tolerance:
                    logger.warning(
                        "Gradient check FAILED – layer %d %s[%d]: "
                        "numerical=%.6f, analytical=%.6f, rel_error=%.2e",
                        layer_idx,
                        param_name,
                        idx,
                        numerical,
                        analytical,
                        rel_error,
                    )
                    all_passed = False
                else:
                    logger.debug(
                        "Layer %d %s[%d]: rel_error=%.2e  OK",
                        layer_idx,
                        param_name,
                        idx,
                        rel_error,
                    )

    if all_passed:
        logger.info("Gradient check PASSED.")
    else:
        logger.warning("Gradient check FAILED – review warnings above.")

    return all_passed
