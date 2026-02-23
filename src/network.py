"""
NeuralNetwork container.

Orchestrates forward passes, backward passes, weight updates, and loss
computation across an ordered sequence of layers.
"""

from __future__ import annotations

import logging
from typing import List, Union

import numpy as np

from .layers import DenseLayer, DropoutLayer

logger = logging.getLogger(__name__)

# Type alias for layer union
Layer = Union[DenseLayer, DropoutLayer]


class NeuralNetwork:
    """Sequential feedforward neural network.

    Parameters
    ----------
    layers : list of DenseLayer or DropoutLayer
        Ordered list of layers.  The last layer must be a ``DenseLayer``
        with ``activation='softmax'``.

    Examples
    --------
    >>> from src.layers import DenseLayer, DropoutLayer
    >>> net = NeuralNetwork([
    ...     DenseLayer(784, 128, activation='relu'),
    ...     DropoutLayer(0.2),
    ...     DenseLayer(128, 10, activation='softmax'),
    ... ])
    """

    def __init__(self, layers: List[Layer]) -> None:
        if not layers:
            raise ValueError("layers must not be empty")
        self.layers = layers
        logger.debug("NeuralNetwork created: %s", self)

    # ------------------------------------------------------------------
    # Forward / backward
    # ------------------------------------------------------------------

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        """Run a forward pass through all layers.

        Parameters
        ----------
        x : np.ndarray, shape ``(input_size, batch_size)``
            Input batch as column vectors.
        training : bool
            When ``False``, dropout layers pass activations through unchanged.

        Returns
        -------
        np.ndarray, shape ``(n_classes, batch_size)``
            Softmax probability distribution over classes.
        """
        for layer in self.layers:
            if isinstance(layer, DropoutLayer):
                layer.training = training
            x = layer.forward(x)
        return x

    def backward(self, d_loss: np.ndarray) -> None:
        """Propagate gradients backward through all layers.

        Gradients are *stored* in each layer but weights are **not** updated
        here.  Call :meth:`update_weights` afterwards.

        Parameters
        ----------
        d_loss : np.ndarray, shape ``(n_classes, batch_size)``
            Gradient of the loss w.r.t. the final layer output
            (i.e. ``y_pred - y_true`` for cross-entropy + softmax).
        """
        grad = d_loss
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def update_weights(self, learning_rate: float) -> None:
        """Apply stored gradients to update all learnable parameters.

        Parameters
        ----------
        learning_rate : float
            Gradient descent step size.
        """
        for layer in self.layers:
            layer.update(learning_rate)

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def compute_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Compute mean categorical cross-entropy loss.

        Parameters
        ----------
        y_pred : np.ndarray, shape ``(n_classes, batch_size)``
            Predicted probability distributions (output of softmax).
        y_true : np.ndarray, shape ``(n_classes, batch_size)``
            One-hot encoded ground-truth labels.

        Returns
        -------
        float
            Mean cross-entropy loss over the batch.
        """
        eps = 1e-12
        y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)
        return float(-np.sum(y_true * np.log(y_pred_clipped)) / y_true.shape[1])

    def compute_loss_gradient(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """Compute the gradient of cross-entropy loss w.r.t. softmax input.

        For the combined softmax + cross-entropy the gradient simplifies to
        ``y_pred - y_true``.

        Parameters
        ----------
        y_pred : np.ndarray, shape ``(n_classes, batch_size)``
        y_true : np.ndarray, shape ``(n_classes, batch_size)``

        Returns
        -------
        np.ndarray, same shape as inputs
        """
        return y_pred - y_true

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        layer_strs = "\n  ".join(repr(l) for l in self.layers)
        return f"NeuralNetwork(\n  {layer_strs}\n)"
