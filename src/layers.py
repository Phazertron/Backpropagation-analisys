"""
Neural network layer implementations.

All layers follow a consistent interface:
    - ``forward(x)``   – compute and return the layer output.
    - ``backward(dA)`` – compute and store gradients; return dInput.
    - ``update(lr)``   – apply stored gradients with learning rate ``lr``.

Separating ``backward`` from ``update`` allows gradient-check utilities to
inspect stored gradients before any weight modification takes place.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class DenseLayer:
    """Fully connected (linear) layer with a configurable activation function.

    Parameters
    ----------
    input_size : int
        Number of input features.
    output_size : int
        Number of neurons (output features).
    activation : str
        One of ``'relu'``, ``'sigmoid'``, ``'tanh'``, or ``'softmax'``.

    Notes
    -----
    Weights are initialised with He normal initialisation (``sqrt(2/fan_in)``),
    which is well-suited for ReLU.  Biases are zero-initialised.

    For softmax, the backward pass receives ``dA = y_pred - y_true`` (the
    combined loss-and-softmax derivative) rather than a pure activation
    derivative; the ``backward`` method handles this case explicitly.
    """

    def __init__(self, input_size: int, output_size: int, activation: str = "relu") -> None:
        self.activation = activation

        # He normal initialisation
        self.weights: np.ndarray = np.random.randn(output_size, input_size) * np.sqrt(
            2.0 / input_size
        )
        self.biases: np.ndarray = np.zeros((output_size, 1))

        # Cached values populated during forward pass
        self._last_input: np.ndarray | None = None
        self._last_z: np.ndarray | None = None

        # Gradients populated during backward pass (before update)
        self._dW: np.ndarray | None = None
        self._dB: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Compute the layer output.

        Parameters
        ----------
        x : np.ndarray, shape ``(input_size, batch_size)``
            Batch of column vectors.

        Returns
        -------
        np.ndarray, shape ``(output_size, batch_size)``
            Activated layer output.
        """
        self._last_input = x
        self._last_z = self.weights @ x + self.biases
        return self._activate(self._last_z)

    # ------------------------------------------------------------------
    # Backward pass
    # ------------------------------------------------------------------

    def backward(self, dA: np.ndarray) -> np.ndarray:
        """Compute and store gradients; return the gradient w.r.t. the input.

        Parameters
        ----------
        dA : np.ndarray, shape ``(output_size, batch_size)``
            Gradient flowing in from the next layer.  For the final softmax
            layer this should be ``y_pred - y_true`` (already combined with
            the cross-entropy derivative).

        Returns
        -------
        np.ndarray, shape ``(input_size, batch_size)``
            Gradient w.r.t. this layer's input, to be passed to the previous
            layer.
        """
        if self._last_input is None or self._last_z is None:
            raise RuntimeError("backward() called before forward()")

        # For softmax the incoming gradient already encodes dL/dZ
        if self.activation == "softmax":
            dZ = dA
        else:
            dZ = dA * self._activate_derivative(self._last_z)

        batch_size = self._last_input.shape[1]
        self._dW = (dZ @ self._last_input.T) / batch_size
        self._dB = np.mean(dZ, axis=1, keepdims=True)
        dInput = self.weights.T @ dZ
        return dInput

    def update(self, learning_rate: float) -> None:
        """Apply stored gradients to update weights and biases.

        Parameters
        ----------
        learning_rate : float
            Gradient descent step size.
        """
        if self._dW is None or self._dB is None:
            raise RuntimeError("update() called before backward()")
        self.weights -= learning_rate * self._dW
        self.biases -= learning_rate * self._dB

    # ------------------------------------------------------------------
    # Activation helpers (private)
    # ------------------------------------------------------------------

    def _activate(self, z: np.ndarray) -> np.ndarray:
        """Apply the configured activation function to pre-activation ``z``."""
        if self.activation == "relu":
            return np.maximum(0.0, z)
        if self.activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-z))
        if self.activation == "tanh":
            return np.tanh(z)
        if self.activation == "softmax":
            # Subtract column-wise max for numerical stability
            shifted = z - np.max(z, axis=0, keepdims=True)
            e_z = np.exp(shifted)
            return e_z / np.sum(e_z, axis=0, keepdims=True)
        raise ValueError(f"Unknown activation: '{self.activation}'")

    def _activate_derivative(self, z: np.ndarray) -> np.ndarray:
        """Return the element-wise derivative of the activation at ``z``.

        Note: not used for softmax (handled directly in ``backward``).
        """
        if self.activation == "relu":
            return (z > 0.0).astype(float)
        if self.activation == "sigmoid":
            s = 1.0 / (1.0 + np.exp(-z))
            return s * (1.0 - s)
        if self.activation == "tanh":
            return 1.0 - np.tanh(z) ** 2
        raise ValueError(f"No derivative defined for activation: '{self.activation}'")

    def __repr__(self) -> str:
        in_f = self.weights.shape[1]
        out_f = self.weights.shape[0]
        return f"DenseLayer({in_f} -> {out_f}, activation='{self.activation}')"


# ---------------------------------------------------------------------------


class DropoutLayer:
    """Inverted dropout regularisation layer.

    During training, each neuron is independently zeroed with probability
    ``rate``.  The surviving activations are scaled by ``1 / (1 - rate)``
    (inverted dropout) so that the expected magnitude is unchanged and no
    correction is needed at inference time.

    Parameters
    ----------
    rate : float
        Probability of dropping a unit, in the open interval ``(0, 1)``.
    """

    def __init__(self, rate: float) -> None:
        if not 0.0 < rate < 1.0:
            raise ValueError(f"Dropout rate must be in (0, 1), got {rate}")
        self.rate = rate
        self.training: bool = True
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Apply dropout mask during training; pass through during inference.

        Parameters
        ----------
        x : np.ndarray
            Input activations.

        Returns
        -------
        np.ndarray
            Masked (and scaled) activations during training, or ``x``
            unchanged during inference.
        """
        if self.training:
            self._mask = (np.random.rand(*x.shape) > self.rate).astype(float)
            return x * self._mask / (1.0 - self.rate)
        return x

    def backward(self, dA: np.ndarray) -> np.ndarray:
        """Propagate gradient through the dropout mask.

        During inference (``training=False``) dropout is a no-op in both
        forward and backward, so the gradient passes through unchanged.

        Parameters
        ----------
        dA : np.ndarray
            Gradient from the next layer.

        Returns
        -------
        np.ndarray
            Gradient scaled by the same mask applied in ``forward``, or
            ``dA`` unchanged during inference.
        """
        if not self.training:
            return dA
        if self._mask is None:
            raise RuntimeError("backward() called before forward() in training mode")
        return dA * self._mask / (1.0 - self.rate)

    def update(self, _learning_rate: float) -> None:
        """No-op: dropout has no learnable parameters."""

    def __repr__(self) -> str:
        return f"DropoutLayer(rate={self.rate})"
