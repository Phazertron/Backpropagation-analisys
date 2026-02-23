"""
Experiment configuration and constants.

All tuneable hyperparameters are gathered here as a single dataclass so that
experiments are fully reproducible and nothing is scattered as magic numbers
throughout the codebase.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


# ---------------------------------------------------------------------------
# Fixed application-level constants (not tuneable at runtime)
# ---------------------------------------------------------------------------

#: Input dimensionality: 28x28 pixels flattened.
INPUT_SIZE: int = 784

#: Number of output classes (digits 0-9).
NUM_CLASSES: int = 10

#: CSV column names expected / written by the experiment runner.
CSV_COLUMNS: List[str] = [
    "run_id",
    "hidden_layers",
    "activations",
    "dropout",
    "dropout_rate",
    "learning_rate",
    "epochs",
    "val_accuracy",
    "test_accuracy",
    "epoch_losses",
]

#: Supported activation function names.
VALID_ACTIVATIONS = frozenset({"relu", "sigmoid", "tanh"})


# ---------------------------------------------------------------------------
# Experiment configuration dataclass
# ---------------------------------------------------------------------------


@dataclass
class ExperimentConfig:
    """Complete configuration for a sweep of neural network experiments.

    Attributes
    ----------
    data_dir : str
        Root directory where torchvision will store (or look for) datasets.
    train_limit : int
        Number of training samples to load from MNIST (max 60 000).
    test_limit : int
        Number of test samples to load from MNIST (max 10 000).
    val_fraction : float
        Fraction of ``train_limit`` samples held out for validation.
    noise_rate : float
        Fraction of training labels to randomly corrupt (robustness test).
    random_seed : int
        Master seed for NumPy, applied once at experiment startup.
    epochs : int
        Training epochs per run.
    learning_rate : float
        SGD learning rate (constant throughout training).
    batch_size : int
        Mini-batch size.
    architectures : List[List[int]]
        Hidden-layer neuron counts to sweep.  Each inner list describes one
        architecture, e.g. ``[128, 64]`` means two hidden layers.
    activations : List[str]
        Activation function names to sweep (must be in ``VALID_ACTIVATIONS``).
    dropout_rates : List[float]
        Dropout rates to test when dropout is enabled.
    results_dir : str
        Parent directory for timestamped result sub-folders.
    log_filename : str
        Name of the CSV log file inside each result sub-folder.
    gradient_check_epsilon : float
        Finite-difference step for numerical gradient check.
    gradient_check_tolerance : float
        Maximum allowable relative error before the check reports failure.
    gradient_check_n_samples : int
        Number of parameters spot-checked per layer.
    """

    # --- data ---
    data_dir: str = "./data"
    train_limit: int = 5_000
    test_limit: int = 10_000
    val_fraction: float = 0.2
    noise_rate: float = 0.2

    # --- reproducibility ---
    random_seed: int = 42

    # --- training ---
    epochs: int = 30
    learning_rate: float = 0.05
    batch_size: int = 64

    # --- architecture sweep ---
    architectures: List[List[int]] = field(
        default_factory=lambda: [
            [64],
            [128, 64],
            [256, 128, 64],
            [512, 256, 128],
        ]
    )
    activations: List[str] = field(
        default_factory=lambda: ["relu", "sigmoid", "tanh"]
    )
    dropout_rates: List[float] = field(default_factory=lambda: [0.2, 0.5])

    # --- output ---
    results_dir: str = "results"
    log_filename: str = "experiment_log.csv"

    # --- gradient check ---
    gradient_check_epsilon: float = 1e-5
    gradient_check_tolerance: float = 1e-4
    gradient_check_n_samples: int = 5

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        """Validate configuration values after construction."""
        if not 0 < self.val_fraction < 1:
            raise ValueError(f"val_fraction must be in (0, 1), got {self.val_fraction}")
        if not 0.0 <= self.noise_rate < 1.0:
            raise ValueError(f"noise_rate must be in [0, 1), got {self.noise_rate}")
        invalid = set(self.activations) - VALID_ACTIVATIONS
        if invalid:
            raise ValueError(f"Unknown activation(s): {invalid}. Valid: {VALID_ACTIVATIONS}")
        for rate in self.dropout_rates:
            if not 0.0 < rate < 1.0:
                raise ValueError(f"dropout_rate must be in (0, 1), got {rate}")
