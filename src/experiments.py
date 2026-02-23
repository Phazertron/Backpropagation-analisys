"""
Experiment orchestration.

Runs the full hyperparameter sweep defined in ``ExperimentConfig``, writes
results to a timestamped CSV file, and logs progress to both console and a
log file inside the results folder.
"""

from __future__ import annotations

import csv
import json
import logging
import logging.handlers
import os
from datetime import datetime
from typing import List

import numpy as np

from .config import CSV_COLUMNS, INPUT_SIZE, NUM_CLASSES, ExperimentConfig
from .data import add_label_noise, load_mnist_split, normalise, train_val_split
from .layers import DenseLayer, DropoutLayer
from .network import NeuralNetwork
from .training import evaluate, gradient_check, train

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------


def setup_logging(log_dir: str) -> None:
    """Configure the root logger with a console handler and a rotating file handler.

    Console output is restricted to INFO level; the file captures DEBUG and
    above so that detailed gradient-check results and per-batch statistics
    are always available for post-mortem inspection.

    Parameters
    ----------
    log_dir : str
        Directory in which ``experiment.log`` will be created.
    """
    os.makedirs(log_dir, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # --- console ---
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    root.addHandler(console_handler)

    # --- file (rotating, max 5 MB × 3 backups) ---
    log_path = os.path.join(log_dir, "experiment.log")
    file_handler = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    root.addHandler(file_handler)

    logger.info("Logging initialised – file: %s", log_path)


# ---------------------------------------------------------------------------
# Network builder
# ---------------------------------------------------------------------------


def build_network(
    hidden_layers: List[int],
    activation: str,
    dropout: bool,
    dropout_rate: float,
) -> NeuralNetwork:
    """Construct a NeuralNetwork from a compact specification.

    Parameters
    ----------
    hidden_layers : list of int
        Neuron counts for each hidden layer.
    activation : str
        Activation function shared by all hidden layers.
    dropout : bool
        Whether to insert a DropoutLayer after each hidden DenseLayer.
    dropout_rate : float
        Dropout probability (ignored when ``dropout=False``).

    Returns
    -------
    NeuralNetwork
        Fully initialised network ready for training.
    """
    layers = []
    in_size = INPUT_SIZE

    for out_size in hidden_layers:
        layers.append(DenseLayer(in_size, out_size, activation=activation))
        if dropout:
            layers.append(DropoutLayer(dropout_rate))
        in_size = out_size

    layers.append(DenseLayer(in_size, NUM_CLASSES, activation="softmax"))
    return NeuralNetwork(layers)


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------


def run_experiments(cfg: ExperimentConfig) -> str:
    """Execute the full hyperparameter sweep defined in ``cfg``.

    Steps
    -----
    1. Create a timestamped results folder and initialise logging.
    2. Load and preprocess the MNIST dataset.
    3. Optionally run a gradient check on a small pilot network.
    4. Iterate over all combinations of architecture, activation, and dropout.
    5. Write per-run metrics to a CSV log.

    Parameters
    ----------
    cfg : ExperimentConfig
        Fully populated experiment configuration.

    Returns
    -------
    str
        Absolute path to the results folder.
    """
    # --- results folder ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = os.path.join(cfg.results_dir, f"run_{timestamp}")
    os.makedirs(result_dir, exist_ok=True)

    setup_logging(result_dir)
    logger.info("Results will be written to: %s", os.path.abspath(result_dir))

    # --- reproducibility ---
    np.random.seed(cfg.random_seed)
    rng = np.random.default_rng(cfg.random_seed)
    logger.info("Random seed: %d", cfg.random_seed)

    # --- data ---
    logger.info("Loading MNIST training split (limit=%d)…", cfg.train_limit)
    X_all, Y_all = load_mnist_split(
        cfg.data_dir, train=True, limit=cfg.train_limit, augment=True
    )

    logger.info("Loading MNIST test split (limit=%d)…", cfg.test_limit)
    X_test, Y_test = load_mnist_split(
        cfg.data_dir, train=False, limit=cfg.test_limit, augment=False
    )

    if cfg.noise_rate > 0.0:
        logger.info("Injecting %.0f%% label noise into training set…", cfg.noise_rate * 100)
        Y_all = add_label_noise(Y_all, cfg.noise_rate, rng)

    X_train, X_val, Y_train, Y_val = train_val_split(X_all, Y_all, cfg.val_fraction)
    logger.info(
        "Split sizes – train: %d, val: %d, test: %d",
        X_train.shape[0],
        X_val.shape[0],
        X_test.shape[0],
    )

    X_train, X_val, X_test = normalise(X_train, X_val, X_test)

    # --- gradient check (smoke test on a small network) ---
    logger.info("Running pre-training gradient check…")
    pilot_net = build_network([32], "relu", dropout=False, dropout_rate=0.0)
    gc_x = X_train[:8].T
    gc_y = Y_train[:8].T
    gc_passed = gradient_check(
        pilot_net,
        gc_x,
        gc_y,
        epsilon=cfg.gradient_check_epsilon,
        tolerance=cfg.gradient_check_tolerance,
        n_samples=cfg.gradient_check_n_samples,
        rng=rng,
    )
    if not gc_passed:
        logger.warning("Gradient check failed – proceeding, but results may be unreliable.")

    # --- experiment sweep ---
    csv_path = os.path.join(result_dir, cfg.log_filename)
    logger.info("Starting sweep. CSV log: %s", csv_path)

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)

        run_id = 0
        dropout_configs = [(False, 0.0)] + [(True, r) for r in cfg.dropout_rates]

        for use_dropout, d_rate in dropout_configs:
            for hidden_dims in cfg.architectures:
                for act in cfg.activations:
                    logger.info(
                        "[Run %d] arch=%s  activation=%s  dropout=%s  rate=%.2f",
                        run_id,
                        hidden_dims,
                        act,
                        use_dropout,
                        d_rate,
                    )

                    net = build_network(hidden_dims, act, use_dropout, d_rate)
                    np.random.seed(cfg.random_seed + run_id)
                    run_rng = np.random.default_rng(cfg.random_seed + run_id)

                    losses = train(
                        net,
                        X_train,
                        Y_train,
                        epochs=cfg.epochs,
                        learning_rate=cfg.learning_rate,
                        batch_size=cfg.batch_size,
                        rng=run_rng,
                    )

                    val_acc = evaluate(net, X_val, Y_val)
                    test_acc = evaluate(net, X_test, Y_test)

                    logger.info(
                        "[Run %d] val_acc=%.2f%%  test_acc=%.2f%%", run_id, val_acc, test_acc
                    )

                    writer.writerow([
                        run_id,
                        json.dumps(hidden_dims),
                        json.dumps([act] * len(hidden_dims)),
                        use_dropout,
                        d_rate,
                        cfg.learning_rate,
                        cfg.epochs,
                        round(val_acc, 4),
                        round(test_acc, 4),
                        json.dumps([round(l, 6) for l in losses]),
                    ])
                    fh.flush()  # write immediately so partial results survive crashes

                    run_id += 1

    logger.info("Sweep complete. Total runs: %d", run_id)
    return os.path.abspath(result_dir)
