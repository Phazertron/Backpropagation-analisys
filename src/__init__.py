"""
Neural Network Experiments – Fondamenti di IA
==============================================
Public re-exports for convenience imports.
"""

from .config import ExperimentConfig
from .layers import DenseLayer, DropoutLayer
from .network import NeuralNetwork

__all__ = ["ExperimentConfig", "DenseLayer", "DropoutLayer", "NeuralNetwork"]
