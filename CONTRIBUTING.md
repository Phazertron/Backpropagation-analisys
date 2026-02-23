# Contributing

Thank you for your interest in contributing to this project.
As an academic repository, contributions are welcome in the form of bug fixes,
documentation improvements, or experiment extensions.

## Getting started

1. **Fork** the repository and clone your fork.
2. **Set up** the development environment (see [README – Getting Started](README.md#getting-started)).
3. **Create a branch** for your change:
   ```bash
   git checkout -b feature/your-feature-name
   ```

## Code style

- Python 3.11+, follow [PEP 8](https://peps.python.org/pep-0008/).
- Every public class and function must have a NumPy-style docstring.
- No magic numbers – add named constants to `src/config.py`.
- No emoji in source code or log messages.
- Keep modules focused: layer math in `layers.py`, data I/O in `data.py`, etc.

## Testing your changes

Before submitting, verify that the gradient check passes on a small network:

```python
from src.layers import DenseLayer
from src.network import NeuralNetwork
from src.training import gradient_check
import numpy as np

net = NeuralNetwork([DenseLayer(784, 32, "relu"), DenseLayer(32, 10, "softmax")])
rng = np.random.default_rng(0)
x = rng.standard_normal((784, 8)).astype("float32")
y = np.eye(10)[:8].T.astype("float32")
assert gradient_check(net, x, y), "Gradient check failed!"
```

## Pull requests

- Keep PRs focused: one feature or fix per PR.
- Describe *what* changed and *why* in the PR description.
- Reference any relevant issue numbers.

## Reporting issues

Open a GitHub issue with:
- A short, descriptive title.
- Steps to reproduce (if applicable).
- Expected vs. actual behaviour.
- Python version and OS.
