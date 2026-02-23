"""
Entry point for the neural network experiment suite.

Usage
-----
    python main.py

All hyperparameters can be adjusted in ``src/config.py``
(``ExperimentConfig`` dataclass).

After the sweep finishes the analyzer runs automatically, generating four
plots and a ``summary.md`` conclusions report alongside the CSV log.
"""

import os
import sys

from src.config import ExperimentConfig
from src.experiments import run_experiments
import analyzer


def main() -> int:
    """Run the experiment sweep then automatically analyze the results."""
    cfg = ExperimentConfig()

    try:
        result_dir = run_experiments(cfg)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
        return 130
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] Experiment failed: {exc}", file=sys.stderr)
        raise

    print(f"\n[INFO] Sweep complete. Results written to: {result_dir}")

    csv_path = os.path.join(result_dir, cfg.log_filename)
    print("[INFO] Running analyzer…")
    exit_code = analyzer.main(csv_path)
    if exit_code != 0:
        print("[WARN] Analyzer reported an error; check the log for details.", file=sys.stderr)

    print(f"[INFO] All done. Open {result_dir}/ to view plots and summary.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
