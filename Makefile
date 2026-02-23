# ---------------------------------------------------------------------------
# Makefile – Fondamenti di IA / Neural Network Experiments
# Targets: setup | run | analyze | clean | docker-build | docker-run | help
# ---------------------------------------------------------------------------

PYTHON   := .venv/bin/python
PIP      := .venv/bin/pip
IMAGE    := fondamenti-ia

.PHONY: help setup run analyze clean docker-build docker-run

# Default target
help:
	@echo ""
	@echo "  Neural Network Experiments – available targets:"
	@echo ""
	@echo "    setup        Create .venv and install dependencies"
	@echo "    run          Run the full experiment sweep"
	@echo "    analyze      Generate plots from the latest results CSV"
	@echo "    clean        Remove generated results and plots"
	@echo "    docker-build Build the Docker image"
	@echo "    docker-run   Run the experiment inside Docker"
	@echo ""

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "Setup complete. Activate with: source .venv/bin/activate"

run:
	$(PYTHON) main.py

analyze:
	$(PYTHON) analyzer.py

clean:
	rm -rf results/ __pycache__/ src/__pycache__/
	find . -name "*.pyc" -delete
	find . -name "*.png" -delete

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm \
		-v "$(CURDIR)/results:/app/results" \
		-v "$(CURDIR)/data:/app/data" \
		$(IMAGE)
