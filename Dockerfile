# ---------------------------------------------------------------------------
# Dockerfile – Fondamenti di IA / Neural Network Experiments
# ---------------------------------------------------------------------------
# Build:  docker build -t fondamenti-ia .
# Run:    docker run --rm -v $(pwd)/results:/app/results fondamenti-ia
# ---------------------------------------------------------------------------

FROM python:3.11-slim

LABEL maintainer="Claudio Bendini"
LABEL description="Neural network experiments from scratch – Fondamenti di IA"

WORKDIR /app

# Install dependencies first (layer is cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY src/  ./src/
COPY main.py analyzer.py ./

# Create persistent-mount directories
RUN mkdir -p /app/data /app/results

# Datasets and results are expected to be mounted at runtime, e.g.:
#   docker run --rm \
#     -v $(pwd)/data:/app/data \
#     -v $(pwd)/results:/app/results \
#     fondamenti-ia

CMD ["python", "main.py"]
