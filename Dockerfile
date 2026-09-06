FROM python:3.11-slim

WORKDIR /app

# System deps for torch/transformers wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY src/ ./src/

# CPU-only torch FIRST - without this, pip pulls the CUDA/GPU build by
# default (several GB of unused nvidia-* packages) even on machines with
# no GPU at all, which is all this project ever needs.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# dev + eval extras so pytest, moto, and the benchmark/index-building
# scripts all work inside the container without a separate install step.
RUN pip install --no-cache-dir -e ".[dev,eval]"

COPY tests/ ./tests/
COPY scripts/ ./scripts/
COPY data/ ./data/

EXPOSE 8000

CMD ["uvicorn", "promptsentinel.main:app", "--host", "0.0.0.0", "--port", "8000"]
