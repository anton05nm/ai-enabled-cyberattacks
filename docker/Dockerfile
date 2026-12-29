# Build from the repository root:
#   docker build -f docker/Dockerfile -t adversarial-benchmark .
FROM python:3.14-slim
WORKDIR /app
COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt
COPY . .
CMD ["sh", "-c", "pytest tests/ -v && python benchmarks/run_benchmark.py"]
