FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    ANN3_DATA_DIR=/data

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Mount the datasets at /data and results at /app/results:
#   docker build -t ann3 .
#   docker run --rm -v "$PWD/data:/data" -v "$PWD/results:/app/results" ann3 ./run_all.sh
CMD ["./run_all.sh"]
