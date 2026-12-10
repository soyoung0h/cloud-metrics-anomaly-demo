# Container that runs the full demo with the same library versions used for the results.
FROM python:3.13-slim

# git is needed to download the public NAB benchmark data.
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install pinned Python libraries first, so this layer is cached between builds.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download only the AWS CloudWatch data and the anomaly labels from NAB.
RUN git clone --depth 1 --filter=blob:none --sparse https://github.com/numenta/NAB.git /data/NAB \
    && git -C /data/NAB sparse-checkout set data/realAWSCloudwatch labels

COPY cloud_metrics_demo.py .

# Running the container prints both result tables.
CMD ["python", "cloud_metrics_demo.py", "--nab", "/data/NAB"]
