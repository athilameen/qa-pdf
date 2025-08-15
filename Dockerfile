FROM python:3.9-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/data/.cache/huggingface \
    HUGGINGFACE_HUB_CACHE=/data/.cache/huggingface/hub \
    TRANSFORMERS_CACHE=/data/.cache/huggingface \
    HOME=/home/user

# Install only essential dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    gcc \
    python3-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create directories with proper permissions
RUN mkdir -p /data/.cache/huggingface/hub /home/user && \
    chown -R 1000:1000 /data /home/user && \
    chmod -R 775 /data /home/user

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]