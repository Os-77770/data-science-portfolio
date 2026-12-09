# Product Cost Assistant — Docker image
#
# Builds the Streamlit app and its dependencies. The language and
# embedding models are NOT baked into the image: they download from
# Hugging Face on first use (~90 MB for the embedding model,
# ~2.7 GB for Phi-3-mini), so the first run needs network access and
# a few minutes. Set LLM_MODEL_DIR / EMBEDDING_MODEL_DIR to point at
# local model copies instead of downloading.
#
# Build:  docker build -t product-cost-assistant .
# Run:    docker run -p 8501:8501 product-cost-assistant
#         then open http://localhost:8501
# Checks: docker run --rm product-cost-assistant \
#           python3 src/checks.py --skip-llm

FROM python:3.12-slim

# onnxruntime needs the OpenMP runtime, which the slim image lacks.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first (cached unless requirements change).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the project (see .dockerignore for what is left out).
COPY . .

# Keep the Hugging Face model cache inside the container so the
# downloaded models survive restarts of the same container.
ENV HF_HOME=/app/.cache/huggingface
ENV PYTHONUNBUFFERED=1

EXPOSE 8501

CMD ["streamlit", "run", "src/app.py", \
     "--server.port=8501", "--server.address=0.0.0.0"]
