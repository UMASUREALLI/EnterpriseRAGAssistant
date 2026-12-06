
FROM node:22-alpine AS frontend-build
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# 1. Select Python base image
FROM python:3.10-slim

# 2. Set working directory
WORKDIR /app

# 3. Configure Python
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
ENV TOKENIZERS_PARALLELISM=false
ENV HF_HOME=/opt/huggingface

RUN apt-get update && \
    apt-get install --no-install-recommends -y libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# 4. Copy dependency file first
COPY requirements.txt .

#5. Install CPU-only PyTorch
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    "torch>=2.2"

# Install remaining dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Cache both ML models in the image so production startup does not depend on
# reaching Hugging Face.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# Use only the model files baked into the production image at runtime.
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

# 6. Copy application code
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY --from=frontend-build /frontend/dist ./frontend/dist/

# 7. Create directories for persistent data
RUN mkdir -p /app/data/documents \
    /app/data/chroma_db \
    /app/data/uploads && \
    useradd --create-home --uid 10001 appuser && \
    chown -R appuser:appuser /app /opt/huggingface

USER appuser

# 8. Document application port
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

# 9. Start FastAPI
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips=*"]
