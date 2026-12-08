FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY configs/ ./configs/
COPY factory/ ./factory/
COPY eval/ ./eval/
COPY tasks/ ./tasks/
COPY results/ ./results/
COPY tests/ ./tests/
COPY .streamlit/ ./.streamlit/
COPY app.py .env.example README.md REPORT.md AUDIT.md ./

CMD ["python", "-m", "eval.benchmark", "demo"]
