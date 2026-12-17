FROM ollama/ollama:latest AS ollama
FROM python:3.11-slim-trixie

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
COPY --from=ollama /usr/bin/ollama /usr/local/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama

ENV HOME=/home/app PYTHONPATH=/app PYTHONUNBUFFERED=1 \
    OLLAMA_HOST=127.0.0.1:11434 OLLAMA_MODELS=/home/app/ollama-models \
    OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 \
    HF_HUB_DISABLE_TELEMETRY=1 ANONYMIZED_TELEMETRY=FALSE \
    TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check \
    && chown app:app /app
COPY --chown=app:app app ./app
COPY --chown=app:app frontend ./frontend
COPY --chown=app:app guardrails ./guardrails
COPY --chown=app:app src ./src
COPY --chown=app:app mlops ./mlops
COPY --chown=app:app prompts ./prompts
COPY --chown=app:app data ./data
COPY --chown=app:app models ./models
COPY --chown=app:app showcase.py .

USER app
RUN mkdir -p reports && python showcase.py prepare
ENV HF_HUB_OFFLINE=1
EXPOSE 7860
CMD ["python", "showcase.py", "serve"]
