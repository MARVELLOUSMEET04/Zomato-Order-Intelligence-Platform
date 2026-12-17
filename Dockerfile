FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY frontend ./frontend
COPY guardrails ./guardrails
COPY src ./src
COPY mlops ./mlops
COPY prompts ./prompts
COPY data/restaurants.csv ./data/restaurants.csv
COPY data/help_center.json ./data/help_center.json
COPY models ./models

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
