# Single image, two entrypoints (flask / streamlit) selected via CMD
# override in docker-compose.yml. Keeps one dependency set to build.
FROM python:3.12-slim

WORKDIR /app

# System deps needed by matplotlib/seaborn at build/runtime are minimal
# on slim + Agg backend, so no extra apt packages are required.

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p uploads outputs

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

EXPOSE 5000 8501

# Default command; overridden per-service in docker-compose.yml
CMD ["python", "-m", "backend.app"]
