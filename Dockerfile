FROM python:3.12-slim

WORKDIR /srv/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Registry/experiment artifacts are created at runtime (demo model is
# bootstrapped on first start if the registry is empty).
ENV MLOPS_REGISTRY_DIR=/srv/app/artifacts/registry
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
