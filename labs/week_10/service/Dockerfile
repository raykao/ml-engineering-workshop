# Build context is assembled by labs/week_10/image.py: requirements.txt, labs/ (only the modules
# the service imports) and bundle/ (model.onnx, manifest.json, SHA256SUMS).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_BUNDLE=/model

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Rarely-changing layers first: dependencies, then code, then the model (the layer most likely
# to change per release).
COPY labs/ labs/
COPY bundle/ /model/

# Numeric UID, so Kubernetes `runAsNonRoot` can verify it without looking up /etc/passwd.
USER 10001:10001
EXPOSE 8080
CMD ["uvicorn", "labs.week_10.service.app:app_from_env", "--factory", \
     "--host", "0.0.0.0", "--port", "8080", "--no-server-header"]
