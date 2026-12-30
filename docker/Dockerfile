# Image de l'API (contexte de construction : racine du projet)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Les dépendances d'abord, pour profiter du cache Docker.
# MLflow est retiré : l'API charge le modèle exporté et n'en a pas besoin.
COPY requirements.txt .
RUN grep -v '^mlflow' requirements.txt > requirements-image.txt \
    && pip install --no-cache-dir -r requirements-image.txt

COPY api/ api/

# L'API ne tourne pas en administrateur.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
