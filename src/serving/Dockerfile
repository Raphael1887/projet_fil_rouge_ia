# Stage 1: Builder
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VENV_PATH=/opt/venv

WORKDIR /app

# Création de l'environnement virtuel
RUN python -m venv ${VENV_PATH}
ENV PATH="${VENV_PATH}/bin:${PATH}"

# Installation des dépendances
# On copie depuis la racine du contexte (défini dans docker-compose)
COPY src/serving/requirements-api.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-api.txt

# Stage 2: Final
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VENV_PATH=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH="/app" 
# ^^^ IMPORTANT : Permet à Python de trouver le module 'src'

WORKDIR /app

# Copie de l'environnement virtuel depuis le builder
COPY --from=builder ${VENV_PATH} ${VENV_PATH}

# Copie du code source complet
COPY src ./src

# Création de l'utilisateur non-root pour la sécurité
RUN useradd --create-home --uid 1001 appuser && \
    chown -R appuser:appuser /app

USER 1001

EXPOSE 8000

# Healthcheck intégré
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"

# Lancement de l'application
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]