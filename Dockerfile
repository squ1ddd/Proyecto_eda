# Image légère compatible Windows/Mac/Linux
FROM python:3.12-slim

# Evite le buffer sur les logs
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Dépendances système si besoin (ex: pandas/numpy)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc && \
    rm -rf /var/lib/apt/lists/*

# Crée le dossier de travail
WORKDIR /app

# Copie d'abord les deps pour profiter du cache
COPY requirements.txt /app/requirements.txt
RUN pip install -r requirements.txt

# Copie du code
COPY . /app

# Commande par défaut (modifie selon ton projet)
CMD ["python", "main.py"]