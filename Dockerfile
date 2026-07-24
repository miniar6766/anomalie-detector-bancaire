FROM python:3.12-slim

LABEL maintainer="prediction"
LABEL description="API Détection d'Anomalies Bancaires"
LABEL version="1.0.0"

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi==0.115.0 \
    uvicorn==0.30.0 \
    scikit-learn \
    pandas \
    numpy>=2.0.0 \
    pydantic==2.7.0

RUN pip install --no-cache-dir torch --extra-index-url https://download.pytorch.org/whl/cpu

COPY main.py .
COPY autoencoder_model.pth .
COPY scaler.pkl .
COPY init_database.py .
COPY banking_transactions.db .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
