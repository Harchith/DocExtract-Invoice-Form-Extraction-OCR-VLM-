# CPU image: OCR + layout extractor behind FastAPI. For the LLM path install requirements.txt and set DOCEXTRACT_LLM=<model id>.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-ci.txt .
RUN pip install --no-cache-dir -r requirements-ci.txt
COPY docextract ./docextract
EXPOSE 8000
CMD ["uvicorn", "docextract.api:app", "--host", "0.0.0.0", "--port", "8000"]
