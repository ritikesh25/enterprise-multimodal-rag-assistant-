FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
COPY requirements-audio.txt .
ARG WITH_AUDIO=false
RUN pip install --no-cache-dir -r requirements.txt && if [ "$WITH_AUDIO" = "true" ]; then pip install --no-cache-dir -r requirements-audio.txt; fi
COPY src ./src
COPY api ./api
COPY ui ./ui
ENV PYTHONPATH=/app/src
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
