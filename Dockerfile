FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY src ./src
COPY tests ./tests
COPY docs ./docs

EXPOSE 18614

CMD ["python3", "-m", "cork_elastic.cli", "serve", "--host", "0.0.0.0", "--port", "18614"]
