FROM python:3.12-slim

# Set build/run environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8080

WORKDIR /app

# Copy dependency configuration
COPY pyproject.toml .

# Install dependencies (using pip since it's inside a Dockerfile)
RUN pip install --no-cache-dir .

# Copy application code
COPY main.py .

# Expose port and start FastAPI server
EXPOSE 8080
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
