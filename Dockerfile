FROM python:3.11-slim

# Avoid writing .pyc files and buffer stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies required for common Python packages
RUN apt-get update \
	&& apt-get install -y --no-install-recommends \
	   build-essential \
	   gcc \
	   git \
	   curl \
	   libpq-dev \
	&& rm -rf /var/lib/apt/lists/*

# Create a non-root user for running the app
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Copy dependency manifest first to leverage Docker layer caching
COPY requirements.txt /app/requirements.txt

# Install Python dependencies
RUN pip install --upgrade pip \
	&& pip install --no-cache-dir -r /app/requirements.txt

# Copy application source
COPY . /app

# Ensure model and data directories exist and are writable by appuser
RUN mkdir -p /app/data /app/models \
	&& chown -R appuser:appuser /app/data /app/models /app

USER appuser

# Expose Streamlit port
EXPOSE 8501

# Healthcheck to ensure container is ready (checks that Streamlit file exists)
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD ["/bin/sh", "-c", "test -f /app/app.py || exit 1"]

# Default entry: run Streamlit (bind to 0.0.0.0 so compose port mapping works)
ENTRYPOINT ["streamlit", "run"]
CMD ["app.py", "--server.port=8501", "--server.address=0.0.0.0"]
