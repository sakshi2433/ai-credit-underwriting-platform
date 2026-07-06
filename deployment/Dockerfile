# deployment/Dockerfile
# Multi-stage build for the Credit Underwriting Engine FastAPI backend.
#
# Why multi-stage?
#   Stage 1 (builder): installs all dependencies including build tools,
#   compilers, and headers needed to compile wheels (LightGBM, scikit-learn,
#   psycopg2). These tools add ~400MB to the image.
#   Stage 2 (runtime): copies only the installed packages and app code.
#   Final image is ~600MB instead of ~1.1GB — faster pulls, smaller attack surface.
#
# Why Python 3.11-slim?
#   3.11 gives ~25% faster CPython than 3.10 on CPU-bound code (important
#   for LightGBM inference). Slim removes apt cache and doc files. Alpine
#   would be smaller but causes binary incompatibility with many ML wheels
#   (scipy, lightgbm ship manylinux wheels that require glibc, not musl).

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — Builder
# ══════════════════════════════════════════════════════════════════════════════

FROM python:3.11-slim AS builder

# Build-time dependencies for compiling Python extensions.
# libgomp1: required by LightGBM for OpenMP parallelism.
# libpq-dev: required by psycopg2 (PostgreSQL adapter) to compile.
# gcc / g++: required for any package without a pre-built wheel.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libgomp1 \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy requirements first — Docker layer caching means this layer is only
# rebuilt when requirements.txt changes, not on every code change.
# This is the single most impactful Dockerfile optimisation for ML projects.
COPY requirements.txt .

# Install to a local directory so we can copy it cleanly to the runtime stage.
# --no-cache-dir: don't store pip's download cache in the image layer.
# --prefix: install to /install so the runtime stage can COPY just this dir.
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — Runtime
# ══════════════════════════════════════════════════════════════════════════════

FROM python:3.11-slim AS runtime

# Runtime system dependencies only.
# libgomp1: LightGBM OpenMP (runtime, not build-time — different package).
# libpq5: PostgreSQL client library (runtime version of libpq-dev).
# curl: used by Docker health check below.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder stage
COPY --from=builder /install /usr/local

# ── Security: non-root user ───────────────────────────────────────────────────
# Running as root inside a container is a security risk:
# if an attacker escapes the container, they have root on the host.
# Create a dedicated user with no shell and no home directory.
# UID/GID 1000 is the conventional first non-root user.
RUN groupadd --gid 1000 appgroup \
    && useradd --uid 1000 --gid appgroup --no-create-home --shell /bin/false appuser

WORKDIR /app

# Copy application source.
# .dockerignore should exclude: .git, __pycache__, *.pyc, .env,
# monitoring/reports, data/explanations, models/*.pkl (large binaries
# are mounted as volumes or copied separately in production).
COPY --chown=appuser:appgroup . .

# Create directories the app writes to at runtime.
# Owned by appuser so the process can write without sudo.
RUN mkdir -p \
    data/explanations \
    monitoring/reports \
    models \
    && chown -R appuser:appgroup /app

USER appuser

# ── Environment defaults ──────────────────────────────────────────────────────
# These are overridden by docker-compose.yml or Kubernetes secrets.
# DATABASE_URL and JWT_SECRET_KEY must always be overridden in production —
# never commit real values here.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    PORT=8000 \
    WORKERS=2 \
    DATABASE_URL=postgresql://credit_user:credit_pass@db:5432/credit_underwriting \
    JWT_SECRET_KEY=change-me-in-production \
    JWT_EXPIRE_MINUTES=60

# ── Port ──────────────────────────────────────────────────────────────────────
# EXPOSE is documentation — it doesn't publish the port.
# The actual port mapping is in docker-compose.yml.
EXPOSE 8000

# ── Health check ──────────────────────────────────────────────────────────────
# Docker and Compose use this to determine if the container is healthy.
# Kubernetes uses readiness/liveness probes instead (see deployment.yaml).
# --fail: return non-zero exit code on HTTP 4xx/5xx.
# --silent: suppress progress output.
# Interval: check every 30s. Timeout: fail if no response in 10s.
# Start-period: give the app 40s to load ML artifacts before checking.
# Retries: mark unhealthy after 3 consecutive failures.
HEALTHCHECK \
    --interval=30s \
    --timeout=10s \
    --start-period=40s \
    --retries=3 \
    CMD curl --fail --silent http://localhost:8000/health || exit 1

# ── Entrypoint ────────────────────────────────────────────────────────────────
# Uvicorn with:
#   --host 0.0.0.0     : bind to all interfaces (not just loopback)
#   --port $PORT       : configurable via env
#   --workers $WORKERS : 2 workers = parallelism without OOM on 2GB container
#   --proxy-headers    : trust X-Forwarded-For from NGINX (needed for rate limiting)
#   --forwarded-allow-ips="*" : accept proxy headers from NGINX container
#
# Why not gunicorn + uvicorn workers?
#   For a containerised deployment behind NGINX, uvicorn's --workers flag
#   is simpler and sufficient. Gunicorn adds value when you need graceful
#   worker recycling on memory leaks — add it if inference memory grows unbounded.
#
# Why not --reload?
#   --reload watches for file changes and restarts workers. Only for development.
#   In production, a new Docker image is the correct way to deploy code changes.

CMD ["sh", "-c", \
     "uvicorn api.main:app \
     --host 0.0.0.0 \
     --port $PORT \
     --workers $WORKERS \
     --proxy-headers \
     --forwarded-allow-ips='*'"]