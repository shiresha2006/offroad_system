FROM python:3.11-slim

# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Python dependencies (cached layer) ───────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application source ────────────────────────────────────────────────────────
COPY backend/  ./backend/
COPY config/   ./config/
COPY models/   ./models/

# ── Non-root user (security best practice) ───────────────────────────────────
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 5000

# ── Gunicorn for production ───────────────────────────────────────────────────
CMD ["gunicorn", "backend.app:create_app()", \
     "--bind", "0.0.0.0:5000", \
     "--workers", "2", \
     "--timeout", "120", \
     "--log-level", "info"]
