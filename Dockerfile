# Build from the repository root: docker build -t cnt-dashboard .
FROM python:3.12-slim AS dependencies

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY dashboard/requirements-lock.txt /tmp/cnt-requirements.txt
RUN python -m venv /opt/cnt-venv \
    && /opt/cnt-venv/bin/python -m pip install --no-cache-dir -r /tmp/cnt-requirements.txt

FROM python:3.12-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 cnt
COPY --from=dependencies /opt/cnt-venv /opt/cnt-venv
COPY --chown=cnt:cnt dashboard/ /app/dashboard/
COPY LICENSE /app/LICENSE

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    NUMBA_NUM_THREADS=1 \
    NUMBA_CACHE_DIR=/tmp/cnt-numba-cache \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app/dashboard
USER cnt
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["/opt/cnt-venv/bin/python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8501') + '/_stcore/health', timeout=3).read()"]

# The launcher initializes Brian2 on the main thread. A direct `streamlit run`
# command bypasses that initialization. `exec` forwards host shutdown signals.
CMD ["sh", "-c", "exec /opt/cnt-venv/bin/python launch.py --server.address=0.0.0.0 --server.port=${PORT:-8501} --server.headless=true"]
