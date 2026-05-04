FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --upgrade pip setuptools wheel

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118
COPY requirements.lock.txt /app/
RUN pip install --no-cache-dir torch==2.3.1 --index-url ${TORCH_INDEX_URL} && \
    pip install --no-cache-dir -r /app/requirements.lock.txt

RUN mkdir -p /app/logs /app/data

COPY src/ /app/src/
COPY data/ /app/data/
COPY phishing_model/ /app/phishing_model/
COPY models/ /app/models/
COPY logs/ /app/logs/

EXPOSE 25 8000

RUN pip install --no-cache-dir supervisor

COPY supervisord.conf /etc/supervisor/conf.d/supervisord.conf
COPY gateway_config.json /app/

CMD ["/usr/local/bin/supervisord", "-c", "/etc/supervisor/conf.d/supervisord.conf"]
