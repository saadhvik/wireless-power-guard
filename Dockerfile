FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.10.12 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev
COPY artifacts ./artifacts
COPY --from=web /web/dist ./web/dist
RUN useradd --create-home guard && mkdir /data && chown guard /data
USER guard
ENV WPGUARD_DB=/data/wpguard.db
EXPOSE 8000
HEALTHCHECK CMD ["/app/.venv/bin/python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz')"]
CMD ["/app/.venv/bin/uvicorn", "--factory", "wpguard.server:from_env", "--host", "0.0.0.0", "--port", "8000"]
