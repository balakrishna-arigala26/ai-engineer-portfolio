FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH"
COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
