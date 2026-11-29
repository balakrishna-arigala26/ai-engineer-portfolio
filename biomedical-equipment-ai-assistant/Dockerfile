FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache

ENV PATH="/app/.venv/bin:$PATH"
COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
