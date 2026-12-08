# pigment-paint MCP server (stdio).
#   docker build -t pigment-paint .
#   docker run -i --rm -v "$PWD/out:/app/out" pigment-paint
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -e ".[mcp]"

RUN useradd --create-home pigment && chown -R pigment /app
USER pigment
ENV NUMBA_CACHE_DIR=/tmp/numba PYTHONUNBUFFERED=1

CMD ["pigment-paint", "mcp"]
