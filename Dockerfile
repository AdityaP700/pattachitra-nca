FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch first (keeps image small for Hugging Face Spaces / Render / Fly.io)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY server/requirements.txt ./server/requirements.txt
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" websockets pyyaml numpy

COPY nca/ ./nca/
COPY server/ ./server/
COPY data/hall_of_kills.json ./data/hall_of_kills.json

RUN mkdir -p logs data

# Hugging Face Spaces uses port 7860 by default; Render/Fly inject $PORT
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn server.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
