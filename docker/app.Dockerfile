# API + worker image (GPU). Build from the traffic-ai folder:
#   docker compose --profile app build app
# Weights are mounted, not baked in; build TensorRT engines inside the running
# container on the target GPU (engines are not portable).

# ---- dashboard
FROM node:20-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

# ---- runtime: Ultralytics image already has torch + CUDA + OpenCV + ffmpeg
FROM ultralytics/ultralytics:latest
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt fastapi "uvicorn[standard]" python-multipart \
        python-dotenv redis pydantic pyyaml scipy
COPY core/ core/
COPY services/ services/
COPY api/ api/
COPY tools/ tools/
COPY eval/ eval/
COPY db/ db/
COPY configs/ configs/
COPY --from=web /web/dist web/dist
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
EXPOSE 8610
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8610"]
