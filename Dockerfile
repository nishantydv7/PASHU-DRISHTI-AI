FROM python:3.12-slim AS export
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
RUN pip install --no-cache-dir ultralytics==8.4.268 onnx==1.24.0 onnxruntime==1.32.0
COPY models/*.pth models/
COPY export_onnx.py .
RUN python export_onnx.py
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt
COPY --from=export /app/models/*.onnx models/
COPY app_onnx.py index.html ./
COPY assets ./assets
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CMD ["sh","-c","exec uvicorn app_onnx:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --limit-concurrency 4"]
