FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel

ENV CUDA_HOME=/usr/local/cuda-12.1
ENV HF_HOME=/app/cache
ENV TRANSFORMERS_OFFLINE=1
ENV HF_DATASETS_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY . .

RUN pip install --no-cache-dir --no-build-isolation -r requirements.txt
RUN chmod +x build_groundingdino_ext.sh && ./build_groundingdino_ext.sh

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

# uvicorn main:app --host 0.0.0.0 --port 8000
# docker build -t grounded-sam2-api .
# docker run --gpus all -p 8000:8000 grounded-sam2-api