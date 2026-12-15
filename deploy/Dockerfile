FROM python:3.11-slim AS fetcher
RUN python -c "import urllib.request as u, pathlib; pathlib.Path('/base').mkdir(); [u.urlretrieve('https://huggingface.co/Salesforce/codegen-350M-mono/resolve/d9107f71cca463240db1143f4a75a927a27fcb27/'+f, '/base/'+f) for f in ['config.json','pytorch_model.bin']]"

FROM scratch AS download
COPY --from=fetcher /base/ /

FROM python:3.11-slim
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter
ENV HOME=/tmp HF_HOME=/tmp/hf PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    CODEGEN_BASE=/opt/base PORT=8080 AWS_LWA_PORT=8080 AWS_LWA_READINESS_CHECK_PATH=/health \
    HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
WORKDIR /app
COPY requirements-lab.txt ./
RUN pip install --no-cache-dir --retries 6 --timeout 120 --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu && \
    pip install --no-cache-dir --retries 6 --timeout 120 -r requirements-lab.txt
COPY --from=download /config.json /pytorch_model.bin /opt/base/
RUN echo '90e20f4887289739a435452f26974d97937adb41485f9c1a7b3d3810aac6773d  /opt/base/pytorch_model.bin' | sha256sum -c -
COPY models/lora_adapters/ models/lora_adapters/
COPY assets/ assets/
COPY lab.py index.html ./
ENV USER=codegen TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor
CMD ["python","lab.py"]
