# Two images from one file, as in the workshop (rav94/sagemaker-ai-signal-to-action-workshop, MIT;
# see THIRD_PARTY_NOTICES.md). Changed for this project: Python 3.14, LightGBM's OpenMP library,
# and the student-risk scripts.
#   training: runs prepare.py and evaluate.py (Processing jobs) and train.py (Training job)
#   serving:  runs serve.py on port 8080 for the real-time endpoint
FROM python:3.14.11-slim AS base
# LightGBM needs the GNU OpenMP runtime, which the slim image leaves out.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/program
COPY requirements-image.txt .
RUN python -m pip install --no-cache-dir -r requirements-image.txt
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

FROM base AS training
COPY src/ml/prepare.py src/ml/train.py src/ml/evaluate.py ./
# Custom images do not get SageMaker's SM_* variables, so point the scripts at the standard paths.
ENV SM_CHANNEL_TRAIN=/opt/ml/input/data/train \
    SM_MODEL_DIR=/opt/ml/model
ENTRYPOINT ["python", "train.py"]

FROM base AS serving
COPY src/ml/inference.py src/ml/serve.py ./
EXPOSE 8080
ENTRYPOINT ["python", "serve.py"]
CMD ["serve"]
