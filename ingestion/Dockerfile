# Build from the repository root: docker build -f ingestion/Dockerfile .
FROM public.ecr.aws/lambda/python:3.13
COPY ingestion/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/app ${LAMBDA_TASK_ROOT}/app
COPY ingestion/lambda_handler.py ${LAMBDA_TASK_ROOT}/
CMD ["lambda_handler.handler"]
