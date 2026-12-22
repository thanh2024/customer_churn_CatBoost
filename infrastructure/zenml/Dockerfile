FROM python:3.11-slim
WORKDIR /opt/zenml
ENV ZENML_ANALYTICS_OPT_IN=false
RUN pip install --no-cache-dir zenml==0.91.2 && zenml integration install s3 -y
COPY configure.py ./
CMD ["python", "configure.py"]
