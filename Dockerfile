FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY modeldeploy ./modeldeploy
RUN pip install --no-cache-dir -e . && \
    useradd -m -u 1001 mdy
USER mdy
EXPOSE 8000
ENTRYPOINT ["modeldeploy", "serve", "--host", "0.0.0.0"]
