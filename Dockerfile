FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd -m remember && mkdir /data && chown remember /data
USER remember
ENV REMEMBER_HOME=/data \
    REMEMBER_UPSTREAM=http://host.docker.internal:11434/v1
VOLUME /data
EXPOSE 8765
# Inside a container the server must listen on 0.0.0.0; set REMEMBER_API_KEY and publish the port
# on localhost only:  docker run -p 127.0.0.1:8765:8765 -e REMEMBER_API_KEY=... -v remember:/data remember
CMD ["remember", "serve", "--host", "0.0.0.0"]
