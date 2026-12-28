# The whole stream in one small container: Kafka, producer, scorer and API. See docker-compose.yml for the
# version with one container per part.
FROM apache/kafka-native:4.4.0 AS kafka

FROM python:3.11-slim AS app
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd --create-home app
COPY models ./models
ENV PYTHONUNBUFFERED=1 FRAUD_ROOT=/app OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2

# The payments come from the public mirror at build time; they are not part of the repository.
FROM app AS replay
RUN python -m fraud_stream.replay /app/data/replay.npz

FROM app AS parts
COPY --from=replay /app/data ./data
USER app

FROM parts AS stream
COPY --from=kafka --chown=app:app /opt/kafka /opt/kafka
COPY --from=kafka /etc/kafka/docker /etc/kafka/docker
COPY docker ./docker
ENV BROKER_COMMAND=/app/docker/broker.sh KAFKA_BOOTSTRAP=127.0.0.1:9092
EXPOSE 8000
CMD ["python", "-m", "fraud_stream.run_all"]
