#!/bin/sh
# Start the native Kafka broker with the small configuration next to this script.
set -e
export CLUSTER_ID="${CLUSTER_ID:-5L6g3nShT-eMCtK--X86sw}"
/opt/kafka/kafka.Kafka setup --default-configs-dir /etc/kafka/docker --mounted-configs-dir "$(dirname "$0")" \
  --final-configs-dir /opt/kafka/config
exec /opt/kafka/kafka.Kafka start --config /opt/kafka/config/server.properties \
  -Dkafka.logs.dir=/tmp/kafka-logs -Dlog4j2.configurationFile=file:/opt/kafka/config/log4j2.yaml \
  "-Xmx${BROKER_HEAP:-128m}"
