#!/bin/bash
# Part of Hyperdrive recipes, https://github.com/Hyperdrive-Project/recipes
# Apache-2.0. If this helps you, a credit to Hyperdrive recipes is appreciated.
# usage: wait_ready.sh [timeout_s] [container name or ID] [served-model-name]
set -euo pipefail
timeout=${1:-3600}; name=${2:-nhd-server}; model=${3:-nemotron-3.5-super-vl}
DOCKER=${DOCKER:-sudo docker}; start=$SECONDS
here=$(cd "$(dirname "$0")" && pwd)
container_id=$($DOCKER inspect --type container --format '{{.Id}}' "$name")
while true; do
  if [ "$($DOCKER inspect --format '{{.State.Running}}' "$container_id")" != true ]; then
    echo "$name exited before serving $model" >&2
    exit 2
  fi
  if $DOCKER exec -i "$container_id" python3 - ready "${PORT:-8000}" "$model" < "$here/../../scripts/check_endpoint.py"; then
    echo "$name serves $model after $((SECONDS-start))s"
    exit 0
  fi
  if [ $((SECONDS-start)) -ge "$timeout" ]; then
    echo "Timed out waiting for $model from $name" >&2
    exit 3
  fi
  sleep 5
done
