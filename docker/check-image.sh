#!/usr/bin/env bash
set -euo pipefail

image=${1:?expected image tag}
size=$(docker image inspect "$image" --format '{{.Size}}')
printf 'Image size: %s bytes\n' "$size"
test "$size" -lt 524288000
test "$(docker run --rm "$image" whoami)" = appuser

container=$(docker run -d -p 127.0.0.1:8000:8000 "$image")
trap 'docker logs "$container"; docker rm -f "$container" >/dev/null' EXIT
for attempt in {1..30}; do
  state=$(docker inspect --format '{{.State.Status}}:{{.State.Health.Status}}' "$container")
  case "$state" in
    running:healthy) break ;;
    running:starting) sleep 2 ;;
    *) echo "Unexpected container state $state" >&2; exit 1 ;;
  esac
done
test "$state" = running:healthy
curl -fsS http://127.0.0.1:8000/health | jq -e '.model_loaded == true'
curl -fsS -H 'Content-Type: application/json' --data-binary @examples/request.json http://127.0.0.1:8000/predict |
  jq -e '.model_version | type == "string" and length > 0'
