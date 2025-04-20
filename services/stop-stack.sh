#!/usr/bin/env bash

set -e

cd "$HOME/local-agent"

echo "Stopping local AI stack..."

docker compose stop

echo
echo "Stopped."