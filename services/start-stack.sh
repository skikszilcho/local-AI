#!/usr/bin/env bash

set -e

cd "$HOME/local-agent"

echo "Starting local AI stack..."

docker compose up -d

echo
echo "Services running:"
docker compose ps