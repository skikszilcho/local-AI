#!/usr/bin/env bash

set -e

BASE="$HOME/local-agent"
MODEL_DIR="$BASE/models/llm"

cd "$MODEL_DIR"

MODEL="$1"

if [ -z "$MODEL" ]; then
    echo "Error: No model supplied."
    echo "Usage: set-model.sh model.gguf"
    exit 1
fi


if [ ! -f "$MODEL" ]; then
    echo "Error: Model not found:"
    echo "$MODEL"
    exit 1
fi



# Remove extension for display name
ALIAS="${MODEL%.gguf}"



echo
echo "Selected model:"
echo "$MODEL"
echo


echo "Alias:"
echo "$ALIAS"


# Update model link
ln -sf "$MODEL" current.gguf


# Update docker compose environment
echo "LLAMA_ALIAS=$ALIAS" > "$BASE/.env"


echo
echo "Restarting llama-server..."

cd "$BASE"

docker compose up -d --force-recreate llama-server


echo
echo "Waiting for llama-server..."

until curl -s http://localhost:8080/health >/dev/null; do
    sleep 2
done


echo
echo "Ready."
echo "Open WebUI model name: $ALIAS"