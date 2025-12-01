#!/bin/bash

# Prepare log files and start outputting logs to stdout
mkdir -p /src/logs/
touch /src/logs/uvicorn.log
touch /src/logs/access.log
tail -n 0 -f /src/logs/*.log &

# Test if PORT is set or set it. Comment
if [ -z "${PORT:-}" ]; then export PORT="7000"; fi

# Start Uvicorn processes with workers
echo Starting Uvicorn.
exec uvicorn main:app \
   --host 0.0.0.0 \
   --port $PORT \
   --log-level=info \
   --reload
