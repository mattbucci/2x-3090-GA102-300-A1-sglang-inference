#!/bin/bash
# Stop the :23334 server by its single pid (never pkill -f) and wait for the GPUs to drain.
pid=$(pgrep -f "[s]glang.launch_server.*--port 23334" | head -1)
if [[ -z "$pid" ]]; then echo "no server on 23334"; else
    kill "$pid"
    for i in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && { echo "still alive after 60 s, SIGKILL"; kill -9 "$pid"; sleep 2; }
    echo "stopped $pid"
fi
for i in $(seq 1 30); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [[ "$used" -lt 1500 ]] && break
    sleep 2
done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
pgrep -f "[s]glang.launch_server" >/dev/null && echo "WARNING: a launch_server process remains" || echo "no launch_server process"
