#!/usr/bin/env bash
# Launch the Wind Turbine Diagnostic Assistant.
# Idempotent: starts Ollama if needed, ensures the model is pulled, kills any
# stale Streamlit on the default port, then runs the Streamlit app and lets it
# open the browser.

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="qwen2.5:3b-instruct"
PORT="${PORT:-8501}"

G=$'\033[0;32m'; R=$'\033[0;31m'; Y=$'\033[0;33m'; B=$'\033[1;34m'; N=$'\033[0m'

# 1. Drive / project root
if [ ! -d "$PROJECT_ROOT" ]; then
    echo "${R}x  Drive not mounted: $PROJECT_ROOT${N}"
    echo "    Plug the ORICO drive in and try again."
    exit 1
fi
cd "$PROJECT_ROOT"
echo "${G}ok project root${N}"

# 2. Ollama up
if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "${Y}.. starting Ollama${N}"
    OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 \
        nohup ollama serve >/tmp/ollama.log 2>&1 &
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        sleep 1
        curl -sf http://localhost:11434/api/tags >/dev/null 2>&1 && break
    done
fi
if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "${R}x  Ollama did not come up. See /tmp/ollama.log${N}"
    exit 1
fi
echo "${G}ok ollama${N}"

# 3. Model present
if ! ollama list 2>/dev/null | awk '{print $1}' | grep -qx "$MODEL"; then
    echo "${Y}.. pulling $MODEL (one-time, ~2 GB)${N}"
    ollama pull "$MODEL"
fi
echo "${G}ok model $MODEL${N}"

# 4. Free the port
if lsof -ti tcp:"$PORT" >/dev/null 2>&1; then
    echo "${Y}.. stopping stale Streamlit on port $PORT${N}"
    pkill -f "streamlit run llm/app.py" 2>/dev/null || true
    # If something else is on the port, fall back without killing it.
    sleep 1
fi

# 5. Launch — this is foreground, Ctrl+C to stop
echo
echo "${B}--> http://localhost:$PORT${N}"
echo "    Ctrl+C to stop"
echo
exec llm/.venv/bin/streamlit run llm/app.py \
    --server.port "$PORT" \
    --browser.gatherUsageStats false
