#!/bin/bash
# Launcher for ai_box.py on Qualcomm AI Box.
# Sets LD_PRELOAD so libgomp is loaded before Python's static TLS fills up.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

LIBGOMP=$(find /usr/local/lib -name "libgomp-*.so*" -path "*/torch.libs/*" 2>/dev/null | head -1)

if [ -n "$LIBGOMP" ]; then
    export LD_PRELOAD="$LIBGOMP"
    echo "[run_ai_box] Preloading $LIBGOMP"
else
    echo "[run_ai_box] Warning: libgomp not found, proceeding without LD_PRELOAD"
fi

python3 "$SCRIPT_DIR/ai_box.py" "$@"
