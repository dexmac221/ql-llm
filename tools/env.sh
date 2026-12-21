# Environment for the project's local toolchain: . tools/env.sh
QLLLM_TOOLS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$QLLLM_TOOLS/m68k/usr/bin:$QLLLM_TOOLS/venv/bin:$PATH"
export LD_LIBRARY_PATH="$QLLLM_TOOLS/m68k/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
