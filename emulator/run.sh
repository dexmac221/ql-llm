#!/bin/bash
# run.sh - headless sQLux, stock QL (128 KB, Minerva or JS ROM), WIN1 = emulator/win1/
# usage: emulator/run.sh 'SuperBASIC command' [max_seconds] [extra sqlux options...]
# The command must end with emu_exit. Example:
#   emulator/run.sh 'a=RESPR(2056):LBYTES win1_hello_bin,a:CALL a:emu_exit' 60 --speed 1
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
CMD="$1"; MAX="${2:-120}"; shift $(( $# >= 2 ? 2 : 1 ))
ROMDIR="${ROMDIR:-$ROOT/scaricati/sQLux-20261220/sQLux/roms}"
SYSROM="${SYSROM:-Minerva_1.98a1.bin}"
mkdir -p "$HERE/win1"
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy timeout "$MAX" \
  "$HERE/sqlux-build/sqlux" --romdir "$ROMDIR" --sysrom "$SYSROM" --ramtop 256 \
  --device "WIN1,$HERE/win1/,qdos-like" --boot_device WIN1 -v 0 "$@" -b "$CMD"
