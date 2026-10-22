#!/bin/bash
# Nachiketa, the full film: intro (12 s) + main film (68 s), crossfaded at the star -> out/nachiketa.mp4
# Usage: scripts/nachiketa_film.sh            (SCALE=1 for a quick 720p draft; PYTHON=... to pick the interpreter)
set -e
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
export SCALE="${SCALE:-2}"
mkdir -p out
"$PY" scores/nachiketa_intro.py out/intro.mp4 | tail -2
"$PY" scores/nachiketa.py out/main.mp4 | tail -1
ffmpeg -y -loglevel error -i out/intro.mp4 -i out/main.mp4 -filter_complex \
  "[0:v][1:v]xfade=transition=fade:duration=1.0:offset=11.0,format=yuv420p[v]" -map "[v]" \
  -c:v libx264 -preset slow -crf 16 -tune film -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart \
  out/nachiketa.tmp.mp4
mv out/nachiketa.tmp.mp4 out/nachiketa.mp4
ffprobe -v error -show_entries format=duration,size -of compact out/nachiketa.mp4
