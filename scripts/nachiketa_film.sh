#!/bin/bash
# Nachiketa, the full film: intro (12 s) + main film (72 s), crossfaded at the star, with the procedural score
# -> out/nachiketa.mp4
# Usage: scripts/nachiketa_film.sh     SCALE=1 for a quick 720p draft; WORKERS=N parallel renders; PYTHON=... interpreter
set -e
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
export SCALE="${SCALE:-2}"
W="${WORKERS:-2}"
mkdir -p out
T0=$(date +%s)
"$PY" -m pigment.parallel scores/nachiketa_intro.py out/intro.mp4 --workers "$W"
"$PY" -m pigment.parallel scores/nachiketa.py out/main.mp4 --workers "$W"
dur() { ffprobe -v error -show_entries format=duration -of csv=p=0 "$1"; }
TOTAL=$("$PY" -c "print($(dur out/intro.mp4) + $(dur out/main.mp4) - 1.0)")      # intro + film - 1 s crossfade
"$PY" sound/nachiketa_sound.py out/score.wav "$TOTAL"
ffmpeg -y -loglevel error -i out/intro.mp4 -i out/main.mp4 -i out/score.wav -filter_complex \
  "[0:v][1:v]xfade=transition=fade:duration=1.0:offset=11.0,format=yuv420p[v]" -map "[v]" -map 2:a \
  -c:v libx264 -preset medium -crf 17 -tune film -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -c:a aac -b:a 192k -shortest -movflags +faststart out/nachiketa.tmp.mp4
mv out/nachiketa.tmp.mp4 out/nachiketa.mp4
echo "total $(( $(date +%s) - T0 )) s"
ffprobe -v error -show_entries format=duration,size -of compact out/nachiketa.mp4
