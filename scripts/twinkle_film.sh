#!/bin/bash
# Twinkle, Twinkle, Little Star: painted, with the words on screen and a music box under them -> out/twinkle.mp4
# Usage: scripts/twinkle_film.sh      SCALE=1 for a quick 720p draft; WORKERS=N parallel render
set -e
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
export SCALE="${SCALE:-2}"
W="${WORKERS:-2}"
mkdir -p out
T0=$(date +%s)
"$PY" -m pigment.parallel scores/twinkle_star.py out/twinkle_video.mp4 --workers "$W"
TOTAL=$(ffprobe -v error -show_entries format=duration -of csv=p=0 out/twinkle_video.mp4)
"$PY" sound/twinkle_sound.py out/twinkle_score.wav "$TOTAL"
ffmpeg -y -loglevel error -i out/twinkle_video.mp4 -i out/twinkle_score.wav -map 0:v -map 1:a \
  -c:v libx264 -preset medium -crf 17 -tune film -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -c:a aac -b:a 192k -shortest -movflags +faststart out/twinkle.mp4      # parallel chunks are an intermediate: encode the final here
echo "total $(( $(date +%s) - T0 )) s"
ffprobe -v error -show_entries format=duration,size -of compact out/twinkle.mp4
