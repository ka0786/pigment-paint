#!/bin/bash
# Twinkle, Twinkle, Little Star: narrated (macOS `say`), painted, with a music box -> out/twinkle.mp4
# Usage: scripts/twinkle_film.sh      SCALE=1 for a quick 720p draft; WORKERS=N parallel render; VOICE=... (default Samantha)
set -e
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
export SCALE="${SCALE:-2}"
W="${WORKERS:-2}"
VOICE="${VOICE:-Samantha}"
mkdir -p out/twinkle_narr
i=0
while IFS= read -r line; do                                    # one recording per line of the rhyme
  i=$((i + 1))
  say -v "$VOICE" -r 120 -o "out/twinkle_narr/l$i.aiff" "$line"
  ffmpeg -y -loglevel error -i "out/twinkle_narr/l$i.aiff" -ac 1 -ar 48000 "out/twinkle_narr/l$i.wav"
done < <("$PY" -c "import ast; s = open('scores/twinkle_star.py').read(); i = s.index('LINES = ')
print('\\n'.join(ast.literal_eval(s[i + 8:s.index(']', i) + 1])))")
T0=$(date +%s)
"$PY" -m pigment.parallel scores/twinkle_star.py out/twinkle_video.mp4 --workers "$W"
TOTAL=$(ffprobe -v error -show_entries format=duration -of csv=p=0 out/twinkle_video.mp4)
"$PY" sound/twinkle_sound.py out/twinkle_score.wav "$TOTAL" out/twinkle_narr
ffmpeg -y -loglevel error -i out/twinkle_video.mp4 -i out/twinkle_score.wav -map 0:v -map 1:a -c:v copy \
  -c:a aac -b:a 192k -shortest -movflags +faststart out/twinkle.mp4
echo "total $(( $(date +%s) - T0 )) s"
ffprobe -v error -show_entries format=duration,size -of compact out/twinkle.mp4
