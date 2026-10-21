"""python3 run_scene.py scenes/<scene>.json out.mp4            render a JSON scene
   python3 run_scene.py scenes/<scene>.json /tmp/prev 10,20     preview stills at those seconds"""
import sys
from pigment import score_json
prev = [float(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
p, spec = score_json.run(sys.argv[1], sys.argv[2], previews=prev)
for r in p.log: print(r)
