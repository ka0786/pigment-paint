"""
Parallel render (v4): a film is split into N contiguous chunks of frames. Every worker paints the whole
score up to the end of its chunk (painting is cheap) but composites and encodes only its own frames
(compositing and encoding are the cost), then the chunks are joined losslessly with ffmpeg's concat.

    python3 -m pigment.parallel scores/nachiketa.py v4/main.mp4 --workers 2  [extra env: SCALE=2 ...]
"""
import os, sys, subprocess, tempfile, time, shutil, argparse


def render_parallel(score, out, workers=2, threads=None, extra_args=()):
    # chunks go next to the output, on disk: /tmp is often RAM-backed, and two workers plus two encoders
    # at 1440p already need ~6 GB (a worker ~2 GB, an x264 ~1 GB)
    tmp = tempfile.mkdtemp(prefix=".pigment_par_", dir=os.path.dirname(os.path.abspath(out)) or ".")
    threads = threads or max(1, (os.cpu_count() or 2) // workers)
    procs = []
    for k in range(workers):
        env = dict(os.environ, PIGMENT_CHUNK=f"{k}/{workers}", NUMBA_NUM_THREADS=str(threads),
                   OMP_NUM_THREADS=str(threads), PIGMENT_X264_THREADS=str(threads))
        part = os.path.join(tmp, f"part{k}.mp4")
        log = open(os.path.join(tmp, f"part{k}.log"), "w")
        procs.append((subprocess.Popen([sys.executable, score, part, *extra_args], env=env, stdout=log, stderr=subprocess.STDOUT), part, log))
    bad = []
    for k, (pr, part, log) in enumerate(procs):
        pr.wait(); log.close()
        if pr.returncode != 0 or not os.path.exists(part): bad.append(k)
    for k in list(bad):            # v4.2: a chunk killed for memory is re-run alone, with every thread
        part = procs[k][1]
        env = dict(os.environ, PIGMENT_CHUNK=f"{k}/{workers}")
        with open(os.path.join(tmp, f"part{k}_retry.log"), "w") as log:
            r = subprocess.run([sys.executable, score, part, *extra_args], env=env, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode == 0 and os.path.exists(part): bad.remove(k)
    bad = [procs[k][1] for k in bad]
    if bad:
        raise RuntimeError("chunk failed: " + ", ".join(bad) + " (logs in " + tmp + ")")
    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w") as f:
        for _, part, _ in procs: f.write(f"file '{part}'\n")
    joined = os.path.join(tmp, "joined.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                    "-movflags", "+faststart", joined], check=True)
    shutil.move(joined, out); shutil.rmtree(tmp, ignore_errors=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("score"); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    t = time.time(); render_parallel(a.score, a.out, a.workers); print("parallel render", round(time.time() - t, 1), "s")
