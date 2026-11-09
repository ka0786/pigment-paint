"""
Parallel render (v4): a film is split into N contiguous chunks of frames. Every worker paints the whole
score up to the end of its chunk (painting is cheap) but composites and encodes only its own frames
(compositing and encoding are the cost), then the chunks are joined losslessly with ffmpeg's concat.

    python3 -m pigment.parallel scores/nachiketa.py v4/main.mp4 --workers 2  [extra env: SCALE=2 ...]
"""
import os, sys, subprocess, tempfile, time, shutil, argparse


def balanced_split(workers, last_share=None):
    """frame-range fractions per worker. Later frames cost more (more sheets, lights, walkers and the worker
    paints the whole score first), so later chunks get fewer frames. Measured on Nachiketa: halves took 386 s
    and 666 s, so 2 workers split at 0.56. PIGMENT_SPLIT="0,0.56,1" overrides."""
    env = os.environ.get("PIGMENT_SPLIT")
    if env: return [float(v) for v in env.split(",")]
    if workers == 1: return [0.0, 1.0]
    if workers == 2: return [0.0, 0.56, 1.0]
    w = [1.0 + 0.7 * k / (workers - 1) for k in range(workers)]          # cost grows ~1.7x across the film
    inv = [1 / x for x in w]; tot = sum(inv); acc = [0.0]
    for v in inv: acc.append(acc[-1] + v / tot)
    acc[-1] = 1.0
    return acc


def mem_available_gb():
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"): return int(ln.split()[1]) / 1048576
    except OSError: pass
    return None


def render_parallel(score, out, workers=2, threads=None, extra_args=(), gb_per_worker=1.9):
    # v4.4: the box is shared; when free memory cannot hold every worker (+ its encoder), use fewer
    free = mem_available_gb()
    if free is not None and workers > 1 and free < workers * gb_per_worker:
        fit = max(1, int(free // gb_per_worker))
        print(f"parallel: {free:.1f} GB free, {workers} workers need ~{workers * gb_per_worker:.1f} GB -> using {fit}", flush=True)
        workers = fit
    # chunks go next to the output, on disk: /tmp is often RAM-backed, and two workers plus two encoders
    # at 1440p already need ~6 GB (a worker ~2 GB, an x264 ~1 GB)
    tmp = tempfile.mkdtemp(prefix=".pigment_par_", dir=os.path.dirname(os.path.abspath(out)) or ".")
    threads = threads or max(1, (os.cpu_count() or 2) // workers)
    procs = []
    split = balanced_split(workers)
    for k in range(workers):
        env = dict(os.environ, PIGMENT_RANGE=f"{split[k]}:{split[k + 1]}", PIGMENT_ENCODE=os.environ.get("PIGMENT_ENCODE", "intermediate"),
                   NUMBA_NUM_THREADS=str(threads),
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
        env = dict(os.environ, PIGMENT_RANGE=f"{split[k]}:{split[k + 1]}", PIGMENT_ENCODE=os.environ.get("PIGMENT_ENCODE", "intermediate"))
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
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", joined], check=True)   # no faststart (fails on JuiceFS); the final mux adds it
    os.replace(joined, out)                       # same filesystem: tmp sits beside the output
    for k in range(workers):                      # v4.3: keep the chunk logs next to the film
        for nm in (f"part{k}.log", f"part{k}_retry.log"):
            src = os.path.join(tmp, nm)
            if os.path.exists(src): shutil.move(src, out + "." + nm)
    shutil.rmtree(tmp, ignore_errors=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("score"); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=2)
    # v4.3: with the intermediate encode and lazy planes, a 1440p worker + encoder needs ~1.7 GB: 2 fit in 8 GB
    a = ap.parse_args()
    t = time.time(); render_parallel(a.score, a.out, a.workers); print("parallel render", round(time.time() - t, 1), "s")
