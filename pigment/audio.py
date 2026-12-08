"""
pigment.audio (v6.1): put sound under a rendered film with ffmpeg. Recorded lines (any wavs
you give it) are placed at their times; the music ducks under the voice and the mix is loudness-normalised.

    mux(video, wavs, out)        wavs: ["music.wav", ("line1.wav", 3.2), {"path": "x.wav", "t": 7.0, "gain": 0.8}]
                                 each is delayed to its start time (s) and mixed; the video stream is copied.
    from_spec(audio_block, base) -> the wav list for a scene's "audio" block (music + narration cues with a "wav").
"""
import os, subprocess


def _norm(w):
    if isinstance(w, str): return dict(path=w, t=0.0, gain=1.0, kind="music")
    if isinstance(w, (tuple, list)): return dict(path=w[0], t=float(w[1]) if len(w) > 1 else 0.0, gain=float(w[2]) if len(w) > 2 else 1.0, kind="music")
    return dict(path=w["path"], t=float(w.get("t", 0.0)), gain=float(w.get("gain", 1.0)), kind=w.get("kind", "music"))


def from_spec(au, base="."):
    au = au or {}; out = []
    if au.get("music"): out.append(dict(path=os.path.join(base, au["music"]), t=float(au.get("music_offset", 0.0)), gain=float(au.get("music_gain", 1.0)), kind="music"))
    for q in au.get("narration", []):
        if q.get("wav"): out.append(dict(path=os.path.join(base, q["wav"]), t=float(q["t"]), gain=float(q.get("gain", 1.0)), kind="voice"))
    return out


def mix_spec(au, base, video, duration):
    """v6.2: the whole sound of a scene or film: its music file or procedural score (audio.score), the narration
    lines that have a wav, ducked and loudness-normalised, muxed under video (video stream copied)"""
    au = dict(au or {})
    wavs = from_spec(au, base)
    note = []
    if au.get("score") and not au.get("music"):
        from . import score
        sp = os.path.splitext(os.path.abspath(video))[0] + "_score.wav"
        score.write(au["score"], float(au["score"].get("duration", duration)), sp)
        wavs.insert(0, dict(path=sp, t=0.0, gain=float(au.get("music_gain", 1.0)), kind="music")); note.append(f"score {os.path.basename(sp)}")
    if not wavs: return "no audio"
    missing = [w["path"] for w in wavs if not os.path.exists(w["path"])]
    if missing: return f"skipped: missing {missing}"
    mux(video, wavs, video, **options(au))
    return f"muxed {len(wavs)} track(s)" + (f" ({', '.join(note)})" if note else "")


def _measure(cmd, fc, video):
    """first loudnorm pass over the mix only (no video decode): -> loudnorm's measured values, or None"""
    import json, re
    try:
        d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video],
                                 capture_output=True, text=True, check=True).stdout.strip())
        r = subprocess.run(cmd[:2] + ["-loglevel", "info", "-hide_banner", "-nostats"] + cmd[4:] +
                           ["-filter_complex", fc, "-map", "[aout]", "-t", f"{d:.3f}", "-f", "null", "-"], capture_output=True, text=True)
        j = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", r.stderr)
        return json.loads(j[-1]) if j else None
    except Exception:
        return None


def options(au):
    au = au or {}; return dict(duck=float(au.get("duck", 0.6)), loudness=float(au.get("loudness", -15.0)))


def mux(video, wavs, out, bitrate="192k", duck=0.0, loudness=0.0):
    """mix wavs (each delayed to its time) under video -> out (AAC). Missing files raise FileNotFoundError.
    duck > 0: tracks of kind "music" dip under tracks of kind "voice" (sidechain). loudness < 0: loudnorm target (LUFS)."""
    W = [_norm(w) for w in wavs]
    for w in W:
        if not os.path.exists(w["path"]): raise FileNotFoundError(w["path"])
    if not W: raise ValueError("no audio to mux")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video]
    for w in W: cmd += ["-i", w["path"]]
    parts, labels = [], []
    for k, w in enumerate(W):
        ms = int(round(w["t"] * 1000))
        parts.append(f"[{k + 1}:a]aresample=48000,adelay={ms}|{ms},volume={w['gain']}[a{k}]"); labels.append(f"[a{k}]")
    mus = [l for l, w in zip(labels, W) if w["kind"] != "voice"]; vo = [l for l, w in zip(labels, W) if w["kind"] == "voice"]
    def graph(tail):
        if duck > 0 and mus and vo:                # sidechain: the voice bus squeezes the music bus
            ratio = 1 + 19 * min(1.0, duck)
            return (";".join(parts) + ";" + "".join(mus) + f"amix=inputs={len(mus)}:duration=longest:normalize=0[mb];"
                    + "".join(vo) + f"amix=inputs={len(vo)}:duration=longest:normalize=0,asplit=2[vb][vs];"
                    f"[mb][vs]sidechaincompress=threshold=0.02:ratio={ratio:.1f}:attack=40:release=700:makeup=1[md];"
                    f"[md][vb]amix=inputs=2:duration=first:normalize=0{tail},apad[aout]")
        return ";".join(parts) + ";" + "".join(labels) + f"amix=inputs={len(W)}:duration=longest:normalize=0{tail},apad[aout]"
    tail = ""
    if loudness < 0:
        # v6.2: two-pass loudnorm. One pass (dynamic mode) landed ~0.5 LU under the target on the Dhruva film;
        # measuring first and then applying a linear gain hits it (within ~0.1 LU) and keeps the dynamics.
        tail = f",loudnorm=I={loudness}:TP=-1.5:LRA=11,aresample=48000"
        m = _measure(cmd, graph(f",loudnorm=I={loudness}:TP=-1.5:LRA=11:print_format=json"), video)
        if m:
            tail = (f",loudnorm=I={loudness}:TP=-1.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}"
                    f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true,aresample=48000")
    fc = graph(tail)
    # v6.2: faststart needs a second pass over the file; network filesystems (JuiceFS) fail on that trailer
    # rewrite, so the muxed file is written to the temp dir (set TMPDIR to a local disk) and then moved into place
    import tempfile, shutil
    tmp = os.path.join(tempfile.gettempdir(), f"pigment_mux_{os.getpid()}.mp4")
    # apad never ends, and -shortest with a copied video stream can spin forever at the end of a long film (seen at 55 min):
    # stop at the video's own length instead
    d = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "format=duration", "-of", "csv=p=0", video],
                       capture_output=True, text=True, check=True).stdout.strip()
    cmd += ["-filter_complex", fc, "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", bitrate, "-t", d,
            "-movflags", "+faststart", tmp]
    subprocess.run(cmd, check=True)
    shutil.move(tmp, out)
    return out
