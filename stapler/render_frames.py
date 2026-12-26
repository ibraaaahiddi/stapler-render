"""Resumable local driver: render a frame range of the stapler film with Blender (Cycles, CPU).

The heavy lifting is done by stapler/build_scene.py; this wrapper batches frames into Blender
processes, skips frames whose raw PNG already exists (resumable after interruption) and appends
a progress line per frame to <out>/render.log.

    python stapler\\render_frames.py --frames 1131-1229 --out stapler\\render\\raw
    python stapler\\render_frames.py --frames 0-1349 --chunk 8 --samples 16 --adaptive 0.04 \\
        --min-samples 4 --bounces 4,2,2,0,0 --prefilter FAST --threads 8

Raw file names (written by build_scene.py):
    f0000_0A.png ... f1349_6B.png          single-frame shots
    f1131_6A_top.png + f1131_6A_bot.png     split-screen shot (two panels per frame)

Environment:
    BLENDER   path to blender.exe (default: C:\\Users\\User\\kaggle-video\\blender\\blender-4.5.9-windows-x64\\blender.exe)
    STAPLER_ASSETS  optional asset root override (passed through to build_scene.py)
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BLENDER = r"C:\Users\User\kaggle-video\blender\blender-4.5.9-windows-x64\blender.exe"

CUTS = [
    (0, 108, "0A"), (108, 207, "0B"), (207, 282, "1A"), (282, 363, "1B"),
    (363, 450, "2A"), (450, 540, "2B"), (540, 624, "3A"), (624, 726, "3B"),
    (726, 825, "4A"), (825, 933, "4B"), (933, 1026, "5A"), (1026, 1131, "5B"),
    (1131, 1230, "6A"), (1230, 1350, "6B"),
]


def shot_at(frame):
    for f0, f1, name in CUTS:
        if f0 <= frame < f1:
            return name
    raise ValueError("frame %d out of range 0..1349" % frame)


def parse_spec(spec):
    out = []
    for tok in spec.replace(" ", "").split(","):
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            step = 1
            if ":" in b:
                b, step = b.split(":", 1)
            out.extend(range(int(a), int(b) + 1, int(step)))
        else:
            out.append(int(tok))
    return out


def missing_raw(frame, out_dir):
    shot = shot_at(frame)
    names = ["f%04d_%s_%s.png" % (frame, shot, v) for v in ("top", "bot")] if shot == "6A" \
        else ["f%04d_%s.png" % (frame, shot)]
    return [n for n in names if not os.path.exists(os.path.join(out_dir, n))]


def log(out_dir, msg):
    line = "%s %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(out_dir, "render.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="render_frames.py")
    ap.add_argument("--frames", default="0-1349")
    ap.add_argument("--out", default=os.path.join(HERE, "render", "raw"))
    ap.add_argument("--chunk", type=int, default=8, help="frames per Blender process")
    ap.add_argument("--percent", type=int, default=100)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--adaptive", type=float, default=0.04)
    ap.add_argument("--min-samples", type=int, default=4)
    ap.add_argument("--bounces", default="4,2,2,0,0")
    ap.add_argument("--prefilter", default="FAST")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--exposure", type=float, default=0.0)
    ap.add_argument("--blender", default=os.environ.get("BLENDER", DEFAULT_BLENDER))
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-render frames whose raw file exists")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    frames = parse_spec(args.frames)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    todo = []
    for f in frames:
        if args.force or missing_raw(f, out_dir):
            todo.append(f)
    log(out_dir, "requested=%d todo=%d already=%d out=%s" % (len(frames), len(todo), len(frames) - len(todo), out_dir))
    if args.dry_run or not todo:
        return 0

    b = args.bounces.split(",")
    while len(b) < 5:
        b.append("0")
    env = dict(os.environ)
    env.update({
        "STAPLER_ADAPTIVE": str(args.adaptive),
        "STAPLER_MIN_SAMPLES": str(args.min_samples),
        "STAPLER_MAX_BOUNCES": b[0], "STAPLER_DIFFUSE_BOUNCES": b[1],
        "STAPLER_GLOSSY_BOUNCES": b[2], "STAPLER_TRANSMISSION_BOUNCES": b[3],
        "STAPLER_TRANSPARENT_BOUNCES": b[4],
        "STAPLER_PREFILTER": args.prefilter,
    })

    t0 = time.time()
    done = 0
    for i in range(0, len(todo), args.chunk):
        batch = todo[i:i + args.chunk]
        cmd = [args.blender, "-b", "--python-exit-code", "1", "-P", os.path.join(HERE, "build_scene.py"), "--",
               "--frames", ",".join(str(f) for f in batch), "--percent", str(args.percent),
               "--samples", str(args.samples), "--out-dir", out_dir, "--exposure", str(args.exposure),
               "--still-ext", "png"]
        if args.threads:
            cmd += ["--threads", str(args.threads)]
        if args.no_denoise:
            cmd += ["--no-denoise"]
        log(out_dir, "batch %d..%d (%d frames): %s" % (batch[0], batch[-1], len(batch), " ".join(cmd[5:])))
        tb = time.time()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
                             encoding="utf-8", errors="replace")
        for line in p.stdout:
            s = line.rstrip()
            if s.startswith("STILL") or "Traceback" in s or s.startswith("Error") or "SCENE BUILT" in s:
                print("   " + s, flush=True)
                if s.startswith("STILL"):
                    with open(os.path.join(out_dir, "render.log"), "a", encoding="utf-8") as f:
                        f.write(s + "\n")
        rc = p.wait()
        done += len(batch)
        log(out_dir, "batch exit=%d sec=%.1f  total %d/%d  elapsed %.0fs" % (rc, time.time() - tb, done, len(todo), time.time() - t0))
        if rc != 0:
            log(out_dir, "batch failed (rc=%d); stopping" % rc)
            return rc
    log(out_dir, "ALL DONE %d frame(s) in %.1fs" % (done, time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
