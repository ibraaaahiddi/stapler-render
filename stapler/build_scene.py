"""Build the stapler Cycles scene and render stills / arbitrary frames.

Run with Blender 4.5.x in background mode:

    blender.exe -b --python-exit-code 1 -P stapler/build_scene.py -- \
        --frames 60,270,670,1290 --percent 40 --samples 20 --out-dir stapler/stills

Options after the `--` separator:
  --frames a,b,c     frame numbers at 30 fps (0..1349)
  --times x,y        times in seconds (alternative to --frames)
  --percent N        resolution percentage of 1080x1920 (default 100)
  --samples N        Cycles samples (default 64)
  --out-dir DIR      output folder (default stapler/stills)
  --prefix STR       output filename prefix (default none)
  --gpu              prefer OptiX/CUDA GPU (default CPU)
  --no-denoise       disable OpenImageDenoise
  --variant top|bot  for 6A (frames 1131..1229) pick one half-panel; default both
  --exposure EV      view exposure offset in stops (default 0.0)
  --threads N        CPU render threads (default: Blender auto)
  --save-blend PATH  save a .blend after building the scene
  --still-ext png|jpg  output format for stills (default png)

The module can also be imported from another Blender script: call `build_all()`
once, then `render_frame(...)` per frame.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bpy  # noqa: E402

import st_common  # noqa: E402
from st_common import CUTS, FPS, S, shot_at  # noqa: E402

DEFAULT_OUT = os.path.join(HERE, "stills")


def build_all(samples=64, percent=100, gpu=False, denoise=True, exposure=0.0, threads=0):
    """Reset to an empty scene and build materials, stapler, dressing, lights, camera."""
    import st_dressing
    import st_geometry
    import st_materials
    import st_shots

    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    S["objs"] = {}
    S["mats"] = {}
    S["groups"] = {}
    S["motes"] = []
    S["wire"] = None

    st_materials.build_materials()
    st_geometry.build_stapler()
    st_geometry.build_wire()
    st_dressing.build_dressing()
    st_shots.setup_scene(samples=samples, prefer_gpu=gpu, denoise=denoise)
    st_shots.build_world()
    st_shots.build_lights()
    st_shots.build_cards()
    st_shots.build_camera()

    sc = S["scene"]
    sc.render.resolution_percentage = int(percent)
    sc.view_settings.exposure = float(exposure)
    if threads and threads > 0:
        sc.render.threads_mode = "FIXED"
        sc.render.threads = int(threads)
    print("SCENE BUILT in %.2fs objects=%d materials=%d" % (
        time.perf_counter() - t0, len(bpy.data.objects), len(bpy.data.materials)), flush=True)
    return S


def _frame_list(args):
    frames = []
    if args.frames:
        for tok in args.frames.replace(" ", "").split(","):
            if tok:
                frames.append(int(round(float(tok))))
    if args.times:
        for tok in args.times.replace(" ", "").split(","):
            if tok:
                frames.append(int(round(float(tok) * FPS)))
    return frames


def render_frame(frame, variant=None, out_dir=DEFAULT_OUT, prefix="", ext="png"):
    """Apply the deterministic frame state and render one still. Returns list of paths."""
    import st_shots

    frame = int(frame)
    shot, f0, f1 = shot_at(frame)
    variants = [variant] if (variant or shot != "6A") else ["top", "bot"]
    os.makedirs(out_dir, exist_ok=True)
    sc = S["scene"]
    paths = []

    for var in variants:
        info = st_shots.apply_frame(frame, variant=var)
        if shot == "6A":
            name = "%sf%04d_%s_%s.%s" % (prefix, frame, shot, var, ext)
        else:
            name = "%sf%04d_%s.%s" % (prefix, frame, shot, ext)
        path = os.path.join(out_dir, name)
        sc.render.filepath = path
        if ext.lower() in ("jpg", "jpeg"):
            sc.render.image_settings.file_format = "JPEG"
            sc.render.image_settings.quality = 92
        elif ext.lower() == "png":
            sc.render.image_settings.file_format = "PNG"

        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        dt = time.perf_counter() - t0
        print("STILL frame=%d shot=%s variant=%s t=%.3f res=%dx%d@%d%% samples=%d sec=%.1f file=%s" % (
            frame, shot, var or "-", info["t"], sc.render.resolution_x, sc.render.resolution_y,
            sc.render.resolution_percentage, sc.cycles.samples, dt, path), flush=True)
        paths.append(path)
    return paths


def main(argv=None):
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else (argv or [])
    ap = argparse.ArgumentParser(prog="build_scene.py")
    ap.add_argument("--frames", default="")
    ap.add_argument("--times", default="")
    ap.add_argument("--percent", type=int, default=100)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--variant", choices=["top", "bot"], default=None)
    ap.add_argument("--exposure", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save-blend", default="")
    ap.add_argument("--still-ext", default="png")
    args = ap.parse_args(argv)

    frames = _frame_list(args)
    if not frames:
        print("no frames requested (use --frames or --times)", flush=True)
        return

    build_all(samples=args.samples, percent=args.percent, gpu=args.gpu,
              denoise=not args.no_denoise, exposure=args.exposure, threads=args.threads)
    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.save_blend))
        print("SAVED BLEND", os.path.abspath(args.save_blend), flush=True)

    t_all = time.perf_counter()
    for f in frames:
        render_frame(f, variant=args.variant, out_dir=args.out_dir, prefix=args.prefix, ext=args.still_ext)
    print("ALL DONE %d frame(s) in %.1fs" % (len(frames), time.perf_counter() - t_all), flush=True)


if __name__ == "__main__":
    main()
