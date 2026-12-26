"""Assemble raw Cycles stills into 1080x1920 film frames with the quiet caption overlay.

Mirrors src/explainer/film.ts drawQuietOverlay (master profile, no boxes / no scrim):
Poppins ExtraBold (public/fonts/poppins-800.woff2 -> assets/fonts/poppins-800.ttf),
pure white fill, black outline 0.17*size (round joins), soft shadow 0.42 / blur 0.16*size
/ offsetY 0.06*size, centred at 78 % height, max width 648/720 of the frame, base 44 px
and end card 46 px in 720x1280 design units (= 66 / 69 px at 1080x1920), 12 px rise
(18 px at 1080) over 0.2 s on every caption swap, end card from DURATION - 1.45 s.

Raw stills (written by stapler/build_scene.py / render_frames.py):
    f0054_0A.png                       single-frame shots
    f1180_6A_top.png / f1180_6A_bot.png   split-screen panels (stacked top over bottom)

Output: <out>/frame_%05d.jpg (30 fps, frame 0 = t 0.0 s)

Usage (system Python with Pillow + brotli/fontTools not needed at runtime):
    C:\\Python315\\python.exe stapler\\compose_frames.py --src stapler\\render\\raw --out stapler\\render\\final
    ... --only 54,1290 --out stapler\\stills\\test_cap        # spot-check a few frames
    ... --start 0 --end 1350 --quality 96 [--png] [--no-captions]
"""
import argparse
import json
import math
import os
import re
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
FONT_PATH = os.path.join(HERE, "assets", "fonts", "poppins-800.ttf")
SCRIPT_PATH = os.path.join(PROJ, "public", "film", "scripts", "why-staplers-have-two-settings.json")
TIMING_PATH = os.path.join(os.path.expanduser("~"), ".cache", "freecode-studio", "audio",
                           "why-staplers-have-two-settings", "timing.json")

FPS = 30
TOTAL = 1350
W, H = 1080, 1920
D = W / 720.0               # design (720x1280) -> output (1080x1920)
BASE_SIZE = 44.0 * D        # 66 px
END_SIZE = 46.0 * D         # 69 px
MAX_WIDTH = 648.0 * D       # 972 px
CAPTION_Y = 0.78 * H        # 1497.6 px
RISE = 12.0 * D             # 18 px
END_LEAD = 1.45             # end card starts at DURATION - 1.45 s (43.55 s)

# sub-shot cuts, identical to st_common.CUTS (st_common imports bpy, so mirrored here)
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
    return CUTS[-1][2]


def raw_paths(src, frame):
    """Return the raw still path(s) for a frame, or [] when missing."""
    shot = shot_at(frame)
    if shot == "6A":
        out = []
        for var in ("top", "bot"):
            for ext in ("png", "jpg", "jpeg"):
                p = os.path.join(src, "f%04d_6A_%s.%s" % (frame, var, ext))
                if os.path.exists(p):
                    out.append(p)
                    break
        return out if len(out) == 2 else []
    for ext in ("png", "jpg", "jpeg"):
        p = os.path.join(src, "f%04d_%s.%s" % (frame, shot, ext))
        if os.path.exists(p):
            return [p]
    return []


def for_each_frame(src, frame, fn):
    """Yield (frame, PIL RGB 1080x1920 image) for every available raw frame."""
    pass


def load_raw(src, frame):
    paths = raw_paths(src, frame)
    if not paths:
        return None
    if len(paths) == 2:
        top = Image.open(paths[0]).convert("RGB")
        bot = Image.open(paths[1]).convert("RGB")
        im = Image.new("RGB", (top.size[0], top.size[1] + bot.size[0]))
        im.paste(top, (0, 0))
        im.paste(bot, (0, top.size[1]))
        return im
    im = Image.open(paths[0]).convert("RGB")
    return im


# ---------------------------------------------------------------------------
# Captions
# ---------------------------------------------------------------------------
def ease_out(x):
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


class Captions:
    def __init__(self, script_path=SCRIPT_PATH, timing_path=TIMING_PATH):
        with open(script_path, "r", encoding="utf-8") as f:
            self.script = json.load(f)
        with open(timing_path, "r", encoding="utf-8") as f:
            self.timing = json.load(f)
        self.duration = float(self.timing.get("duration", 45.0))
        self.end_start = self.duration - END_LEAD
        self.beats = self.timing["beats"]
        self._band_cache = {}
        self._font_cache = {}

    def font(self, px):
        px = max(12, int(round(px)))
        f = self._font_cache.get(px)
        if f is None:
            f = ImageFont.truetype(FONT_PATH, px)
            self._font_cache[px] = f
        return f

    def state(self, t):
        """Caption state at time t (seconds): dict(text, rise, end) or None."""
        if t >= self.end_start:
            e = ease_out((t - self.end_start) / 0.3)
            return {"text": self.script.get("endCard", "Now you know."), "rise": (1.0 - e) * RISE, "end": True}
        idx = 0
        for i, b in enumerate(self.beats):
            if b["start"] <= t < b["end"]:
                idx = i
                break
        else:
            idx = len(self.beats) - 1 if t >= self.beats[-1]["start"] else 0
        beat = self.beats[idx]
        caps = self.script["beats"][idx].get("captions") or [self.script["beats"][idx].get("say", "")]
        wins = beat.get("captions") or []
        # timing.json beat captions are [start, end] pairs, one per script caption chip
        if wins and len(wins) == len(caps):
            k = 0
            for j, w in enumerate(wins):
                if t >= w[0]:
                    k = j
            cap_start = wins[k][0]
        else:
            share = (beat["end"] - beat["start"]) / max(1, len(caps))
            k = min(len(caps) - 1, max(0, int((t - beat["start"]) / share)))
            cap_start = beat["start"] + k * share
        local = t - cap_start
        rise = (1.0 - ease_out(local / 0.2)) * RISE
        return {"text": caps[k], "rise": rise, "end": False}

    def layout(self, text, start_size, max_lines=2):
        cleaned = re.sub(r"[\[\]]", "", text)
        paras = re.split(r"\\n|\n", cleaned)
        size = float(start_size)
        lines = []
        for _ in range(16):
            font = self.font(size)
            lines = []
            for para in paras:
                line = ""
                for word in para.strip().split():
                    test = (line + " " + word) if line else word
                    if line and font.getlength(test) > MAX_WIDTH:
                        lines.append(line)
                        line = word
                    else:
                        line = test
                if line:
                    lines.append(line)
            widest = max([font.getlength(l) for l in lines] or [0.0])
            if len(lines) <= max_lines and widest <= MAX_WIDTH:
                break
            size -= 3.0     # 2 design px
            if size <= 36.0:
                break
        return size, lines

    def band(self, text, end=False):
        """Render the caption block once as an RGBA band (x = full width, y = block + 40 px pad).

        Returns (layer, y0) where layer's top edge sits at frame row y0 when rise == 0.
        """
        key = (text, bool(end))
        hit = self._band_cache.get(key)
        if hit is not None:
            return hit
        size, lines = self.layout(text, END_SIZE if end else BASE_SIZE)
        font = self.font(size)
        lh = size * 1.16
        ys = [CAPTION_Y - len(lines) * lh / 2.0 + lh / 2.0 + i * lh for i in range(len(lines))]
        pad = int(round(size * 0.9))
        y0 = max(0, int(math.floor(CAPTION_Y - len(lines) * lh / 2.0 - pad)))
        y1 = min(H, int(math.ceil(CAPTION_Y + len(lines) * lh / 2.0 + pad)))
        bh = y1 - y0
        sw = max(1, int(round(size * 0.17 / 2.0)))   # outer half of a centred 0.17*size stroke
        # 1) soft drop shadow (rgba(0,0,0,0.42), blur 0.16*size, offsetY 0.06*size)
        sh = Image.new("L", (W, bh), 0)
        sd = ImageDraw.Draw(sh)
        off = size * 0.06
        for line, y in zip(lines, ys):
            sd.text((W / 2.0, y + off - y0), line, font=font, fill=255, anchor="mm",
                    stroke_width=sw, stroke_fill=255)
        sh = sh.filter(ImageFilter.GaussianBlur(size * 0.16 / 2.0))
        layer = Image.new("RGBA", (W, bh), (0, 0, 0, 0))
        layer.putalpha(sh.point(lambda v: int(round(v * 0.42))))
        # 2) outline (rgba(0,0,0,0.94)) then white fill
        d = ImageDraw.Draw(layer)
        for line, y in zip(lines, ys):
            d.text((W / 2.0, y - y0), line, font=font, fill=(255, 255, 255, 255), anchor="mm",
                   stroke_width=sw, stroke_fill=(0, 0, 0, 240))
        out = (layer, y0)
        if len(self._band_cache) > 6:
            self._band_cache.clear()
        self._band_cache[key] = out
        return out

    def apply(self, img, t):
        st = self.state(t)
        if st is None:
            return img
        layer, y0 = self.band(st["text"], st["end"])
        dy = int(round(st["rise"]))
        out = img.copy()
        iw, ih = img.size
        if (iw, ih) != (W, H):
            # preview / draft stills (e.g. 30 % = 324x576): scale the overlay band with the frame
            sx, sy = iw / float(W), ih / float(H)
            layer = layer.resize((max(1, int(round(layer.width * sx))), max(1, int(round(layer.height * sy)))),
                                 Image.LANCZOS)
            out.paste(layer, (0, int(round(y0 * sy)) + int(round(dy * sy))), layer)
            return out
        # paste with alpha; caption band is inset by >= 40 px on both sides so a <= 18 px
        # downward rise offset never clips the block.
        out.paste(layer, (0, y0 + dy), layer)
        return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="compose_frames.py")
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=TOTAL)
    ap.add_argument("--only", default="", help="comma separated frame numbers (spot checks)")
    ap.add_argument("--quality", type=int, default=96)
    ap.add_argument("--png", action="store_true")
    ap.add_argument("--no-captions", action="store_true")
    ap.add_argument("--show-state", action="store_true")
    ap.add_argument("--script", default=SCRIPT_PATH, help="script JSON (captions + endCard)")
    ap.add_argument("--timing", default=TIMING_PATH, help="timing.json from the audio build")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    caps = Captions(args.script, args.timing) if not args.no_captions else None
    if args.only:
        frames = [int(x) for x in args.only.replace(" ", "").split(",") if x]
    else:
        frames = list(range(args.start, args.end))

    missing = []
    done = 0
    for f in frames:
        img = load_raw(args.src, f)
        if img is None:
            missing.append(f)
            continue
        if caps is not None:
            t = f / float(FPS)
            img = caps.apply(img, t)
            if args.show_state:
                st = caps.state(t)
                print("f%04d t=%.2f rise=%4.1f end=%s text=%r" % (f, t, st["rise"], st["end"], st["text"]))
        if args.png:
            path = os.path.join(args.out, "frame_%05d.png" % f)
            img.save(path, optimize=False, compress_level=3)
        else:
            path = os.path.join(args.out, "frame_%05d.jpg" % f)
            img.save(path, quality=args.quality, subsampling=0, optimize=True)
        done += 1
        if done % 50 == 0:
            print("composed %d/%d" % (done, len(frames)), flush=True)
    print("composed %d frame(s); missing %d%s" % (
        done, len(missing), (": " + ",".join(str(x) for x in missing[:40])) if missing else ""), flush=True)
    return 0 if not missing else 2


if __name__ == "__main__":
    sys.exit(main())
