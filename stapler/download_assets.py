"""Download the CC0 stapler-film asset kit (Poly Haven + ambientCG) into ./assets.

Idempotent: skips files that already exist with a non-trivial size.
Run with the system Python (urllib + zipfile only).
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(ROOT, "assets")
UA = {"User-Agent": "Mozilla/5.0 (stapler-film asset fetch)"}


def fetch(url, dest, tries=4, timeout=90):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        print("skip", os.path.relpath(dest, ASSETS), os.path.getsize(dest))
        return dest
    for i in range(tries):
        try:
            t0 = time.time()
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r, open(dest + ".part", "wb") as f:
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(dest + ".part", dest)
            print("ok  ", os.path.relpath(dest, ASSETS), os.path.getsize(dest), round(time.time() - t0, 1), "s")
            return dest
        except Exception as e:  # noqa: BLE001
            print("retry", url, e)
            time.sleep(2 + i * 3)
    raise RuntimeError("download failed: " + url)


def api(path):
    last = None
    for i in range(5):
        try:
            req = urllib.request.Request("https://api.polyhaven.com/" + path, headers=UA)
            return json.loads(urllib.request.urlopen(req, timeout=45).read())
        except Exception as e:  # noqa: BLE001
            last = e
            print("api retry", path, e)
            time.sleep(2 + i * 2)
    raise RuntimeError("api failed: " + path) from last


def main():
    # --- Poly Haven model: vintage_stapler (2k gltf + includes) -------------
    files = api("files/vintage_stapler")
    g = files["gltf"]["2k"]["gltf"]
    fetch(g["url"], os.path.join(ASSETS, "vintage_stapler", "vintage_stapler_2k.gltf"))
    for rel, info in g["include"].items():
        fetch(info["url"], os.path.join(ASSETS, "vintage_stapler", rel))

    # --- Poly Haven HDRIs (4k) ----------------------------------------------
    for hdri in ("brown_photostudio_02", "studio_small_08", "artist_workshop"):
        f = api("files/" + hdri)
        fetch(f["hdri"]["4k"]["hdr"]["url"], os.path.join(ASSETS, "hdri", hdri + "_4k.hdr"))

    # --- Poly Haven PBR textures (2k JPG) -----------------------------------
    tex_maps = {
        "wood_table_001": ["Diffuse", "nor_gl", "arm"],
        "wood_table_worn": ["Diffuse", "nor_gl", "arm"],
        "metal_plate": ["Diffuse", "nor_gl", "arm", "Rough"],
    }
    for tex, maps in tex_maps.items():
        f = api("files/" + tex)
        for m in maps:
            info = f[m]["2k"]["jpg"]
            fetch(info["url"], os.path.join(ASSETS, "tex", os.path.basename(info["url"])))

    # --- ambientCG paper (2K JPG zip via curl; API is slow/flaky) -----------
    for aid in ("Paper001", "Paper002"):
        zip_path = os.path.join(ASSETS, "tex", aid + "_2K-JPG.zip")
        if not (os.path.exists(zip_path) and os.path.getsize(zip_path) > 10000):
            url = "https://ambientcg.com/get?file=%s_2K-JPG.zip" % aid
            print("curl", url)
            r = subprocess.run(["curl.exe", "-fsSL", "--retry", "3", "--max-time", "180", "-o", zip_path + ".part", url])
            if r.returncode == 0:
                os.replace(zip_path + ".part", zip_path)
        if os.path.exists(zip_path):
            out = os.path.join(ASSETS, "tex", aid)
            os.makedirs(out, exist_ok=True)
            with zipfile.ZipFile(zip_path) as z:
                for n in z.namelist():
                    if n.lower().endswith((".jpg", ".png")) and "Color" in n or ("NormalGL" in n) or ("Roughness" in n) or ("Displacement" in n) or ("AmbientOcclusion" in n):
                        if n.lower().endswith((".jpg", ".png")):
                            z.extract(n, out)
            print("extracted", aid, os.listdir(out)[:12])
        else:
            print("WARN ambientCG failed", aid)

    total = 0
    for dp, _, fs in os.walk(ASSETS):
        for fn in fs:
            total += os.path.getsize(os.path.join(dp, fn))
    print("TOTAL assets MB:", round(total / 1e6, 1))


if __name__ == "__main__":
    main()
