"""Principled BSDF materials for the stapler scene (PBR textures + procedural micro detail)."""
import glob
import os

import bpy

from st_common import S, TEX

IMGS = {}


def img(name):
    """Load (or reuse) an image from ASSETS/tex; return None when missing."""
    if name in IMGS:
        return IMGS[name]
    path = os.path.join(TEX, name)
    if not os.path.exists(path):
        # ambientCG zips unpack into TEX/<Material>/... subfolders
        alt = glob.glob(os.path.join(TEX, "*", name))
        if alt:
            path = alt[0]
    if not os.path.exists(path):
        print("WARN missing texture:", path)
        IMGS[name] = None
        return None
    im = bpy.data.images.load(path, check_existing=True)
    IMGS[name] = im
    return im


def _base(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    out = nt.nodes.get("Material Output")
    S["mats"][name] = m
    return m, nt, bsdf, out


def Sin(node, name, value):
    if name in node.inputs:
        try:
            node.inputs[name].default_value = value
        except Exception as e:  # noqa: BLE001
            print("WARN set", node.bl_idname, name, e)
    else:
        print("WARN no input", node.bl_idname, name)


def node(nt, kind, x=0, y=0, label=None, **props):
    n = nt.nodes.new(kind)
    n.location = (x, y)
    if label:
        n.label = label
    for k, v in props.items():
        if k.startswith("in_"):
            Sin(n, k[3:], v)
        else:
            setattr(n, k, v)
    return n


def tex_image(nt, image, x, y, vector=None, projection="FLAT", colorspace=None, label=None):
    n = node(nt, "ShaderNodeTexImage", x, y, label=label)
    n.image = image
    n.projection = projection
    if image is not None and colorspace:
        image.colorspace_settings.name = colorspace
    if vector is not None:
        nt.links.new(vector, n.inputs["Vector"])
    return n


def mapping(nt, x, y, vec, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
    n = node(nt, "ShaderNodeMapping", x, y)
    n.inputs["Location"].default_value = loc
    n.inputs["Rotation"].default_value = rot
    n.inputs["Scale"].default_value = scale
    nt.links.new(vec, n.inputs["Vector"])
    return n


def noise_rough(nt, bsdf, x, y, scale=30.0, lo=0.12, hi=0.22, detail=4.0, coord=None):
    tc = coord or node(nt, "ShaderNodeTexCoord", x - 420, y)
    n = node(nt, "ShaderNodeTexNoise", x - 220, y)
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = 0.6
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    mr = node(nt, "ShaderNodeMapRange", x, y)
    mr.inputs["From Min"].default_value = 0.3
    mr.inputs["From Max"].default_value = 0.7
    mr.inputs["To Min"].default_value = lo
    mr.inputs["To Max"].default_value = hi
    nt.links.new(n.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    return mr


def bump_noise(nt, bsdf, x, y, scale=300.0, strength=0.05, distance=0.0001, coord=None):
    tc = coord or node(nt, "ShaderNodeTexCoord", x - 380, y)
    n = node(nt, "ShaderNodeTexNoise", x - 200, y)
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = 2.0
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    bp = node(nt, "ShaderNodeBump", x, y)
    bp.inputs["Strength"].default_value = strength
    bp.inputs["Distance"].default_value = distance
    nt.links.new(n.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    return bp


def build_materials():
    # ------------------------------------------------------------------ chrome top arm
    m, nt, b, out = _base("chrome")
    Sin(b, "Base Color", (0.87, 0.88, 0.90, 1))
    Sin(b, "Metallic", 1.0)
    Sin(b, "Anisotropic", 0.35)
    noise_rough(nt, b, -180, 200, scale=60.0, lo=0.055, hi=0.115)
    bump_noise(nt, b, -180, -140, scale=1400.0, strength=0.025, distance=0.000012)

    # ------------------------------------------------------------------ driver blade
    m, nt, b, out = _base("blade")
    Sin(b, "Base Color", (0.84, 0.86, 0.88, 1))
    Sin(b, "Metallic", 1.0)
    noise_rough(nt, b, -180, 150, scale=150.0, lo=0.035, hi=0.085)

    # ------------------------------------------------------------------ anvil machined steel
    m, nt, b, out = _base("steel")
    Sin(b, "Base Color", (0.63, 0.655, 0.685, 1))
    Sin(b, "Metallic", 1.0)
    Sin(b, "Anisotropic", 0.55)
    noise_rough(nt, b, -180, 200, scale=85.0, lo=0.13, hi=0.24)
    bump_noise(nt, b, -180, -150, scale=1800.0, strength=0.025, distance=0.000012)

    # ------------------------------------------------------------------ anvil disc face (brushed satin stainless)
    # A satin finish instead of a mirror: the face keeps a soft silver gradient from the cards
    # instead of clipping to white, so the two dark clincher grooves stay legible at low angles.
    m, nt, b, out = _base("anvil_steel")
    Sin(b, "Base Color", (0.50, 0.52, 0.545, 1))
    Sin(b, "Metallic", 1.0)
    Sin(b, "Anisotropic", 0.45)
    noise_rough(nt, b, -180, 200, scale=75.0, lo=0.27, hi=0.37)
    bump_noise(nt, b, -180, -150, scale=2600.0, strength=0.04, distance=0.000014)

    # ------------------------------------------------------------------ groove cut faces (blued steel, matte)
    m, nt, b, out = _base("groove")
    Sin(b, "Base Color", (0.026, 0.032, 0.044, 1))
    Sin(b, "Metallic", 0.55)
    Sin(b, "Anisotropic", 0.15)
    noise_rough(nt, b, -180, 150, scale=170.0, lo=0.46, hi=0.60)

    # ------------------------------------------------------------------ dark seat ring / gap
    m, nt, b, out = _base("seat")
    Sin(b, "Base Color", (0.010, 0.012, 0.015, 1))
    Sin(b, "Metallic", 0.2)
    Sin(b, "Roughness", 0.55)

    # ------------------------------------------------------------------ midnight satin enamel base
    m, nt, b, out = _base("base_dark")
    Sin(b, "Base Color", (0.020, 0.027, 0.040, 1))
    Sin(b, "Metallic", 0.35)
    Sin(b, "Coat Weight", 0.4)
    Sin(b, "Coat Roughness", 0.09)
    Sin(b, "Specular IOR Level", 0.55)
    noise_rough(nt, b, -180, 230, scale=26.0, lo=0.26, hi=0.40)
    bump_noise(nt, b, -180, -140, scale=1600.0, strength=0.03, distance=0.00001)

    # ------------------------------------------------------------------ black rubber foot
    m, nt, b, out = _base("rubber")
    Sin(b, "Base Color", (0.014, 0.014, 0.016, 1))
    Sin(b, "Metallic", 0.0)
    Sin(b, "Roughness", 0.62)
    bump_noise(nt, b, -180, -120, scale=320.0, strength=0.14, distance=0.0001)

    # ------------------------------------------------------------------ walnut desk
    m, nt, b, out = _base("wood")
    uv = node(nt, "ShaderNodeTexCoord", -1100, 100)
    mp = mapping(nt, -900, 160, uv.outputs["UV"], scale=(3.0, 3.0, 1.0), rot=(0.0, 0.0, 0.0))
    d = tex_image(nt, img("wood_table_001_diff_2k.jpg"), -660, 320, mp.outputs["Vector"], colorspace="sRGB")
    if d.image is not None:
        mix = node(nt, "ShaderNodeMixRGB", -380, 320, blend_type="MULTIPLY")
        mix.inputs["Fac"].default_value = 1.0
        nt.links.new(d.outputs["Color"], mix.inputs["Color1"])
        mix.inputs["Color2"].default_value = (1.10, 1.00, 0.92, 1.0)
        # gentle desaturation so the walnut stays wood, not orange plastic
        hsv = node(nt, "ShaderNodeHueSaturation", -170, 320)
        hsv.inputs["Saturation"].default_value = 0.80
        hsv.inputs["Value"].default_value = 1.0
        nt.links.new(mix.outputs["Color"], hsv.inputs["Color"])
        nt.links.new(hsv.outputs["Color"], b.inputs["Base Color"])
    else:
        Sin(b, "Base Color", (0.20, 0.10, 0.05, 1))
    arm = tex_image(nt, img("wood_table_001_arm_2k.jpg"), -660, 20, mp.outputs["Vector"], colorspace="Non-Color")
    if arm.image is not None:
        sep = node(nt, "ShaderNodeSeparateColor", -430, 20)
        nt.links.new(arm.outputs["Color"], sep.inputs["Color"])
        mr = node(nt, "ShaderNodeMapRange", -260, 20)
        mr.inputs["From Min"].default_value = 0.15
        mr.inputs["From Max"].default_value = 0.85
        mr.inputs["To Min"].default_value = 0.28
        mr.inputs["To Max"].default_value = 0.58
        nt.links.new(sep.outputs["Green"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])
    else:
        Sin(b, "Roughness", 0.42)
    nor = tex_image(nt, img("wood_table_001_nor_gl_2k.jpg"), -660, -260, mp.outputs["Vector"], colorspace="Non-Color")
    if nor.image is not None:
        nm = node(nt, "ShaderNodeNormalMap", -360, -260)
        nm.inputs["Strength"].default_value = 0.8
        nt.links.new(nor.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    Sin(b, "Specular IOR Level", 0.42)

    # ------------------------------------------------------------------ printed paper
    m, nt, b, out = _base("paper")
    uv = node(nt, "ShaderNodeTexCoord", -1150, 80)
    mp1 = mapping(nt, -960, 220, uv.outputs["UV"], scale=(1.0, 1.0, 1.0))
    printed = tex_image(nt, img("paper_printed.png"), -740, 260, mp1.outputs["Vector"], colorspace="sRGB")
    mp2 = mapping(nt, -960, -120, uv.outputs["UV"], scale=(2.3, 2.3, 1.0))
    fib = tex_image(nt, img("Paper001_2K-JPG_Color.jpg"), -740, -160, mp2.outputs["Vector"], colorspace="sRGB")
    if printed.image is not None and fib.image is not None:
        mix = node(nt, "ShaderNodeMixRGB", -440, 220, blend_type="OVERLAY")
        mix.inputs["Fac"].default_value = 0.24
        nt.links.new(printed.outputs["Color"], mix.inputs["Color1"])
        nt.links.new(fib.outputs["Color"], mix.inputs["Color2"])
        nt.links.new(mix.outputs["Color"], b.inputs["Base Color"])
    elif printed.image is not None:
        nt.links.new(printed.outputs["Color"], b.inputs["Base Color"])
    else:
        Sin(b, "Base Color", (0.86, 0.82, 0.72, 1))
    Sin(b, "Roughness", 0.80)
    Sin(b, "Specular IOR Level", 0.28)
    Sin(b, "Sheen Weight", 0.06)
    fnor = tex_image(nt, img("Paper001_2K-JPG_NormalGL.jpg"), -740, -460, mp2.outputs["Vector"], colorspace="Non-Color")
    if fnor.image is not None:
        nm = node(nt, "ShaderNodeNormalMap", -430, -460)
        nm.inputs["Strength"].default_value = 0.30
        nt.links.new(fnor.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    else:
        bump_noise(nt, b, -300, -460, scale=420.0, strength=0.08, distance=0.00005)

    # ------------------------------------------------------------------ brass coin (easter egg prop)
    m, nt, b, out = _base("coin")
    Sin(b, "Base Color", (0.76, 0.55, 0.20, 1))
    Sin(b, "Metallic", 1.0)
    noise_rough(nt, b, -180, 150, scale=90.0, lo=0.16, hi=0.30)
    bump_noise(nt, b, -180, -140, scale=250.0, strength=0.04, distance=0.00003)

    # ------------------------------------------------------------------ notebook (leather-ish)
    m, nt, b, out = _base("notebook")
    Sin(b, "Base Color", (0.022, 0.028, 0.045, 1))
    Sin(b, "Roughness", 0.48)
    Sin(b, "Specular IOR Level", 0.4)
    Sin(b, "Coat Weight", 0.15)
    Sin(b, "Coat Roughness", 0.25)
    bump_noise(nt, b, -180, -120, scale=240.0, strength=0.12, distance=0.00008)

    # ------------------------------------------------------------------ dust motes (emissive bokeh specks)
    m, nt, b, out = _base("mote")
    Sin(b, "Base Color", (1.0, 0.86, 0.68, 1))
    Sin(b, "Roughness", 0.5)
    if "Emission Color" in b.inputs:
        b.inputs["Emission Color"].default_value = (1.0, 0.78, 0.52, 1)
        b.inputs["Emission Strength"].default_value = 3.2
    elif "Emission" in b.inputs:
        b.inputs["Emission"].default_value = (1.0, 0.78, 0.52, 1)
        b.inputs["Emission Strength"].default_value = 3.2

    print("materials:", len(S["mats"]))
