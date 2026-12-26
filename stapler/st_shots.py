"""Cycles setup, world/lights/camera, visibility sets and the pure apply_frame(frame) state function."""
import math
import os

import bpy
from mathutils import Vector

from st_common import (
    ANVIL_X,
    CROWN_FINAL_Z,
    CROWN_REST_Z,
    CUTS,
    FPS,
    HDRI,
    HINGE_Z,
    RES_X,
    RES_Y,
    S,
    STAPLE_X,
    THETA_MAX,
    blade_bottom_x,
    blade_bottom_z,
    bump,
    clamp,
    curl_from_theta,
    ease_in,
    ease_in_out,
    ease_out,
    lerp,
    obj,
    press_theta_from_p,
    shot_at,
    smoothstep,
    smootherstep,
    WIRE_R,
    vlerp,
    GROOVE_DROP,
)
from st_geometry import update_wire

# Resolution-fraction of the full 36 mm sensor for the fixed output aspect
_HCOV_SENSOR_PORTRAIT = 0.036 * (RES_X / RES_Y)   # 0.02025 m
_HCOV_SENSOR_6A = 0.036                            # 6A is 1080x960 (landscape)


def s_for_cov(lens, hcov, landscape=False):
    """Thin-lens focus distance (m) so the horizontal frame covers `hcov` metres."""
    sens = _HCOV_SENSOR_6A if landscape else _HCOV_SENSOR_PORTRAIT
    return (lens / 1000.0) * (1.0 + hcov / sens)


def orbit(target, az_deg, el_deg, dist):
    """Camera position on a sphere around target. az=0 is dead front (-Y), +az toward +X."""
    az, el = math.radians(az_deg), math.radians(el_deg)
    return (target[0] + dist * math.cos(el) * math.sin(az),
            target[1] - dist * math.cos(el) * math.cos(az),
            target[2] + dist * math.sin(el))


# ---------------------------------------------------------------------------
# Cycles + resolution + colour management
# ---------------------------------------------------------------------------
def setup_scene(samples=64, prefer_gpu=False, denoise=True):
    sc = bpy.context.scene
    S["scene"] = sc
    sc.render.engine = "CYCLES"
    sc.render.resolution_x = RES_X
    sc.render.resolution_y = RES_Y
    sc.render.resolution_percentage = 100
    sc.render.fps = FPS
    sc.render.fps_base = 1.0
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    sc.render.image_settings.compression = 20
    sc.render.film_transparent = False
    sc.render.use_file_extension = True
    sc.render.use_motion_blur = False

    cy = sc.cycles
    cy.device = "CPU"
    if prefer_gpu:
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for dt in ("OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = dt
                    prefs.get_devices()
                    devs = [(d.name, d.type, d.use) for d in prefs.devices]
                    print("CYCLES DEVICES", dt, devs, flush=True)
                    if any(d.type == dt for d in prefs.devices):
                        for d in prefs.devices:
                            d.use = d.type == dt
                        cy.device = "GPU"
                        print("CYCLES USING", dt, flush=True)
                        break
                except Exception as e:  # noqa: BLE001
                    print("GPU setup fail", dt, e, flush=True)
        except Exception as e:  # noqa: BLE001
            print("GPU prefs fail", e, flush=True)
    else:
        print("CYCLES DEVICE CPU", flush=True)

    cy.samples = samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.adaptive_min_samples = max(8, samples // 4)
    cy.use_denoising = denoise
    try:
        cy.denoiser = "OPENIMAGEDENOISE"
        cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        cy.denoising_prefilter = "ACCURATE"
    except Exception as e:  # noqa: BLE001
        print("denoiser warn", e)
    cy.max_bounces = 8
    cy.diffuse_bounces = 4
    cy.glossy_bounces = 4
    cy.transmission_bounces = 4
    cy.transparent_max_bounces = 8

    # Optional env-var overrides (used by render benchmarks / cloud workers).
    def _env_int(name, default):
        v = os.environ.get(name, "")
        try:
            return int(v) if v != "" else default
        except ValueError:
            return default

    def _env_float(name, default):
        v = os.environ.get(name, "")
        try:
            return float(v) if v != "" else default
        except ValueError:
            return default

    cy.adaptive_threshold = _env_float("STAPLER_ADAPTIVE", cy.adaptive_threshold)
    cy.adaptive_min_samples = _env_int("STAPLER_MIN_SAMPLES", cy.adaptive_min_samples)
    cy.max_bounces = _env_int("STAPLER_MAX_BOUNCES", cy.max_bounces)
    cy.diffuse_bounces = _env_int("STAPLER_DIFFUSE_BOUNCES", cy.diffuse_bounces)
    cy.glossy_bounces = _env_int("STAPLER_GLOSSY_BOUNCES", cy.glossy_bounces)
    cy.transmission_bounces = _env_int("STAPLER_TRANSMISSION_BOUNCES", cy.transmission_bounces)
    cy.transparent_max_bounces = _env_int("STAPLER_TRANSPARENT_BOUNCES", cy.transparent_max_bounces)
    if os.environ.get("STAPLER_PREFILTER", ""):
        try:
            cy.denoising_prefilter = os.environ["STAPLER_PREFILTER"]
        except Exception as e:  # noqa: BLE001
            print("prefilter warn", e)
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.sample_clamp_indirect = 10.0
    cy.sample_clamp_direct = 0.0
    cy.use_light_tree = True
    try:
        cy.use_auto_tile = False
    except Exception:  # noqa: BLE001
        pass

    vs = sc.view_settings
    vs.view_transform = "AgX"
    look_ok = None
    for cand in ("AgX - Medium High Contrast", "AgX - Base Contrast", "Medium High Contrast", "None"):
        try:
            vs.look = cand
            look_ok = cand
            break
        except Exception:  # noqa: BLE001
            continue
    print("VIEW:", vs.view_transform, "LOOK:", look_ok, flush=True)
    vs.exposure = 0.0
    vs.gamma = 1.0
    S["samples"] = samples
    return sc


# ---------------------------------------------------------------------------
# World + lights
# ---------------------------------------------------------------------------
# Powers are tuned for the tabletop scale (object ~15 cm, lights 0.4-1 m away):
# a 150 W softbox at 0.9 m clips paper and chrome at this distance.
# The area lights are DIFFUSE sources only (specular_factor = 0); metal reflections
# come from the glossy-only studio cards in build_cards() + the rotated HDRI world.
WORLD_STRENGTH = 0.045
WORLD_ROT = -2.0  # rad; puts the HDRI's bright window behind the stapler (+Y side)
KEY_W, RIM_W, FILL_W, GLINT_W, KICK_W = 6.8, 4.0, 1.25, 1.15, 1.45


def _env_tex():
    for fn, rot in (("brown_photostudio_02_4k.hdr", WORLD_ROT), ("brown_photostudio_02_2k.hdr", WORLD_ROT),
                    ("studio_small_08_4k.hdr", 0.0), ("studio_small_08_2k.hdr", 0.0)):
        p = os.path.join(HDRI, fn)
        if os.path.exists(p):
            return p, rot
    return None, 0.0


def build_world():
    sc = S["scene"]
    w = bpy.data.worlds.new("World")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = nt.nodes.get("Background")
    out = nt.nodes.get("World Output")
    path, rot = _env_tex()
    if path:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = (0.0, 0.0, rot)
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(path, check_existing=True)
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = WORLD_STRENGTH
        S["world_strength"] = bg.inputs["Strength"]
    else:
        bg.inputs["Color"].default_value = (0.22, 0.25, 0.30, 1)
        bg.inputs["Strength"].default_value = 0.05
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return w


def add_area(name, loc, target, size, size_y, energy, color):
    li = bpy.data.lights.new(name, "AREA")
    li.shape = "RECTANGLE"
    li.size = size
    li.size_y = size_y
    li.energy = energy
    li.color = color
    # diffuse illumination only - glossy reflections are art-directed with cards
    try:
        li.specular_factor = 0.0
    except Exception as e:  # noqa: BLE001
        print("specular_factor warn", e)
    ob = bpy.data.objects.new(name, li)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    S["objs"][name] = ob
    return ob


def build_lights():
    L = {}
    # warm softbox key, front-right-above (lights the desk and paints long chrome highlights)
    L["key"] = add_area("key_softbox", (0.52, -0.58, 0.78), (0.03, -0.01, 0.02),
                        0.95, 0.75, KEY_W, (1.0, 0.87, 0.74))
    # cool rim strip behind-left
    L["rim"] = add_area("rim_strip", (-0.42, 0.50, 0.46), (0.04, 0.0, 0.03),
                        0.14, 0.85, RIM_W, (0.72, 0.84, 1.0))
    # soft front fill, low
    L["fill"] = add_area("front_fill", (0.28, -0.68, 0.24), (0.05, 0.0, 0.025),
                         0.85, 0.50, FILL_W, (1.0, 0.93, 0.85))
    # narrow warm glint strip above/front for anvil and chrome edges
    L["glint"] = add_area("anvil_glint", (0.10, -0.13, 0.34), (0.05, 0.0, 0.02),
                          0.30, 0.07, GLINT_W, (1.0, 0.74, 0.48))
    # back kicker behind the stapler (separates chrome silhouette from the desk)
    L["kick"] = add_area("back_kicker", (-0.05, 0.34, 0.20), (0.045, 0.0, 0.03),
                         0.55, 0.22, KICK_W, (1.0, 0.80, 0.60))
    S["lights"] = L
    return L


# ---------------------------------------------------------------------------
# Glossy-only studio cards (softboxes / strips / bounce panels for metal)
# ---------------------------------------------------------------------------
def _card_material(name, color, strength):
    m = bpy.data.materials.get("card_" + name)
    if m is not None:
        return m
    m = bpy.data.materials.new("card_" + name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is not None:
        nt.nodes.remove(bsdf)
    out = nt.nodes.get("Material Output")
    em = nt.nodes.new("ShaderNodeEmission")
    em.name = "CardEmission"
    em.inputs["Color"].default_value = (color[0], color[1], color[2], 1.0)
    em.inputs["Strength"].default_value = strength
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sub = nt.nodes.new("ShaderNodeVectorMath")
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = (0.5, 0.5, 0.0)
    scl = nt.nodes.new("ShaderNodeVectorMath")
    scl.operation = "MULTIPLY"
    scl.inputs[1].default_value = (2.0, 2.0, 0.0)
    ln = nt.nodes.new("ShaderNodeVectorMath")
    ln.operation = "LENGTH"
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.interpolation_type = "SMOOTHERSTEP"
    mr.inputs["From Min"].default_value = 0.15
    mr.inputs["From Max"].default_value = 1.25
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.28
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = float(strength)
    nt.links.new(tc.outputs["UV"], sub.inputs[0])
    nt.links.new(sub.outputs["Vector"], scl.inputs[0])
    nt.links.new(scl.outputs["Vector"], ln.inputs[0])
    nt.links.new(ln.outputs["Value"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], mul.inputs[0])
    nt.links.new(mul.outputs["Value"], em.inputs["Strength"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    m["card_strength"] = float(strength)
    return m


def _glossy_only(ob):
    ob.visible_camera = False
    ob.visible_diffuse = False
    ob.visible_glossy = True
    ob.visible_transmission = False
    ob.visible_volume_scatter = False
    ob.visible_shadow = False


def add_card(name, loc, target, size_x, size_y, color, strength, roll=0.0):
    from mathutils import Quaternion

    bpy.ops.mesh.primitive_plane_add(size=1.0, location=loc)
    ob = bpy.context.object
    ob.name = name
    ob.data.name = name
    ob.scale = (float(size_x), float(size_y), 1.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    d = Vector(target) - Vector(loc)
    q = d.to_track_quat("-Z", "Y")
    if roll:
        q = q @ Quaternion((0.0, 0.0, 1.0), roll)
    ob.rotation_euler = q.to_euler()
    ob.data.materials.append(_card_material(name, color, strength))
    _glossy_only(ob)
    S["objs"][name] = ob
    return ob


def build_cards():
    """Studio softboxes/flags that only show up in glossy reflections (ray visibility).

    Angles: phi is measured around the subject from +Y (behind, 0 deg) toward +X (90 deg);
    front (camera side) is phi = 180. Cameras mostly sit at phi 140-225 looking across the
    subject toward +Y, so horizontal top faces reflect the card arc behind the stapler.
    """
    T = Vector((0.030, -0.004, 0.028))

    def cpos(phi_deg, el_deg, r):
        p, e = math.radians(phi_deg), math.radians(el_deg)
        return (T.x + r * math.cos(e) * math.sin(p),
                T.y + r * math.cos(e) * math.cos(p),
                T.z + r * math.sin(e))

    specs = [
        # name, phi, el, r, size_x, size_y, colour, strength
        ("card_back_window", 34.0, 19.0, 0.62, 0.42, 0.30, (1.0, 0.92, 0.80), 7.5),
        ("card_back_cool", -28.0, 20.0, 0.62, 0.40, 0.32, (0.80, 0.89, 1.0), 5.5),
        ("card_back_strip", 8.0, 34.0, 0.62, 0.06, 0.44, (1.0, 0.95, 0.88), 12.0),
        ("card_front_strip", -150.0, 12.0, 0.62, 0.085, 0.50, (0.92, 0.96, 1.0), 11.0),
        ("card_front_fill", 152.0, 10.0, 0.62, 0.30, 0.26, (1.0, 0.89, 0.76), 3.2),
        ("card_shoulder_strip", -128.0, 40.0, 0.60, 0.07, 0.50, (1.0, 0.86, 0.68), 16.0),
        ("card_low_rail", 176.0, 5.0, 0.62, 0.38, 0.055, (1.0, 0.80, 0.58), 8.0),
    ]
    cards = {}
    for name, phi, el, r, sx, sy, col, st in specs:
        loc = cpos(phi, el, r)
        cards[name] = add_card(name, loc, T, sx, sy, col, st)
    # big overhead softbox (covers top-down anvil macros and high-angle shots)
    cards["card_top_box"] = add_card("card_top_box", (0.030, 0.065, 0.52), (0.040, 0.0, 0.020),
                                     0.58, 0.46, (1.0, 0.95, 0.88), 6.0)
    S["cards"] = cards
    return cards


def build_camera():
    cam_data = bpy.data.cameras.new("Camera")
    cam = bpy.data.objects.new("Camera", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    S["scene"].camera = cam
    S["camera"] = cam
    S["objs"]["Camera"] = cam
    cam_data.sensor_fit = "AUTO"
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.004
    cam_data.clip_end = 60.0
    cam_data.dof.use_dof = True
    return cam


def set_camera(pos, target, lens, fstop, focus, shift_y=0.0):
    cam = S["camera"]
    cam.location = pos
    target = Vector(target)
    d = target - Vector(pos)
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    cam.data.sensor_fit = "AUTO"
    cam.data.dof.use_dof = True
    cam.data.dof.aperture_fstop = fstop
    cam.data.dof.focus_distance = max(0.01, (Vector(focus) - Vector(pos)).length)
    cam.data.shift_y = shift_y
    cam.data.shift_x = 0.0


# ---------------------------------------------------------------------------
# Visibility
# ---------------------------------------------------------------------------
ALL_GROUPS = ("arm", "base", "anvil", "wire", "paper_low", "paper_top", "lift", "desk", "deskprops", "motes")


def set_vis(visible):
    for gname in ALL_GROUPS:
        for ob in S["groups"].get(gname, []):
            ob.hide_render = gname not in visible


# ---------------------------------------------------------------------------
# Mechanic state
# ---------------------------------------------------------------------------
def reset_shared():
    ob = obj("hero_wire")
    ob.location = (STAPLE_X, 0.0, CROWN_REST_Z)
    ob.rotation_euler = (0.0, 0.0, 0.0)
    update_wire(0.0, 0.0)
    obj("pivot").rotation_euler = (0.0, 0.0, 0.0)
    obj("anvil_empty").rotation_euler = (0.0, 0.0, 0.0)
    lift = obj("lift_sheet")
    l0 = S["lift0"]
    lift.location = l0["loc"]
    lift.rotation_euler = l0["rot"]
    for m in S["motes"]:
        m["obj"].location = m["base"]


def set_mech(theta, curl_sign=1.0, anvil_angle=0.0, follow_wire=True):
    """theta = arm press angle (rad) >= 0; curl_sign +1 inward (+X), -1 outward (-X)."""
    obj("pivot").rotation_euler = (0.0, theta, 0.0)
    obj("anvil_empty").rotation_euler = (0.0, 0.0, anvil_angle)
    u = curl_from_theta(theta)
    cx = blade_bottom_x(theta)
    cz = blade_bottom_z(theta) - WIRE_R
    update_wire(curl_sign * u, curl_sign * u, crown_z=cz)
    if follow_wire:
        w = obj("hero_wire")
        w.location = (cx, 0.0, cz)
        w.rotation_euler = (0.0, 0.0, 0.0)
    return u


def press_curve(t, t0, t1, hold_to=None, release_to=None):
    p = smoothstep(t0, t1, t)
    if hold_to is not None and release_to is not None:
        p *= 1.0 - smoothstep(hold_to, release_to, t)
    return p


# ---------------------------------------------------------------------------
# Shot-specific state + camera
# ---------------------------------------------------------------------------
def _vis(*extra):
    return set(extra) | {"desk", "deskprops"}


def apply_shot(name, frame, f0, f1, variant=None):
    t = (frame - f0) / FPS
    dur = (f1 - f0) / FPS
    s = clamp(t / dur)
    e = ease_in_out(0.0, 1.0, s)

    reset_shared()

    if name == "0A":
        # low 3/4 push-in: press, hold, release; the staple stays behind in the paper
        set_vis(_vis("arm", "base", "anvil", "wire", "paper_low", "paper_top"))
        p = press_curve(t, 0.50, 1.70, 2.55, 3.30)
        theta = press_theta_from_p(p)
        set_mech(theta, 1.0, 0.0)
        if t > 2.55:
            set_mech(THETA_MAX, 1.0, 0.0, follow_wire=False)
            obj("hero_wire").location = (STAPLE_X, 0.0, CROWN_FINAL_Z)
            obj("pivot").rotation_euler = (0.0, theta, 0.0)
        tgt = vlerp((0.045, -0.006, 0.0270), (0.048, -0.004, 0.0265), e)
        lens = 52.0
        dist = s_for_cov(lens, lerp(0.170, 0.152, e))
        pos = orbit(tgt, lerp(-34.0, -29.0, e), lerp(19.0, 16.0, e), dist)
        set_camera(pos, tgt, lens, 9.0, (0.050, -0.004, 0.0270), shift_y=-0.055)

    elif name == "0B":
        # cutaway under-page close-up: leg tips land, then curl inward over the anvil
        set_vis(_vis("base", "anvil", "wire"))
        p_contact = THETA_CONTACT_FRAC()
        p = 0.0
        if t >= 0.18:
            p = min(p_contact, smoothstep(0.18, 0.62, t) * p_contact)
        if t > 0.62:
            p = p_contact + (1 - p_contact) * smoothstep(0.62, 1.95, t)
        theta = press_theta_from_p(p)
        set_mech(theta, 1.0, 0.0)
        tgt = vlerp((0.0502, 0.000, 0.0250), (0.0510, 0.000, 0.0228), e)
        lens = 58.0
        dist = s_for_cov(lens, lerp(0.050, 0.041, e))
        pos = orbit(tgt, lerp(34.0, 18.0, e), lerp(36.0, 26.0, e), dist)
        set_camera(pos, tgt, lens, 22.0, (0.0508, -0.001, 0.0218), shift_y=-0.03)

    elif name == "1A":
        # tight macro side-on: driver blade pushes down; crown rides the blade, legs untouched
        set_vis(_vis("arm", "wire", "paper_low", "paper_top"))
        p = 0.12 * smoothstep(0.15, 1.15, t) + 0.05 * smoothstep(1.15, 1.6, t)
        theta = press_theta_from_p(p)
        set_mech(theta, 1.0, 0.0)
        tgt = vlerp((0.048, -0.002, 0.0302), (0.049, -0.002, 0.0298), e)
        lens = 70.0
        dist = s_for_cov(lens, lerp(0.057, 0.053, e))
        pos = orbit(tgt, lerp(17.0, 9.0, e), 8.5, dist)
        f = vlerp((0.050, -0.004, 0.0272), (0.050, -0.004, 0.0308), ease_in_out(0.35, 1.55, t))
        set_camera(pos, tgt, lens, 16.0, f, shift_y=-0.05)

    elif name == "1B":
        # slow orbit below the paper edge, rising slightly: straight legs hang in empty air
        set_vis(_vis("wire", "paper_low", "paper_top"))
        p = 0.10 + 0.05 * smoothstep(0.0, 1.2, t)
        theta = press_theta_from_p(p)
        set_mech(theta, 1.0, 0.0)
        tgt = vlerp((0.0500, 0.000, 0.0262), (0.0502, 0.000, 0.0258), e)
        lens = 62.0
        dist = s_for_cov(lens, lerp(0.042, 0.040, e))
        pos = orbit(tgt, lerp(52.0, 20.0, e), lerp(2.0, 15.0, e), dist)
        set_camera(pos, tgt, lens, 20.0, (0.050, -0.001, 0.0262), shift_y=-0.04)

    elif name == "2A":
        # crane/dolly drop into the base recess, landing on the little steel plate
        set_vis(_vis("base", "anvil"))
        set_mech(0.0, 1.0, 0.0)
        eo = ease_out(0.0, 2.0, t)
        tgt = vlerp((0.050, 0.0, 0.0220), (0.050, 0.0, 0.0210), eo)
        lens = lerp(42.0, 58.0, eo)
        dist = s_for_cov(lens, lerp(0.170, 0.042, eo))
        pos = orbit(tgt, lerp(-22.0, 14.0, eo), lerp(48.0, 28.0, eo), dist)
        set_camera(pos, tgt, lens, 16.0, (0.050, -0.001, 0.0209), shift_y=-0.03)

    elif name == "2B":
        # macro 26-degree arc across the plate face + soft rack focus
        set_vis(_vis("base", "anvil"))
        set_mech(0.0, 1.0, 0.0)
        tgt = (0.050, 0.000, 0.0208)
        lens = 68.0
        dist = s_for_cov(lens, 0.032)
        pos = orbit(tgt, lerp(44.0, 16.0, e), 44.0, dist)
        f = vlerp((0.0545, -0.0065, 0.0208), (0.0525, 0.0035, 0.0208), smoothstep(0.5, 2.4, t))
        set_camera(pos, tgt, lens, 40.0, f, shift_y=-0.02)

    elif name == "3A":
        # top-down macro slide across the anvil face: both grooves + well/ramp
        set_vis(_vis("base", "anvil"))
        set_mech(0.0, 1.0, 0.0)
        tgt = vlerp((0.0440, -0.0012, 0.0208), (0.0565, 0.0012, 0.0208), e)
        lens = 70.0
        dist = s_for_cov(lens, lerp(0.0335, 0.0270, e))
        pos = orbit(tgt, 25.0, 74.0, dist)
        set_camera(pos, tgt, lens, 45.0, (tgt[0], tgt[1], 0.0208), shift_y=-0.02)

    elif name == "3B":
        # leg tips drop into the wells, ride the ramps, roll inward flat
        set_vis(_vis("base", "anvil", "wire"))
        p_contact = THETA_CONTACT_FRAC()
        p = 0.0
        if t > 0.10:
            p = min(p_contact, smoothstep(0.10, 0.60, t) * p_contact)
        if t > 0.62:
            p = p_contact + (1 - p_contact) * smoothstep(0.62, 2.02, t)
        theta = press_theta_from_p(p)
        set_mech(theta, 1.0, 0.0)
        tgt = vlerp((0.0510, 0.000, 0.0242), (0.0522, 0.000, 0.0232), e)
        lens = 64.0
        dist = s_for_cov(lens, lerp(0.043, 0.039, e))
        pos = orbit(tgt, lerp(28.0, 14.0, e), lerp(25.0, 20.0, e), dist)
        set_camera(pos, tgt, lens, 22.0, (0.0515, -0.002, 0.0222), shift_y=-0.03)

    elif name == "4A":
        # top-down, slow 180-degree coin-like spin of the anvil disc
        set_vis(_vis("base", "anvil"))
        ang = math.pi * ease_in_out(0.55, 1.90, t)
        set_mech(0.0, 1.0, ang)
        tgt = (0.050, 0.000, 0.0208)
        lens = 68.0
        dist = s_for_cov(lens, lerp(0.031, 0.029, e))
        pos = orbit(tgt, lerp(-18.0, 2.0, e), 72.0, dist)
        set_camera(pos, tgt, lens, 32.0, (0.050, 0.0, 0.0208), shift_y=-0.02)

    elif name == "4B":
        # reversed grooves: push-in on the outward ramps (anvil turned 180)
        set_vis(_vis("base", "anvil"))
        set_mech(0.0, 1.0, math.pi)
        tgt = vlerp((0.0500, 0.000, 0.0208), (0.0488, 0.000, 0.0208), e)
        lens = 70.0
        dist = s_for_cov(lens, lerp(0.040, 0.029, e))
        pos = orbit(tgt, lerp(22.0, 10.0, e), lerp(48.0, 42.0, e), dist)
        set_camera(pos, tgt, lens, 45.0, (0.0476, -0.001, 0.0208), shift_y=-0.02)

    elif name == "5A":
        # low side cutaway, matching 0A framing: anvil turned 180, legs flare outward (-X)
        set_vis(_vis("arm", "base", "anvil", "wire"))
        p_contact = THETA_CONTACT_FRAC()
        p = 0.0
        if t > 0.10:
            p = min(p_contact, smoothstep(0.10, 0.58, t) * p_contact)
        if t > 0.60:
            p = p_contact + (1 - p_contact) * smoothstep(0.60, 1.95, t)
        theta = press_theta_from_p(p)
        set_mech(theta, -1.0, math.pi)
        tgt = vlerp((0.047, -0.004, 0.0268), (0.049, -0.003, 0.0260), e)
        lens = 52.0
        dist = s_for_cov(lens, lerp(0.168, 0.150, e))
        pos = orbit(tgt, lerp(-33.0, -28.0, e), lerp(16.0, 14.0, e), dist)
        set_camera(pos, tgt, lens, 9.0, (0.050, -0.003, 0.0250), shift_y=-0.055)

    elif name == "5B":
        # the sheet lifts away; the outward-bent staple stays on the anvil, then pops free
        set_vis(_vis("base", "anvil", "wire", "lift"))
        lift = obj("lift_sheet")
        l0 = S["lift0"]
        ul = ease_in_out(0.10, 1.75, t)
        lift.location = (l0["loc"].x + 0.006 * ul, l0["loc"].y - 0.010 * ul, l0["loc"].z + 0.030 * ul)
        lift.rotation_euler = (l0["rot"].x + 0.34 * ul, 0.10 * ul, l0["rot"].z - 0.16 * ul)
        update_wire(-1.0, -1.0)
        w = obj("hero_wire")
        w.rotation_euler = (0.0, 0.0, 0.0)
        if t < 1.05:
            w.location = (STAPLE_X, 0.0, CROWN_FINAL_Z)
        elif t < 1.95:
            up = t - 1.05
            hop = 4.0 * up * (1.0 - up / 0.9) if up < 0.9 else 0.0
            e2 = smoothstep(1.05, 1.95, t)
            w.location = (STAPLE_X + 0.006 * e2, -0.026 * e2, CROWN_FINAL_Z - 0.0205 * e2 + 0.006 * hop)
            w.rotation_euler = (0.0, 0.0, 0.55 * e2)
        else:
            w.location = (STAPLE_X + 0.006, -0.026, 0.00055)
            w.rotation_euler = (0.0, 0.0, 0.55)
        obj("pivot").rotation_euler = (0.0, 0.0, 0.0)
        obj("anvil_empty").rotation_euler = (0.0, 0.0, math.pi)
        tgt = vlerp((0.053, -0.004, 0.0235), (0.053, -0.012, 0.0215), e)
        lens = 58.0
        dist = s_for_cov(lens, lerp(0.068, 0.090, e))
        pos = orbit(tgt, lerp(25.0, 17.0, e), lerp(24.0, 30.0, e), dist)
        # rack focus: staple on anvil -> hop -> desk spot
        if t < 0.95:
            f = (0.051, -0.003, 0.0220)
        elif t < 1.95:
            f = vlerp((0.051, -0.004, 0.0220), (0.056, -0.022, 0.0040), smoothstep(0.95, 1.95, t))
        else:
            f = (0.056, -0.024, 0.0020)
        set_camera(pos, tgt, lens, 11.0, f, shift_y=-0.03)

    elif name == "6A":
        # split-screen half panels (1080x960 each): slow lateral track, blade down on both halves
        var = variant or "top"
        set_vis(_vis("arm", "base", "anvil", "wire"))
        p_contact = THETA_CONTACT_FRAC()
        p = 0.0
        if t > 0.12:
            p = min(p_contact, smoothstep(0.12, 0.55, t) * p_contact)
        if t > 0.58:
            p = p_contact + (1 - p_contact) * smoothstep(0.58, 1.70, t)
        theta = press_theta_from_p(p)
        if var == "top":
            set_mech(theta, 1.0, 0.0)
        else:
            set_mech(theta, -1.0, math.pi)
        tgt = vlerp((0.046, -0.001, 0.0282), (0.050, -0.001, 0.0272), e)
        lens = 58.0
        dist = s_for_cov(lens, 0.095, landscape=True)
        pos = orbit(tgt, lerp(-20.0, 8.0, e), 12.0, dist)
        S["scene"].render.resolution_y = 960
        set_camera(pos, tgt, lens, 18.0, (0.050, -0.002, 0.0255), shift_y=0.0)

    elif name == "6B":
        # pull back to the settled desk hero: motes drift, anvil glints, clean caption band
        set_vis(_vis("arm", "base", "anvil", "motes"))
        set_mech(0.0, 1.0, 0.0)
        for m in S["motes"]:
            b = m["base"]
            m["obj"].location = (b.x + 0.003 * math.sin(m["ph"] + t * 0.5 * m["sp"]),
                                 b.y + 0.002 * math.cos(m["ph"] * 1.3 + t * 0.4 * m["sp"]),
                                 b.z + 0.008 * t * m["sp"])
        eo = ease_out(0.0, dur, t)
        tgt = vlerp((0.052, -0.007, 0.0275), (0.045, -0.009, 0.0265), eo)
        lens = 56.0
        dist = s_for_cov(lens, lerp(0.126, 0.164, eo))
        pos = orbit(tgt, lerp(-46.0, -40.0, eo), lerp(15.0, 18.0, eo), dist)
        set_camera(pos, tgt, lens, 5.0, (0.050, -0.008, 0.0265), shift_y=-0.05)

    else:
        raise ValueError("unknown shot " + name)

    sc = S["scene"]
    if name != "6A":
        sc.render.resolution_x = RES_X
        sc.render.resolution_y = RES_Y
    else:
        sc.render.resolution_x = RES_X
    return {"shot": name, "variant": variant, "t": t, "dur": dur, "frame": frame}


def THETA_CONTACT_FRAC():
    from st_common import THETA_CONTACT
    return THETA_CONTACT / THETA_MAX


def apply_frame(frame, variant=None):
    name, f0, f1 = shot_at(frame)
    return apply_shot(name, int(frame), f0, f1, variant=variant)
