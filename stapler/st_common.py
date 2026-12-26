"""Shared constants, math helpers and state registry for the stapler film scene."""
import math
import os

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.environ.get("STAPLER_ASSETS") or os.path.join(HERE, "assets")
TEX = os.path.join(ASSETS, "tex")
HDRI = os.path.join(ASSETS, "hdri")

FPS = 30
DURATION = 45.0
TOTAL_FRAMES = 1350
RES_X, RES_Y = 1080, 1920

# ---------------------------------------------------------------------------
# Mechanism constants (metres, real-world scale)
# ---------------------------------------------------------------------------
WIRE_R = 0.0002025          # 26/6 staple wire radius (0.405 mm wire)
CROWN_HALF = 0.00635        # 12.7 mm crown
LEG_LEN = 0.006             # 6 mm legs
GROOVE_DROP = 0.0016        # (legacy) ramp rise of the clincher groove

# Clincher groove profile (anvil-local x relative to the anvil centre, metres).
# Deep concave well near x_rel = 0, smooth rising ramp toward +x.
GROOVE_X0, GROOVE_X1 = -0.0012, 0.0052
GROOVE_HALF_W = 0.00095
GROOVE_DEPTH_WELL = 0.00185
GROOVE_DEPTH_END = 0.00025


def groove_depth(x_rel):
    """Depth of the groove floor below the anvil face at anvil-relative x (metres)."""
    s = (x_rel + 0.0006) / 0.0056
    s = 0.0 if s < 0.0 else (1.0 if s > 1.0 else s)
    return GROOVE_DEPTH_END + (GROOVE_DEPTH_WELL - GROOVE_DEPTH_END) * (1.0 - s * s * (3.0 - 2.0 * s))


def groove_floor_z(x_rel):
    """World z of the groove floor surface at anvil-relative x (for anvil at rest)."""
    return ANVIL_TOP - groove_depth(x_rel)


def groove_wire_z(x_rel):
    """World z of a wire centreline resting on the groove floor."""
    return groove_floor_z(x_rel) + WIRE_R

HINGE_X, HINGE_Z = -0.064, 0.039
STAPLE_X = 0.050            # x where the staple lands (also anvil centre)
ARM_DX = STAPLE_X - HINGE_X            # 0.114
BLADE_REST_Z = 0.0308
ARM_DZ = BLADE_REST_Z - HINGE_Z        # -0.0082

ANVIL_X = STAPLE_X
ANVIL_TOP = 0.0206          # anvil face sits 0.2 mm proud of the base top
BASE_TOP = 0.0204
SHEET_T = 0.00012
SHEET_Z = (0.02047, 0.02059, 0.02071, 0.02083)  # paper stack rests on the base top
PAPER_TOP = 0.02089
CROWN_REST_Z = BLADE_REST_Z - WIRE_R           # 0.03060
CROWN_FINAL_Z = PAPER_TOP + WIRE_R             # 0.02158


def blade_bottom_z(theta):
    """World z of the blade bottom edge when the arm pivot is rotated by theta (press > 0)."""
    return HINGE_Z - ARM_DX * math.sin(theta) + ARM_DZ * math.cos(theta)


def blade_bottom_x(theta):
    return HINGE_X + ARM_DX * math.cos(theta) - ARM_DZ * math.sin(theta)


def _solve_theta(target_z):
    lo, hi = 0.0, 0.35
    for _ in range(60):
        mid = (lo + hi) / 2
        if blade_bottom_z(mid) > target_z:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


THETA_MAX = _solve_theta(CROWN_FINAL_Z + WIRE_R)       # blade bottom at crown final


def _contact_theta():
    """Arm angle where the straight leg tips touch the groove floor under the landing point."""
    th = 0.05
    for _ in range(40):
        xoff = blade_bottom_x(th) - ANVIL_X
        th = _solve_theta(groove_wire_z(xoff) + LEG_LEN + WIRE_R)
    return th


THETA_CONTACT = _contact_theta()
CROWN_CONTACT_Z = blade_bottom_z(THETA_CONTACT) - WIRE_R  # crown centre z when tips land
CURL_TRAVEL = THETA_MAX - THETA_CONTACT
TOTAL_DROP = blade_bottom_z(0.0) - blade_bottom_z(THETA_MAX)

# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def lerp(a, b, s):
    return a + (b - a) * s


def vlerp(a, b, s):
    return tuple(a[i] + (b[i] - a[i]) * s for i in range(len(a)))


def smoothstep(a, b, x):
    if b <= a:
        return 1.0 if x >= b else 0.0
    t = clamp((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def smootherstep(a, b, x):
    if b <= a:
        return 1.0 if x >= b else 0.0
    t = clamp((x - a) / (b - a))
    return t * t * t * (t * (6 * t - 15) + 10)


def ease_in_out(a, b, x):
    return smootherstep(a, b, x)


def ease_out(a, b, x):
    t = clamp((x - a) / (b - a))
    return 1 - (1 - t) ** 3


def ease_in(a, b, x):
    t = clamp((x - a) / (b - a))
    return t ** 3


def bump(a, b, c, d, x):
    """0 before a, rises to 1 at b, holds to c, falls to 0 at d."""
    return smoothstep(a, b, x) * (1 - smoothstep(c, d, x))


def press_theta_from_p(p):
    return clamp(p) * THETA_MAX


def curl_from_theta(theta):
    return clamp((theta - THETA_CONTACT) / CURL_TRAVEL)


# ---------------------------------------------------------------------------
# Scene registry
# ---------------------------------------------------------------------------
S = {
    "objs": {},       # name -> object
    "mats": {},       # name -> material
    "scene": None,
    "camera": None,
    "shots": None,
}

# Sub-shot cut list: (first frame inclusive, end frame exclusive, shot name)
CUTS = [
    (0, 108, "0A"),
    (108, 207, "0B"),
    (207, 282, "1A"),
    (282, 363, "1B"),
    (363, 450, "2A"),
    (450, 540, "2B"),
    (540, 624, "3A"),
    (624, 726, "3B"),
    (726, 825, "4A"),
    (825, 933, "4B"),
    (933, 1026, "5A"),
    (1026, 1131, "5B"),
    (1131, 1230, "6A"),
    (1230, 1350, "6B"),
]


def shot_at(frame):
    f = int(frame)
    for f0, f1, name in CUTS:
        if f0 <= f < f1:
            return name, f0, f1
    return CUTS[-1][2], CUTS[-1][0], CUTS[-1][1]


def obj(name):
    return S["objs"][name]


def collection_of(*objs):
    return list(objs)
