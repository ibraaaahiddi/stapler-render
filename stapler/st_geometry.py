"""Hero staples, base, top arm, anvil disc with machined grooves, and the wire staple mesh."""
import math

import bmesh
import bpy
from mathutils import Matrix, Vector

from st_common import (
    ARM_DX,
    ANVIL_TOP,
    ANVIL_X,
    BASE_TOP,
    CROWN_FINAL_Z,
    CROWN_HALF,
    CURL_TRAVEL,
    GROOVE_DROP,
    GROOVE_HALF_W,
    HINGE_X,
    HINGE_Z,
    LEG_LEN,
    S,
    SHEET_T,
    SHEET_Z,
    STAPLE_X,
    THETA_CONTACT,
    THETA_MAX,
    WIRE_R,
    blade_bottom_x,
    blade_bottom_z,
    clamp,
    groove_depth,
    groove_wire_z,
    obj,
)


def link(ob):
    bpy.context.scene.collection.objects.link(ob)
    return ob


def mesh_obj(name, verts, faces, mat=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    link(ob)
    if mat is not None:
        me.materials.append(mat)
    S["objs"][name] = ob
    return ob


def add_bevel(ob, width, seg=3, angle=40.0, smooth=True, weighted=True):
    if width > 0:
        bv = ob.modifiers.new("bevel", "BEVEL")
        bv.width = width
        bv.segments = seg
        bv.limit_method = "ANGLE"
        bv.angle_limit = math.radians(angle)
        try:
            bv.harden_normals = True
        except Exception:  # noqa: BLE001
            pass
    if smooth:
        for p in ob.data.polygons:
            p.use_smooth = True
        if weighted:
            wn = ob.modifiers.new("wn", "WEIGHTED_NORMAL")
            wn.keep_sharp = True
            wn.weight = 50
    return ob


def box(name, size, loc, mat, bevel=0.0, seg=3, rot=(0, 0, 0), smooth=True, weighted=True, angle=40.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    ob = bpy.context.object
    ob.name = name
    ob.data.name = name
    ob.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    ob.data.materials.append(mat)
    add_bevel(ob, bevel, seg, angle=angle, smooth=smooth, weighted=weighted)
    S["objs"][name] = ob
    return ob


def cylinder(name, radius, depth, loc, mat, rot=(0, 0, 0), vertices=64, bevel=0.0, seg=2, smooth_side=True):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=loc, rotation=rot)
    ob = bpy.context.object
    ob.name = name
    ob.data.name = name
    ob.data.materials.append(mat)
    if bevel > 0:
        bv = ob.modifiers.new("bevel", "BEVEL")
        bv.width = bevel
        bv.segments = seg
        bv.limit_method = "ANGLE"
        bv.angle_limit = math.radians(50)
        try:
            bv.harden_normals = True
        except Exception:  # noqa: BLE001
            pass
    for p in ob.data.polygons:
        p.use_smooth = smooth_side and len(p.vertices) == 4
    if smooth_side and bevel > 0:
        wn = ob.modifiers.new("wn", "WEIGHTED_NORMAL")
        wn.keep_sharp = True
    S["objs"][name] = ob
    return ob


def extrude_xz(name, pts, y0, y1, mat):
    n = len(pts)
    verts = [(x, y0, z) for x, z in pts] + [(x, y1, z) for x, z in pts]
    faces = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j, n + i))
    return mesh_obj(name, verts, faces, mat)


def parent_keep(ob, parent):
    bpy.context.view_layer.update()
    mw = ob.matrix_world.copy()
    ob.parent = parent
    ob.matrix_world = mw


def arc_pts(cx, cz, r, a0, a1, n):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cz + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


# ---------------------------------------------------------------------------
def build_stapler():
    M = S["mats"]
    # pivot empty at the hinge
    pivot = bpy.data.objects.new("pivot", None)
    pivot.location = (HINGE_X, 0.0, HINGE_Z)
    pivot.empty_display_size = 0.01
    link(pivot)
    S["objs"]["pivot"] = pivot

    # ---- top arm: pressed steel/chrome, raised hinge at z = 0.039 ----------
    arc = arc_pts(-0.062, 0.039, 0.0115, -110, 110, 20)
    top = [(-0.052, 0.0497), (-0.035, 0.0490), (-0.010, 0.0472), (0.020, 0.0452),
           (0.045, 0.0434), (0.068, 0.0420), (0.0725, 0.0412), (0.0748, 0.0390),
           (0.0748, 0.0365)]
    under = [(0.0715, 0.0348), (0.060, 0.0350), (0.045, 0.0354), (0.020, 0.0348),
             (-0.010, 0.0330), (-0.040, 0.0300), (-0.060, 0.0275)]
    arm_pts = arc + top + under
    arm = extrude_xz("arm_body", arm_pts, -0.0184, 0.0184, M["chrome"])
    add_bevel(arm, 0.0030, 4, angle=40.0)
    parent_keep(arm, pivot)

    # nose / magazine front block (bright steel), hangs under the arm front
    nose = box("arm_nose", (0.0170, 0.0170, 0.0060), (0.0500, 0.0, 0.0336), M["steel"], bevel=0.0009, seg=3)
    parent_keep(nose, pivot)

    # driver blade plate: thin, protrudes 0.5 mm below the nose at rest
    blade = box("driver_blade", (0.0014, 0.0128, 0.0070), (0.0500, 0.0, 0.0343), M["blade"], bevel=0.00018, seg=2)
    parent_keep(blade, pivot)

    # magazine rail tucked under the arm (tapered steel channel filling the open gap)
    rail_pts = [(-0.042, 0.0302), (0.044, 0.0330), (0.044, 0.0350), (-0.042, 0.0322)]
    rail = extrude_xz("arm_rail", rail_pts, -0.0082, 0.0082, M["steel"])
    add_bevel(rail, 0.0008, 2, angle=40.0)
    parent_keep(rail, pivot)
    slot = box("arm_rail_slot", (0.082, 0.0075, 0.0009), (0.001, 0.0, 0.0288), M["seat"], bevel=0.0002, seg=2)
    parent_keep(slot, pivot)

    # small side screws on the arm (visual detail, catch speculars)
    for sy in (-0.0186, 0.0186):
        sc = cylinder("arm_screw_%s" % ("L" if sy < 0 else "R"), 0.0022, 0.0012,
                      (0.020, sy, 0.0393), M["steel"], rot=(math.pi / 2, 0, 0), vertices=24, bevel=0.0002)
        parent_keep(sc, pivot)

    # ---- base ---------------------------------------------------------------
    rubber = box("rubber_foot", (0.142, 0.0372, 0.0034), (0.000, 0.0, 0.0017), M["rubber"], bevel=0.0012, seg=3)
    base_pts = [
        (-0.0700, 0.0028), (0.0570, 0.0028), (0.0710, 0.0038), (0.0748, 0.0068),
        (0.0752, 0.0135), (0.0734, 0.0174), (0.0690, 0.0198), (0.0600, 0.0204),
        (0.0150, 0.0204), (-0.0550, 0.0204), (-0.0650, 0.0198), (-0.0728, 0.0178),
        (-0.0752, 0.0130), (-0.0746, 0.0062), (-0.0720, 0.0036),
    ]
    base = extrude_xz("base_body", base_pts, -0.0190, 0.0190, M["base_dark"])
    add_bevel(base, 0.0026, 4, angle=38.0)
    for sy in (-0.0191, 0.0191):
        box("base_trim_%s" % ("L" if sy < 0 else "R"), (0.100, 0.0008, 0.0032),
            (-0.005, sy, 0.0118), M["rubber"], bevel=0.0003, seg=2)

    # hinge lugs + pin
    for sy in (-0.0136, 0.0136):
        box("hinge_lug_%s" % ("L" if sy < 0 else "R"), (0.0130, 0.0066, 0.0215),
            (-0.0652, sy, 0.0300), M["base_dark"], bevel=0.0028, seg=4)
    cylinder("hinge_pin", 0.0032, 0.0470, (HINGE_X, 0.0, HINGE_Z), M["steel"],
             rot=(math.pi / 2, 0, 0), vertices=48)
    for sy in (-0.0216, 0.0216):
        cylinder("hinge_cap_%s" % ("L" if sy < 0 else "R"), 0.0046, 0.0034, (HINGE_X, sy, HINGE_Z), M["blade"],
                 rot=(math.pi / 2, 0, 0), vertices=40, bevel=0.0004, seg=2)

    # dark seat ring under the anvil disc + raised steel bezel that stays put when it turns
    cylinder("anvil_seat", 0.0108, 0.0012, (ANVIL_X, 0.0, 0.01988), M["seat"], vertices=96)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.0117, minor_radius=0.00042, major_segments=96,
                                     minor_segments=12, location=(ANVIL_X, 0.0, 0.02012))
    bezel = bpy.context.object
    bezel.name = "anvil_bezel"
    bezel.data.name = "anvil_bezel"
    bezel.data.materials.append(M["steel"])
    for p in bezel.data.polygons:
        p.use_smooth = True
    S["objs"]["anvil_bezel"] = bezel

    # ---- anvil disc with two machined grooves ------------------------------
    anvil_empty = bpy.data.objects.new("anvil_empty", None)
    anvil_empty.location = (ANVIL_X, 0.0, ANVIL_TOP)
    anvil_empty.empty_display_size = 0.01
    link(anvil_empty)
    S["objs"]["anvil_empty"] = anvil_empty

    bpy.ops.mesh.primitive_cylinder_add(vertices=128, radius=0.0098, depth=0.0020, location=(0, 0, -0.0010))
    anvil = bpy.context.object
    anvil.name = "anvil_disc"
    anvil.data.name = "anvil_disc"
    anvil.data.materials.append(M["anvil_steel"])
    anvil.data.materials.append(M["groove"])
    S["objs"]["anvil_disc"] = anvil
    bpy.context.view_layer.update()

    cutters = []
    for side in (-1, 1):
        cutters.append(_make_groove_cutter("groove_cut_%s" % ("L" if side < 0 else "R"), side * CROWN_HALF, M["groove"]))
    for c in cutters:
        mod = anvil.modifiers.new("cut_" + c.name, "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.solver = "EXACT"
        mod.object = c
        try:
            mod.material_mode = "TRANSFER"
        except Exception as e:  # noqa: BLE001
            print("material_mode warn", e)
        bpy.context.view_layer.objects.active = anvil
        for o in bpy.context.selected_objects:
            o.select_set(False)
        anvil.select_set(True)
        bpy.ops.object.modifier_apply(modifier=mod.name)
    for c in cutters:
        S["objs"].pop(c.name, None)
        bpy.data.objects.remove(c, do_unlink=True)
    add_bevel(anvil, 0.00016, 2, angle=55.0, smooth=True, weighted=True)
    # The disc is modelled around its own origin; parent it to the rotating anvil_empty
    # WITHOUT preserving the world matrix (it was built at the origin).  Local
    # (0, 0, -0.001) puts the disc centre 1 mm below ANVIL_TOP: top face at ANVIL_TOP.
    anvil.parent = anvil_empty
    anvil.matrix_parent_inverse = Matrix.Identity(4)
    anvil.location = (0.0, 0.0, -0.0010)
    print("anvil polys:", len(anvil.data.polygons), "mats:", [m.name for m in anvil.data.materials])

    # groups
    S["groups"] = {
        "arm": [pivot, arm, nose, blade, rail, slot] + [o for o in S["objs"].values() if o.name.startswith("arm_screw")],
        "base": [rubber, base, S["objs"]["hinge_pin"], S["objs"]["anvil_seat"], bezel]
        + [o for o in S["objs"].values() if o.name.startswith(("base_trim", "hinge_lug", "hinge_cap"))],
        "anvil": [anvil_empty, anvil],
    }


def _make_groove_cutter(name, y_center, mat):
    """Slot cutter matching groove_depth(): deep concave well near x_rel=0, rising ramp to +x."""
    x0, x1, n = -0.0012, 0.0052, 28
    half_w = GROOVE_HALF_W
    top = 0.0012
    verts, faces = [], []
    for i in range(n + 1):
        xr = x0 + (x1 - x0) * i / n
        zb = -groove_depth(xr)
        for (yy, zz) in ((y_center - half_w, zb), (y_center + half_w, zb),
                         (y_center + half_w, top), (y_center - half_w, top)):
            verts.append((xr, yy, zz))
    for i in range(n):
        a = i * 4
        b = (i + 1) * 4
        for k in range(4):
            k2 = (k + 1) % 4
            faces.append((a + k, a + k2, b + k2, b + k))
    faces.append((0, 3, 2, 1))
    e = n * 4
    faces.append((e, e + 1, e + 2, e + 3))
    ob = mesh_obj(name, verts, faces, mat)
    ob.hide_render = True
    return ob


# ---------------------------------------------------------------------------
# Wire staple mesh (deformable legs, one tube mesh)
# ---------------------------------------------------------------------------
WIRE_NS = 16
WIRE_SIDES = 10
_CURL_STEPS = 40
_CURL_TABLE = {}


def _curl_table(direction):
    """Precompute pushed-wire leg shapes for curl fraction u = 0..1.

    The wire leg is an inextensible chain of LEG_LEN pushed into the clincher groove:
    the crown is driven down, the tip rests on the groove floor and slides up the ramp,
    nodes stay above the floor and under the paper underside.  direction +1 curls inward
    (+X), -1 curls outward (-X, anvil turned 180 deg).  Returns [(u, [(x_local, z_rel)])].
    """
    if direction in _CURL_TABLE:
        return _CURL_TABLE[direction]
    d = 1.0 if direction >= 0 else -1.0
    N = WIRE_NS
    ds = LEG_LEN / N
    ceil_z = SHEET_Z[0] - 0.5 * SHEET_T + 0.00035 - WIRE_R  # paper underside (slight emboss) minus wire radius
    P = None
    table = []
    for k in range(_CURL_STEPS + 1):
        u = k / _CURL_STEPS
        th = THETA_CONTACT + CURL_TRAVEL * u
        zc = blade_bottom_z(th) - WIRE_R
        xo_m = d * (blade_bottom_x(th) - ANVIL_X)
        if P is None:
            P = [[0.0, zc - i * ds] for i in range(N + 1)]
        P[0][0] = 0.0
        P[0][1] = zc
        for it in range(700):
            for i in range(1, N):
                ax = 0.5 * (P[i - 1][0] + P[i + 1][0])
                az = 0.5 * (P[i - 1][1] + P[i + 1][1])
                P[i][0] += 0.25 * (ax - P[i][0])
                P[i][1] += 0.25 * (az - P[i][1])
            for i in range(1, N):
                x, z = P[i]
                fz = groove_wire_z(xo_m + x)
                if z < fz:
                    z = fz
                if xo_m + x > 0.0008 and z > ceil_z:
                    z = ceil_z
                P[i][0] = x
                P[i][1] = z
            if P[N][0] < xo_m:
                P[N][0] = xo_m
            P[N][1] = groove_wire_z(xo_m + P[N][0])
            for i in range(1, N + 1):
                dx = P[i][0] - P[i - 1][0]
                dz = P[i][1] - P[i - 1][1]
                l = math.hypot(dx, dz) or 1e-12
                P[i][0] = P[i - 1][0] + dx * ds / l
                P[i][1] = P[i - 1][1] + dz * ds / l
            for i in range(N - 1, 0, -1):
                dx = P[i][0] - P[i + 1][0]
                dz = P[i][1] - P[i + 1][1]
                l = math.hypot(dx, dz) or 1e-12
                P[i][0] = P[i + 1][0] + dx * ds / l
                P[i][1] = P[i + 1][1] + dz * ds / l
            if it % 10 == 9:
                P[N][1] = groove_wire_z(xo_m + P[N][0])
        table.append((u, [(d * p[0], p[1] - zc) for p in P]))
    _CURL_TABLE[direction] = table
    return table


def _leg_nodes(u, direction):
    """Interpolated leg nodes (local x, z relative to the crown) for curl u in [0, 1]."""
    tab = _curl_table(direction)
    u = clamp(u)
    f = u * _CURL_STEPS
    i0 = int(min(_CURL_STEPS - 1, math.floor(f)))
    s = f - i0
    a = tab[i0][1]
    b = tab[i0 + 1][1]
    return [(a[i][0] + (b[i][0] - a[i][0]) * s, a[i][1] + (b[i][1] - a[i][1]) * s) for i in range(len(a))]


def build_wire():
    M = S["mats"]
    NS = WIRE_NS
    SIDES = WIRE_SIDES
    verts, faces = [], []
    meta = {"legs": {}, "tips": {}, "tops": {}}

    # crown tube: two rings along Y at y = -h .. +h
    c_idx = {}
    for j, yy in enumerate((-CROWN_HALF, CROWN_HALF)):
        for k in range(SIDES):
            a = 2 * math.pi * k / SIDES
            verts.append((WIRE_R * math.cos(a), yy, WIRE_R * math.sin(a)))
            c_idx[(j, k)] = len(verts) - 1
    for k in range(SIDES):
        k2 = (k + 1) % SIDES
        faces.append((c_idx[(0, k)], c_idx[(0, k2)], c_idx[(1, k2)], c_idx[(1, k)]))
    # crown end caps
    for j in (0, 1):
        ci = len(verts)
        verts.append((0.0, (-CROWN_HALF, CROWN_HALF)[j], 0.0))
        for k in range(SIDES):
            k2 = (k + 1) % SIDES
            faces.append((ci, c_idx[(j, k)], c_idx[(j, k2)]) if j == 0 else (ci, c_idx[(j, k2)], c_idx[(j, k)]))

    # legs
    for side_sign, tag in ((-1, "L"), (1, "R")):
        idx = {}
        for s_i in range(NS + 1):
            for k in range(SIDES):
                verts.append((0.0, side_sign * CROWN_HALF, 0.0))
                idx[(s_i, k)] = len(verts) - 1
        for s_i in range(NS):
            for k in range(SIDES):
                k2 = (k + 1) % SIDES
                faces.append((idx[(s_i, k)], idx[(s_i, k2)], idx[(s_i + 1, k2)], idx[(s_i + 1, k)]))
        tip_i = len(verts)
        verts.append((0.0, side_sign * CROWN_HALF, 0.0))
        top_i = len(verts)
        verts.append((0.0, side_sign * CROWN_HALF, 0.0))
        for k in range(SIDES):
            k2 = (k + 1) % SIDES
            faces.append((tip_i, idx[(NS, k2)], idx[(NS, k)]))
            faces.append((top_i, idx[(0, k)], idx[(0, k2)]))
        meta["legs"][tag] = idx
        meta["tips"][tag] = tip_i
        meta["tops"][tag] = top_i
    meta["NS"] = NS
    meta["SIDES"] = SIDES
    ob = mesh_obj("hero_wire", verts, faces, M["blade"])
    for p in ob.data.polygons:
        p.use_smooth = True
    S["objs"]["hero_wire"] = ob
    S["wire"] = meta
    S["groups"]["wire"] = [ob]
    update_wire(0.0, 0.0)


def _set_leg(me, meta, side_sign, tag, u, crown_z):
    direction = 1.0
    if u < 0:
        direction = -1.0
        u = -u
    nodes = _leg_nodes(u, direction)
    NS, SIDES = meta["NS"], meta["SIDES"]
    idx = meta["legs"][tag]
    for i in range(NS + 1):
        if i == 0:
            tx, tz = nodes[1][0] - nodes[0][0], nodes[1][1] - nodes[0][1]
        elif i == NS:
            tx, tz = nodes[NS][0] - nodes[NS - 1][0], nodes[NS][1] - nodes[NS - 1][1]
        else:
            tx, tz = nodes[i + 1][0] - nodes[i - 1][0], nodes[i + 1][1] - nodes[i - 1][1]
        l = math.hypot(tx, tz) or 1e-12
        tx /= l
        tz /= l
        cx, cz = nodes[i]
        for k in range(SIDES):
            a = 2 * math.pi * k / SIDES
            me.vertices[idx[(i, k)]].co = (cx + WIRE_R * math.sin(a) * (-tz),
                                           side_sign * CROWN_HALF + WIRE_R * math.cos(a),
                                           cz + WIRE_R * math.sin(a) * tx)
    me.vertices[meta["tips"][tag]].co = (nodes[NS][0], side_sign * CROWN_HALF, nodes[NS][1])
    me.vertices[meta["tops"][tag]].co = (nodes[0][0], side_sign * CROWN_HALF, nodes[0][1])


def update_wire(u_in, u_out, crown_z=None):
    """u > 0 curls inward (+X), u < 0 curls outward (-X); |u| = curl fraction 0..1."""
    ob = S["objs"]["hero_wire"]
    meta = S["wire"]
    cz = CROWN_FINAL_Z if crown_z is None else crown_z
    _set_leg(ob.data, meta, -1, "L", u_in, cz)
    _set_leg(ob.data, meta, 1, "R", u_out, cz)
    ob.data.update()
