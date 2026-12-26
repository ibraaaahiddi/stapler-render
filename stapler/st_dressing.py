"""Desk, paper sheets, lift sheet, small props (coin, pin, notebook, sheet stack) and dust motes."""
import math
import random

import bpy
from mathutils import Vector

from st_common import S, SHEET_T, SHEET_Z, TEX

PAPER_L = 0.200
PAPER_W = 0.135
PAPER_ORIGIN = (-0.098, -0.092)


def make_sheet(name, length, width, loc, yaw, z_wave=0.00011, seed=0.0, nx=28, ny=20, mat=None):
    rnd = random.Random(int(seed * 1000))
    ph1, ph2 = rnd.uniform(0, 6.28), rnd.uniform(0, 6.28)
    verts, uvs, faces = [], [], []
    for iy in range(ny + 1):
        v = iy / ny
        for ix in range(nx + 1):
            u = ix / nx
            x = u * length
            y = v * width
            # gentle paper ripple + slight corner lift
            z = z_wave * (math.sin(x * 38.0 + ph1) * math.cos(y * 44.0 + ph2)
                          + 0.55 * math.sin(x * 95.0 + ph2) * math.sin(y * 70.0 + ph1))
            z += 0.00025 * max(0.0, math.sin((u - 0.5) * 2.4) * (v - 0.5) * 2.0) * (0.4 + 0.6 * rnd.random())
            verts.append((x, y, z))
            uvs.append((u, v))
    for iy in range(ny):
        for ix in range(nx):
            a = iy * (nx + 1) + ix
            faces.append((a, a + 1, a + nx + 2, a + nx + 1))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    uvl = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index
            uvl.data[li].uv = uvs[vi]
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = (loc[0], loc[1], loc[2])
    ob.rotation_euler = (0.0, 0.0, yaw)
    if mat is not None:
        me.materials.append(mat)
    for p in me.polygons:
        p.use_smooth = True
    sol = ob.modifiers.new("thin", "SOLIDIFY")
    sol.thickness = 0.00012
    sol.offset = 0.0
    S["objs"][name] = ob
    return ob


def build_dressing():
    M = S["mats"]
    g = S["groups"]

    # ---- desk: big walnut plane with UVs ----------------------------------
    bpy.ops.mesh.primitive_plane_add(size=3.2, location=(0.0, 0.0, 0.0))
    desk = bpy.context.object
    desk.name = "desk"
    desk.data.materials.append(M["wood"])
    S["objs"]["desk"] = desk
    g["desk"] = [desk]

    # ---- paper sheets under the stapler (printed) -------------------------
    sheet_specs = [
        ((-0.0972, -0.0912), 0.004, SHEET_Z[0], 0.30),
        ((-0.0978, -0.0924), -0.006, SHEET_Z[1], 1.10),
        ((-0.0984, -0.0917), 0.003, SHEET_Z[2], 2.00),
        ((-0.0980, -0.0920), -0.008, SHEET_Z[3], 2.90),
    ]
    sheets = []
    for i, (loc, yaw, z, seed) in enumerate(sheet_specs):
        ob = make_sheet("sheet%d" % i, PAPER_L, PAPER_W, (loc[0], loc[1], z), yaw,
                        z_wave=0.00007 if i < 3 else 0.00010, seed=seed, mat=M["paper"])
        sheets.append(ob)
    g["paper_low"] = sheets[:3]
    g["paper_top"] = [sheets[3]]

    lift = make_sheet("lift_sheet", PAPER_L, PAPER_W, (PAPER_ORIGIN[0], PAPER_ORIGIN[1], SHEET_Z[3]), -0.008,
                      z_wave=0.00010, seed=2.90, mat=M["paper"])
    g["lift"] = [lift]
    S["lift0"] = {"loc": Vector((PAPER_ORIGIN[0], PAPER_ORIGIN[1], SHEET_Z[3])), "rot": Vector((-0.008, 0.0, 0.0))}

    # ---- props -------------------------------------------------------------
    props = []
    # brass coin
    bpy.ops.mesh.primitive_cylinder_add(vertices=72, radius=0.0115, depth=0.0018,
                                        location=(0.088, -0.079, 0.0009), rotation=(0.0, 0.0, 0.35))
    coin = bpy.context.object
    coin.name = "coin"
    coin.data.materials.append(M["coin"])
    bv = coin.modifiers.new("bevel", "BEVEL")
    bv.width = 0.00028
    bv.segments = 3
    bv.limit_method = "ANGLE"
    bv.angle_limit = math.radians(50)
    try:
        bv.harden_normals = True
    except Exception:  # noqa: BLE001
        pass
    for p in coin.data.polygons:
        p.use_smooth = len(p.vertices) == 4
    # raised inner ring on the coin face
    bpy.ops.mesh.primitive_torus_add(major_radius=0.0075, minor_radius=0.00045, major_segments=64,
                                     minor_segments=10, location=(0.088, -0.079, 0.00185))
    ring = bpy.context.object
    ring.name = "coin_ring"
    ring.data.materials.append(M["coin"])
    for p in ring.data.polygons:
        p.use_smooth = True
    props += [coin, ring]
    S["objs"]["coin"] = coin
    S["objs"]["coin_ring"] = ring

    # dressmaker's pin (easter egg): ball head + needle
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.0015, location=(0.0685, -0.094, 0.0015))
    phead = bpy.context.object
    phead.name = "pin_head"
    phead.data.materials.append(M["blade"])
    for p in phead.data.polygons:
        p.use_smooth = True
    ang = math.radians(28)
    pdir = Vector((math.cos(ang), math.sin(ang), 0.0))
    pcenter = Vector((0.0685, -0.094, 0.0015)) + pdir * 0.012
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.00032, depth=0.024, location=pcenter,
                                        rotation=(0.0, math.pi / 2, ang))
    pneedle = bpy.context.object
    pneedle.name = "pin_needle"
    pneedle.data.materials.append(M["blade"])
    for p in pneedle.data.polygons:
        p.use_smooth = True
    props += [phead, pneedle]
    S["objs"]["pin_head"] = phead
    S["objs"]["pin_needle"] = pneedle

    # closed notebook in the background (out of focus)
    from st_geometry import box
    nb = box("notebook", (0.115, 0.158, 0.013), (-0.175, -0.070, 0.0065), M["notebook"],
             bevel=0.004, seg=4, rot=(0.0, 0.0, math.radians(14)))
    nb_pages = box("notebook_pages", (0.109, 0.152, 0.0075), (-0.175, -0.070, 0.0090), M["paper"],
                   bevel=0.001, seg=2, rot=(0.0, 0.0, math.radians(14)))
    props += [nb, nb_pages]

    # neat stack of printed sheets beside the notebook (6B hero dressing)
    stack = []
    for i in range(5):
        s = make_sheet("prop_sheet%d" % i, 0.128, 0.086,
                       (-0.128 + 0.0012 * (i % 2), 0.030 + 0.0010 * ((i + 1) % 2), 0.0004 + i * 0.00017),
                       math.radians(16 + (i - 2) * 0.7), z_wave=0.00008, seed=4.0 + i, nx=14, ny=10, mat=M["paper"])
        stack.append(s)
    props += stack
    g["deskprops"] = props

    # ---- dust motes (6B hero only) ----------------------------------------
    motes = []
    rnd = random.Random(11)
    for i in range(22):
        r = rnd.uniform(0.00028, 0.00062)
        pos = Vector((rnd.uniform(0.005, 0.125), rnd.uniform(-0.115, 0.03), rnd.uniform(0.035, 0.14)))
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=r, location=pos)
        ob = bpy.context.object
        ob.name = "mote%02d" % i
        ob.data.materials.append(M["mote"])
        for p in ob.data.polygons:
            p.use_smooth = True
        motes.append({"obj": ob, "base": pos.copy(), "r": r, "ph": rnd.uniform(0, 6.28), "sp": rnd.uniform(0.5, 1.3)})
    S["motes"] = motes
    g["motes"] = [m["obj"] for m in motes]
    print("dressing built: groups", {k: len(v) for k, v in g.items()})
