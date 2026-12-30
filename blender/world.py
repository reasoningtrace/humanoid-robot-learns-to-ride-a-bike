"""Reusable world for Blender (EEVEE): materials, shapes, instances, Dutch polder landscape, light, camera and render settings.
Usage: import world as W; W.start(haze_distance=900); from world import *; then landscape(), lighting(), camera(), render_settings()."""

import bpy, os, math, time, numpy as np
from mathutils import Matrix, Vector, Quaternion

pi = math.pi
M = {}
MN = []
sc = col = None
rs = np.random.RandomState(4)


def start(haze_distance=900):
    """Empty scene plus all materials. haze_distance = distance in meters at which the landscape fades into the sky."""
    global sc, col
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    col = sc.collection
    materials(haze_distance)


HZ = (0.70, 0.80, 0.89)


def mat(
    n, c, ro=0.5, me=0.0, coat=0.0, haze=0, bump=0, bs=60, c2=None, cs=3.0, trans=0.0, em=None, wave=False
):
    m = bpy.data.materials.new(n)
    m.use_nodes = True
    t = m.node_tree
    N = t.nodes
    L = t.links
    b = N["Principled BSDF"]
    o = N["Material Output"]
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Roughness"].default_value = ro
    b.inputs["Metallic"].default_value = me
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = 0.06
    if em:
        b.inputs["Emission Color"].default_value = (*em, 1)
        b.inputs["Emission Strength"].default_value = 3
    g = N.new("ShaderNodeNewGeometry")
    if c2:
        x = N.new("ShaderNodeTexNoise")
        x.inputs["Scale"].default_value = cs
        x.inputs["Detail"].default_value = 5
        L.new(g.outputs["Position"], x.inputs["Vector"])
        r = N.new("ShaderNodeValToRGB")
        r.color_ramp.elements[0].position = 0.36
        r.color_ramp.elements[1].position = 0.64
        r.color_ramp.elements[0].color = (*c, 1)
        r.color_ramp.elements[1].color = (*c2, 1)
        L.new(x.outputs["Fac"], r.inputs["Fac"])
        L.new(r.outputs["Color"], b.inputs["Base Color"])
    if bump:
        x = N.new("ShaderNodeTexNoise")
        x.inputs["Scale"].default_value = bs
        x.inputs["Detail"].default_value = 3
        if wave:
            mp = N.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (0.5, 1.6, 1)
            L.new(g.outputs["Position"], mp.inputs["Vector"])
            L.new(mp.outputs[0], x.inputs["Vector"])
        else:
            L.new(g.outputs["Position"], x.inputs["Vector"])
        u = N.new("ShaderNodeBump")
        u.inputs["Strength"].default_value = bump
        u.inputs["Distance"].default_value = 0.02
        L.new(x.outputs["Fac"], u.inputs["Height"])
        L.new(u.outputs[0], b.inputs["Normal"])
    out = b.outputs[0]
    if trans:
        tr = N.new("ShaderNodeBsdfTranslucent")
        tr.inputs[0].default_value = (*[min(1, k * 1.7) for k in (c2 or c)], 1)
        mx = N.new("ShaderNodeMixShader")
        mx.inputs[0].default_value = trans
        L.new(out, mx.inputs[1])
        L.new(tr.outputs[0], mx.inputs[2])
        out = mx.outputs[0]
    if haze:
        cd = N.new("ShaderNodeCameraData")
        d = N.new("ShaderNodeMath")
        d.operation = "DIVIDE"
        d.inputs[1].default_value = -haze
        L.new(cd.outputs["View Distance"], d.inputs[0])
        e = N.new("ShaderNodeMath")
        e.operation = "EXPONENT"
        L.new(d.outputs[0], e.inputs[0])
        f = N.new("ShaderNodeMath")
        f.operation = "SUBTRACT"
        f.inputs[0].default_value = 1
        L.new(e.outputs[0], f.inputs[1])
        q = N.new("ShaderNodeEmission")
        q.inputs[0].default_value = (*HZ, 1)
        mx = N.new("ShaderNodeMixShader")
        L.new(f.outputs[0], mx.inputs[0])
        L.new(out, mx.inputs[1])
        L.new(q.outputs[0], mx.inputs[2])
        out = mx.outputs[0]
    L.new(out, o.inputs["Surface"])
    return m


def materials(H):
    M.update(
        white=mat("white", (0.80, 0.81, 0.80), 0.32, coat=0.5),
        grey=mat("grey", (0.045, 0.05, 0.058), 0.42),
        seam=mat("seam", (0.012, 0.012, 0.014), 0.6),
        visor=mat("visor", (0.004, 0.004, 0.006), 0.05, coat=1),
        blue=mat("blue", (0.05, 0.12, 0.8), 0.3, em=(0.05, 0.14, 1.0)),
        paint=mat("paint", (0.008, 0.009, 0.010), 0.22, coat=1),
        chrome=mat("chrome", (0.75, 0.76, 0.78), 0.16, 1.0),
        rubber=mat("rubber", (0.018, 0.018, 0.018), 0.75),
        leather=mat("leather", (0.23, 0.085, 0.032), 0.42, coat=0.2),
        cloth=mat("cloth", (0.012, 0.012, 0.014), 0.5),
        lamp=mat("lamp", (0.95, 0.93, 0.85), 0.1, coat=1, em=(0.5, 0.46, 0.36)),
        red=mat("red", (0.5, 0.01, 0.01), 0.2, coat=1),
        grass=mat("grass", (0.055, 0.105, 0.018), 0.9, haze=H, c2=(0.105, 0.155, 0.032), cs=0.35),
        blade=mat("blade", (0.075, 0.15, 0.018), 0.55, haze=H, c2=(0.17, 0.23, 0.045), cs=0.6, trans=0.45),
        path=mat("path", (0.215, 0.050, 0.032), 0.85, haze=H, c2=(0.27, 0.072, 0.047), cs=2.2, bump=0.5, bs=90),
        strip=mat("strip", (0.60, 0.57, 0.50), 0.8, haze=H, c2=(0.46, 0.44, 0.39), cs=6, bump=0.3),
        water=mat("water", (0.03, 0.055, 0.06), 0.06, haze=H * 2, bump=0.12, bs=3, wave=True),
        bank=mat("bank", (0.05, 0.06, 0.02), 0.9, haze=H, c2=(0.09, 0.075, 0.035), cs=2),
        leaf=mat("leaf", (0.035, 0.085, 0.014), 0.6, haze=H, c2=(0.085, 0.14, 0.028), cs=0.5, trans=0.35),
        trunk=mat("trunk", (0.10, 0.075, 0.05), 0.9, haze=H),
        reed=mat("reed", (0.22, 0.19, 0.07), 0.8, haze=H, c2=(0.13, 0.17, 0.04), cs=2, trans=0.3),
        brick=mat("brick", (0.26, 0.085, 0.05), 0.85, haze=H, c2=(0.32, 0.12, 0.07), cs=4),
        thatch=mat("thatch", (0.085, 0.065, 0.048), 0.95, haze=H, c2=(0.13, 0.10, 0.072), cs=3),
        mill_white=mat("mill_white", (0.75, 0.73, 0.67), 0.6, haze=H),
        sail=mat("sail", (0.70, 0.60, 0.44), 0.8, haze=H, trans=0.3),
        mill_green=mat("mill_green", (0.03, 0.09, 0.05), 0.5, haze=H),
        daisy=mat("daisy", (0.85, 0.85, 0.80), 0.6),
        buttercup=mat("buttercup", (0.85, 0.58, 0.02), 0.5),
    )
    MN[:] = list(M)


# ---------- shapes ----------
class V:
    def __init__(s):
        s.v = []
        s.f = []
        s.m = []

    def ring(s, P):
        i = len(s.v)
        s.v += [tuple(p) for p in P]
        return list(range(i, i + len(P)))

    def skin(s, RR, m, closed=True, loop=False):
        k = MN.index(m)
        n = len(RR[0])
        for a, b in zip(RR, RR[1:] + ([RR[0]] if loop else [])):
            for j in range(n):
                s.f.append((a[j], a[(j + 1) % n], b[(j + 1) % n], b[j]))
                s.m.append(k)
        if closed and not loop:
            s.f += [tuple(RR[0][::-1]), tuple(RR[-1])]
            s.m += [k, k]

    def tube(s, P, r, m, n=10, loop=False):
        P = [Vector(p) for p in P]
        RR = []
        K = len(P)
        up = None
        for i, p in enumerate(P):
            d = (
                (P[(i + 1) % K] - P[i - 1])
                if loop or 0 < i < K - 1
                else (P[1] - P[0] if i == 0 else P[-1] - P[-2])
            )
            d.normalize()
            if up is None:
                up = Vector((0, 1, 0)) if abs(d.y) < 0.9 else Vector((1, 0, 0))
            a = (up - d * up.dot(d)).normalized()
            up = a
            b = d.cross(a)
            q = r[i] if isinstance(r, (list, tuple)) else r
            RR.append(
                s.ring(
                    [
                        p + (a * math.cos(t) + b * math.sin(t)) * q
                        for t in np.linspace(0, 2 * pi, n, endpoint=False)
                    ]
                )
            )
        s.skin(RR, m, loop=loop)

    def loft(s, D, m, X=(1, 0, 0), Y=(0, 1, 0), n=28, e=2.4, closed=True):
        X, Y = Vector(X), Vector(Y)
        RR = []
        for c, rx, ry in D:
            P = []
            for t in np.linspace(0, 2 * pi, n, endpoint=False):
                a, b = math.cos(t), math.sin(t)
                P.append(
                    Vector(c)
                    + X * rx * math.copysign(abs(a) ** (2 / e), a)
                    + Y * ry * math.copysign(abs(b) ** (2 / e), b)
                )
            RR.append(s.ring(P))
        s.skin(RR, m, closed)

    def ball(s, c, r, m, n=20, sx=1, sy=1, sz=1):
        c = Vector(c)
        k = n // 2 + 1
        s.loft(
            [
                (
                    c + Vector((0, 0, -r * sz * math.cos(pi * (i + 0.15) / (k + 0.3)))),
                    r * sx * math.sin(pi * (i + 0.15) / (k + 0.3)),
                    r * sy * math.sin(pi * (i + 0.15) / (k + 0.3)),
                )
                for i in range(k + 1)
            ],
            m,
            n=n,
            e=2,
        )

    def disc(s, c, r, b, m, n=28):    # axis along y, rounded edge
        x, y, z = c
        h = b / 2
        q = min(0.006, h * 0.5)
        s.loft(
            [
                ((x, y - h, z), r - q, r - q),
                ((x, y - h + q, z), r, r),
                ((x, y + h - q, z), r, r),
                ((x, y + h, z), r - q, r - q),
            ],
            m,
            X=(1, 0, 0),
            Y=(0, 0, 1),
            n=n,
            e=2,
        )

    def plate(s, P, b, m, y):  # outline in x,z, thickness b
        a = s.ring([(x, y - b / 2, z) for x, z in P])
        c = s.ring([(x, y + b / 2, z) for x, z in P])
        s.skin([a, c], m)

    def mesh(s, name):
        e = bpy.data.meshes.new(name)
        e.from_pydata(s.v, [], s.f)
        us = sorted(set(s.m))
        for k in us:
            e.materials.append(M[MN[k]])
        e.polygons.foreach_set("material_index", [us.index(k) for k in s.m])
        e.polygons.foreach_set("use_smooth", [True] * len(s.f))
        e.update()
        import bmesh

        b = bmesh.new()
        b.from_mesh(e)
        bmesh.ops.recalc_face_normals(b, faces=b.faces)
        b.to_mesh(e)
        b.free()
        e.set_sharp_from_angle(angle=math.radians(38))
        return e


def rot(a, h):
    return Matrix.Rotation(h, 4, Vector(a))


def obj(n, d, m=None):
    o = bpy.data.objects.new(n, d)
    col.objects.link(o)
    o.matrix_world = m or Matrix()
    return o


def scatter(name, P, ROT, SC, IDX, meshes, wind=0.0, quat=False):  # instances through geometry nodes
    c = bpy.data.collections.new(name + "_source")
    for i, e in enumerate(meshes):
        c.objects.link(bpy.data.objects.new(f"{name}_{i:02d}", e))
    e = bpy.data.meshes.new(name)
    e.vertices.add(len(P))
    e.vertices.foreach_set("co", np.asarray(P, np.float32).ravel())
    e.attributes.new("ro", "QUATERNION" if quat else "FLOAT_VECTOR", "POINT").data.foreach_set(
        "value" if quat else "vector", np.asarray(ROT, np.float32).ravel()
    )
    e.attributes.new("sc", "FLOAT_VECTOR", "POINT").data.foreach_set(
        "vector", np.asarray(SC, np.float32).ravel()
    )
    e.attributes.new("ix", "INT", "POINT").data.foreach_set("value", np.asarray(IDX, np.int32))
    g = bpy.data.node_groups.new(name, "GeometryNodeTree")
    g.interface.new_socket("G", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("G", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = g.nodes
    L = g.links
    i = N.new("NodeGroupInput")
    o = N.new("NodeGroupOutput")
    p = N.new("GeometryNodeInstanceOnPoints")
    ci = N.new("GeometryNodeCollectionInfo")
    ci.inputs[0].default_value = c
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    p.inputs["Pick Instance"].default_value = True

    def at(n, t):
        a = N.new("GeometryNodeInputNamedAttribute")
        a.data_type = t
        a.inputs[0].default_value = n
        return next(x for x in a.outputs if x.enabled and x.name == "Attribute")

    L.new(i.outputs[0], p.inputs["Points"])
    L.new(ci.outputs[0], p.inputs["Instance"])
    L.new(at("ix", "INT"), p.inputs["Instance Index"])
    L.new(at("sc", "FLOAT_VECTOR"), p.inputs["Scale"])
    r = at("ro", "QUATERNION" if quat else "FLOAT_VECTOR")
    if wind:
        t = N.new("GeometryNodeInputSceneTime")
        x = N.new("ShaderNodeTexNoise")
        x.noise_dimensions = "4D"
        x.inputs["Scale"].default_value = 0.45
        x.inputs["Detail"].default_value = 1
        w = N.new("ShaderNodeMath")
        w.operation = "MULTIPLY"
        w.inputs[1].default_value = 0.55
        L.new(t.outputs["Seconds"], w.inputs[0])
        L.new(w.outputs[0], x.inputs["W"])
        a = N.new("ShaderNodeVectorMath")
        a.operation = "SUBTRACT"
        a.inputs[1].default_value = (0.5, 0.35, 0.5)
        L.new(x.outputs["Color"], a.inputs[0])
        b = N.new("ShaderNodeVectorMath")
        b.operation = "MULTIPLY"
        b.inputs[1].default_value = (wind, wind, 0)
        L.new(a.outputs[0], b.inputs[0])
        d = N.new("ShaderNodeVectorMath")
        L.new(b.outputs[0], d.inputs[0])
        L.new(r, d.inputs[1])
        r = d.outputs[0]
    L.new(r, p.inputs["Rotation"])
    L.new(p.outputs[0], o.inputs[0])
    ob = obj(name, e)
    ob.modifiers.new("gn", "NODES").node_group = g
    return ob


# ---------- landscape ----------
def strip(y0, y1, z0, z1, m, x0=-400, x1=1200):
    v = V()
    a = v.ring([(x0, y0, z0), (x1, y0, z0), (x1, y1, z1), (x0, y1, z1)])
    v.f.append(tuple(a))
    v.m.append(MN.index(m))
    e = v.mesh("strip")
    if e.polygons[0].normal.z < 0:
        e.flip_normals()
    return obj("strip", e)


def tuft(n, h, w, sp, m):
    v = V()
    k = MN.index(m)
    for _ in range(n):
        a = rs.rand() * 2 * pi
        r = sp * math.sqrt(rs.rand())
        x, y = r * math.cos(a), r * math.sin(a)
        b = rs.rand() * 2 * pi
        hh = h * (0.55 + 0.6 * rs.rand())
        l = hh * (0.15 + 0.6 * rs.rand())
        dx, dy = math.cos(b), math.sin(b)
        wx, wy = -dy * w, dx * w
        P = v.ring(
            [
                (x - wx, y - wy, -0.01),
                (x + wx, y + wy, -0.01),
                (x + wx * 0.8 + dx * l * 0.3, y + wy * 0.8 + dy * l * 0.3, hh * 0.55),
                (x - wx * 0.8 + dx * l * 0.3, y - wy * 0.8 + dy * l * 0.3, hh * 0.55),
                (x + dx * l, y + dy * l, hh),
            ]
        )
        v.f += [(P[0], P[1], P[2], P[3]), (P[3], P[2], P[4])]
        v.m += [k, k]
    e = v.mesh("tuft")
    return e


def tree(z):
    g = np.random.RandomState(z)
    v = V()
    h = 5.2 + g.rand() * 2.2
    v.tube([(0, 0, 0), (0.05, 0.03, h * 0.3), (0, 0.05, h * 0.7)], [0.20, 0.15, 0.06], "trunk", 8)
    k = MN.index("leaf")
    bl = []
    for i in range(16):
        a = g.rand() * 2 * pi
        u = g.rand()
        rr = (1.5 * math.sin(pi * (0.18 + 0.75 * u))) * (0.35 + 0.6 * g.rand())
        c = np.array([rr * math.cos(a), rr * math.sin(a), h * (0.32 + 0.62 * u)])
        bl.append((c, 0.65 + 0.55 * g.rand()))
    for i in range(6):
        c = bl[i][0]
        v.tube([(0, 0.03, h * 0.3), tuple(c)], [0.07, 0.02], "trunk", 5)
    for c, r in bl:
        for _ in range(330):
            d = g.normal(size=3)
            d /= np.linalg.norm(d)
            p = c + d * r * (0.72 + 0.36 * g.rand()) * np.array([1, 1, 0.85])
            n = d + g.normal(size=3) * 0.55
            n /= np.linalg.norm(n)
            t = np.cross(n, g.normal(size=3))
            t /= np.linalg.norm(t)
            b = np.cross(n, t)
            s = 0.10 + 0.07 * g.rand()
            P = v.ring([p - t * s, p - b * s * 0.6, p + t * s, p + b * s * 0.6])
            v.f.append(tuple(P))
            v.m.append(k)
    return v.mesh("tree")


def windmill(X, Y):
    v = V()
    oct = lambda z, r, m2=None: ((0, 0, z), r, r)

    def octagon(D, m):
        RR = [
            v.ring(
                [
                    (r * math.cos(a), r * math.sin(a), z)
                    for a in np.linspace(pi / 8, 2 * pi + pi / 8, 8, endpoint=False)
                ]
            )
            for z, r in D
        ]
        v.skin(RR, m)

    octagon([(0, 2.45), (2.6, 2.2)], "brick")
    octagon([(2.6, 2.32), (2.75, 2.32)], "mill_white")
    octagon([(2.75, 2.15), (5, 1.72), (8.2, 1.28)], "thatch")
    octagon([(8.2, 1.36), (8.4, 1.36)], "mill_white")
    e_ = Vector((-0.25, -0.97, 0)).normalized()
    side = Vector((-e_.y, e_.x, 0))
    v.loft(
        [
            ((0, 0, 8.4), 1.38, 1.30),
            ((0, 0, 8.8), 1.36, 1.24),
            ((0, 0, 9.4), 1.15, 0.95),
            ((0, 0, 9.9), 0.75, 0.5),
            ((0, 0, 10.05), 0.4, 0.15),
        ],
        "thatch",
        X=e_,
        Y=side,
        n=24,
        e=2.3,
    )
    v.loft([(e_ * 2.55 + Vector((0, 0, 2.75)), 0.0, 0.0)] * 2, "mill_white", n=4)
    for a in range(8):  # gallery around the mill
        p = [
            Vector((3.0 * math.cos(t), 3.0 * math.sin(t), z))
            for t in (pi / 8 + a * pi / 4, pi / 8 + (a + 1) * pi / 4)
            for z in (2.75, 3.55)
        ]
        v.tube([p[1], p[3]], 0.05, "mill_white", 6)
        v.tube([p[0], p[2]], 0.07, "mill_green", 6)
        v.tube([p[0], p[1]], 0.045, "mill_white", 6)
        v.tube([p[0], Vector((p[0].x * 0.75, p[0].y * 0.75, 1.4))], 0.06, "mill_green", 6)
    s = v.ring(
        [
            (3.0 * math.cos(t), 3.0 * math.sin(t), 2.72)
            for t in np.linspace(pi / 8, 2 * pi + pi / 8, 8, endpoint=False)
        ]
    )
    v.f.append(tuple(s))
    v.m.append(MN.index("mill_green"))
    for z, b in ((1.1, 0.42), (4.0, 0.28), (6.2, 0.22)):  # window with a white frame on the side facing the path
        r = 2.45 - 0.14 * z if z < 2.6 else 2.15 - (z - 2.75) * 0.16
        r *= 0.935
        dv = Vector((0, -1, 0))
        c = dv * r + Vector((0, 0, z))
        v.loft(
            [(c + dv * -0.1, b, b * 1.3), (c + dv * 0.05, b, b * 1.3)],
            "mill_white",
            X=(1, 0, 0),
            Y=(0, 0, 1),
            n=16,
            e=12,
        )
        v.loft(
            [(c, b * 0.78, b * 1.08), (c + dv * 0.07, b * 0.78, b * 1.08)],
            "mill_green",
            X=(1, 0, 0),
            Y=(0, 0, 1),
            n=16,
            e=12,
        )
    o = obj("windmill", v.mesh("windmill"), Matrix.Translation((X, Y, 0)))
    v = V()
    v.tube([(0, -1.8, 0), (0, 0.15, 0)], 0.16, "mill_green", 10)
    for k in range(4):  # sails in the x,z plane
        h = k * pi / 2
        d = Vector((math.cos(h), 0, math.sin(h)))
        n_ = Vector((-math.sin(h), 0, math.cos(h)))
        v.tube([d * 0, d * 5.8], [0.12, 0.07], "mill_white", 8)
        for j in range(15):
            q = d * (1.3 + j * 0.31)
            v.tube([q - n_ * 0.12, q + n_ * 0.98], 0.022, "mill_white", 4)
        for w in (-0.12, 0.42, 0.98):
            v.tube([d * 1.3 + n_ * w, d * 5.65 + n_ * w], 0.026, "mill_white", 4)
        P = v.ring(
            [
                d * 1.3 + n_ * 0.0 + Vector((0, 0.04, 0)),
                d * 5.64 + Vector((0, 0.04, 0)),
                d * 5.64 + n_ * 0.95 + Vector((0, 0.04, 0)),
                d * 1.3 + n_ * 0.95 + Vector((0, 0.04, 0)),
            ]
        )
        v.f.append(tuple(P))
        v.m.append(MN.index("sail"))
    w = obj("sails", v.mesh("sails"))
    B = Matrix((side, -e_, Vector((0, 0, 1)))).transposed().to_4x4()
    B.translation = Vector((X, Y, 9.5)) + e_ * 1.75
    return w, B


def landscape(LANES=(0,), BR=1.25, LN=0.05, DITCHES=((7, 0.9), (15, 1.6)), TREE_Y=52, MILL=(28, 36), grass_x=(-5, 14)):
    """Polder: bike paths (LANES = y of each path), ditches, row of trees, windmill, grass. grass_x = range in x with separate blades of grass; None = flat grass only (for a high camera). Returns a function that turns the sails to an angle."""
    y = -600.0
    for wy, h in DITCHES:
        strip(y, wy - h - 0.45, 0, 0, "grass")
        strip(wy - h - 0.45, wy - h, 0, -0.42, "bank")
        strip(wy + h, wy + h + 0.45, -0.42, 0, "bank")
        strip(wy - h - 0.3, wy + h + 0.3, -0.10, -0.10, "water")
        y = wy + h + 0.45
    strip(y, 1500, 0, 0, "grass")
    for b in LANES:
        strip(b - BR, b + BR, 0.006, 0.006, "path", -200, 400)
        for s in (-1, 1):
            strip(b + s * (BR - 0.12) - LN, b + s * (BR - 0.12) + LN, 0.010, 0.010, "strip", -200, 400)
    WK, WB_ = windmill(*MILL)
    BM = [tree(z) for z in range(5)]
    for k in range(150):
        x = -150 + k * 3.6 + rs.rand() * 2.4
        yy = TREE_Y + rs.rand() * 9
        if math.hypot(x - MILL[0], yy - MILL[1]) < 7:
            continue
        s = 0.62 + 0.4 * rs.rand()
        obj(
            "b",
            BM[rs.randint(5)],
            Matrix.Translation((x, yy, 0))
            @ rot((0, 0, 1), rs.rand() * 6.28)
            @ Matrix.Diagonal((s * 1.45, s * 1.45, s * 1.08, 1)),
        )
    for k in range(170):
        x = -300 + k * 7 + rs.rand() * 5
        s = 0.9 + 0.6 * rs.rand()
        obj(
            "b",
            BM[rs.randint(5)],
            Matrix.Translation((x, TREE_Y + 110 + rs.rand() * 50, 0))
            @ Matrix.Diagonal((s * 1.6, s * 1.6, s, 1)),
        )
    # grass
    if grass_x:
        xs = grass_x
        n = int(95000 * max(1, (xs[1] - xs[0] + 8) / 28))
        X = xs[0] - 4 + rs.rand(n) * (xs[1] - xs[0] + 8)
        Yy = np.where(rs.rand(n) < 0.72, -6 + rs.rand(n) * 9, 3 + rs.rand(n) * 17)
        ok = np.abs(Yy) > BR + 0.02
        for wy, h in DITCHES:
            ok &= np.abs(Yy - wy) > h + 0.12
        X, Yy = X[ok], Yy[ok]
        n = len(X)
        length = 0.75 + 0.5 * rs.rand(n) + 0.5 * np.sin(X * 1.3 + Yy * 0.8) * np.sin(Yy * 1.7 - X * 0.4) * 0.5
        length *= np.clip((np.abs(Yy) - BR) * 1.2 + 0.45, 0.45, 1)
        scatter(
            "grass",
            np.stack([X, Yy, np.zeros(n)], 1),
            np.stack([np.zeros(n), np.zeros(n), rs.rand(n) * 6.28], 1),
            np.stack([0.9 + 0.4 * rs.rand(n)] * 2 + [length], 1),
            rs.randint(0, 4, n),
            [tuft(26, 0.105, 0.0024, 0.085, "blade") for _ in range(4)],
            0.28,
        )

        def flower(m, r):
            v = V()
            v.tube([(0, 0, 0), (0.005, 0, 0.10)], 0.0016, "blade", 4)
            v.loft(
                [
                    ((0.005, 0, 0.098), r * 0.5, r * 0.5),
                    ((0.005, 0, 0.104), r, r),
                    ((0.005, 0, 0.108), r * 0.5, r * 0.5),
                ],
                m,
                n=10,
                e=2,
            )
            if m == "daisy":
                v.ball((0.005, 0, 0.109), r * 0.4, "buttercup", 6)
            return v.mesh("flower")

        n = 1500
        X = xs[0] - 4 + rs.rand(n) * (xs[1] - xs[0] + 8)
        Yy = -6 + rs.rand(n) * 12
        ok = (np.abs(Yy) > BR + 0.15) & (np.sin(X * 0.9 + 2) * np.sin(Yy * 1.1 + X * 0.3) > 0.0)
        X, Yy = X[ok], Yy[ok]
        n = len(X)
        scatter(
            "flower",
            np.stack([X, Yy, np.zeros(n)], 1),
            rs.rand(n, 3) * [0.3, 0.3, 6],
            np.full((n, 3), 1.0) * (0.8 + 0.5 * rs.rand(n, 1)),
            (rs.rand(n) < 0.35).astype(int),
            [flower("daisy", 0.013), flower("buttercup", 0.012)],
            0.3,
        )
    n = 9000 if grass_x else 14000
    X = (-30 if grass_x else -100) + rs.rand(n) * (110 if grass_x else 200)
    Yy = np.array(
        [
            DITCHES[k][0] + s * (DITCHES[k][1] + 0.08 + 0.22 * r)
            for k, s, r in zip(rs.randint(0, 2, n), rs.choice([-1, 1], n, p=[0.1, 0.9]), rs.rand(n))
        ]
    )
    ok = np.sin(X * 0.5) + np.sin(X * 0.23 + Yy) > -0.5
    X, Yy = X[ok], Yy[ok]
    n = len(X)
    scatter(
        "reed",
        np.stack([X, Yy, np.full(n, -0.25)], 1),
        np.stack([np.zeros(n)] * 2 + [rs.rand(n) * 6], 1),
        np.full((n, 3), 1.0) * (0.6 + 0.6 * rs.rand(n, 1)),
        rs.randint(0, 3, n),
        [tuft(12, 0.75, 0.006, 0.12, "reed") for _ in range(3)],
        0.16,
    )
    return lambda h: setattr(WK, "matrix_world", WB_ @ rot((0, 1, 0), -h))


# ---------- light and sky ----------
def lighting(direction=(0.50, 0.40, -0.62), energy=5.6, blue_extent=1.0):
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    N = w.node_tree.nodes
    L = w.node_tree.links
    bg = N["Background"]
    tc = N.new("ShaderNodeTexCoord")
    sx = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Generated"], sx.inputs[0])
    r = N.new("ShaderNodeValToRGB")
    E = r.color_ramp.elements
    E[0].position = 0.0
    E[0].color = (*HZ, 1)
    E[1].position = 0.75
    E[1].color = (0.09, 0.22, 0.55, 1)
    e = E.new(0.12 * blue_extent)
    e.color = (0.46, 0.65, 0.86, 1)
    e = E.new(0.3 * blue_extent)
    e.color = (0.22, 0.42, 0.75, 1)
    L.new(sx.outputs[2], r.inputs[0])

    def wm(op, a, b):
        x = N.new("ShaderNodeMath")
        x.operation = op
        for i, q in enumerate((a, b)):
            if isinstance(q, (int, float)):
                x.inputs[i].default_value = q
            else:
                L.new(q, x.inputs[i])
        return x.outputs[0]

    z = wm("ADD", wm("MAXIMUM", sx.outputs[2], 0.0), 0.10)
    cx = N.new("ShaderNodeCombineXYZ")
    L.new(wm("DIVIDE", sx.outputs[0], z), cx.inputs[0])
    L.new(wm("DIVIDE", sx.outputs[1], z), cx.inputs[1])
    x = N.new("ShaderNodeTexNoise")
    x.inputs["Scale"].default_value = 0.62
    x.inputs["Detail"].default_value = 9
    x.inputs["Roughness"].default_value = 0.56
    L.new(cx.outputs[0], x.inputs["Vector"])
    c = N.new("ShaderNodeValToRGB")
    c.color_ramp.elements[0].position = 0.49
    c.color_ramp.elements[1].position = 0.70
    L.new(x.outputs["Fac"], c.inputs[0])
    k = wm(
        "MULTIPLY", c.outputs[0], wm("MINIMUM", wm("MULTIPLY", wm("MAXIMUM", sx.outputs[2], 0.0), 9.0), 0.92)
    )
    mx = N.new("ShaderNodeMix")
    mx.data_type = "RGBA"
    L.new(k, mx.inputs[0])
    L.new(r.outputs[0], mx.inputs[6])
    mx.inputs[7].default_value = (1.0, 0.97, 0.93, 1)
    L.new(mx.outputs[2], bg.inputs[0])
    bg.inputs[1].default_value = 1.0
    z = bpy.data.lights.new("sun", "SUN")
    z.energy = energy
    z.color = (1, 0.86, 0.68)
    z.angle = math.radians(1.6)
    zo = obj("sun", z)
    SUN = Vector(direction)
    zo.rotation_euler = SUN.to_track_quat("-Z", "Y").to_euler()
    zo.location = (0, 0, 30)


def camera():
    cd = bpy.data.cameras.new("c")
    co = obj("c", cd)
    sc.camera = co
    cd.sensor_fit = "VERTICAL"
    cd.sensor_height = 24
    cd.clip_end = 3000
    cd.dof.use_dof = True
    cd.dof.aperture_blades = 0
    return co, cd


def aim(co, cd, look, dist, az, el, fstop, focus=1.0, fov=45):
    """Camera as in MuJoCo: point to look at, distance, azimuth and elevation in degrees."""
    a, e = math.radians(az), math.radians(el)
    r = Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
    co.matrix_world = (
        Matrix.Translation(Vector(look) - r * dist) @ r.to_track_quat("-Z", "Y").to_matrix().to_4x4()
    )
    cd.angle = math.radians(fov)
    cd.dof.focus_distance = dist * focus
    cd.dof.aperture_fstop = fstop


# ---------- render settings ----------
def render_settings(exposure=0.25):
    sc.render.engine = "BLENDER_EEVEE"
    E = sc.eevee
    E.taa_render_samples = int(os.environ.get("SAMP", "32"))
    E.use_shadows = True
    E.shadow_ray_count = 1
    E.shadow_step_count = 4
    E.use_raytracing = os.environ.get("RT", "1") == "1"
    try:
        E.ray_tracing_options.resolution_scale = "2"
        E.fast_gi_method = "GLOBAL_ILLUMINATION"
    except Exception as x_:
        print("rt", x_)
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    sc.render.fps = 24
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = exposure
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.compression = 15
    sc.render.use_persistent_data = True
    sc.render.film_transparent = False
