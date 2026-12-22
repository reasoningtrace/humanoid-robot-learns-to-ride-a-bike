"""Tekent de fietsproef in Blender (EEVEE).

Elke stand van fiets en crank komt uit de opgeslagen pogingen in uitvoer/eval/*.npz.
Armen en benen worden daar in dit script op vastgemaakt; ze doen niet mee in de simulatie.

    blender -b --python blender/fietsproef.py -- <shot> still <seconde>
    blender -b --python blender/fietsproef.py -- <shot> film

Shots: stil, dichtbij, start, val, vertrek, omkiepen, molen, allemaal, opening.
Losse beelden komen in blender/stills/ en blender/frames/<shot>/.
"""

from mathutils import Matrix, Vector, Quaternion
import bpy, sys, os, math, time, numpy as np

A = sys.argv[sys.argv.index("--") + 1 :]
SHOT, MODE = A[0], A[1]
HIER = os.path.dirname(os.path.abspath(__file__))
EV = HIER + "/../uitvoer/eval/"
R = 0.35
WB = 1.10
HK = math.radians(22)
S_, C_ = math.sin(HK), math.cos(HK)
FX = WB + 0.07 - R * math.tan(HK)
OP = WB + 0.07
hx = lambda z: OP - z * math.tan(HK)
pi = math.pi
STAAND = os.environ.get("STAAND", "0") == "1"  # 1080x1920 voor shorts, eigen camera
VELD = SHOT in ("vertrek", "omkiepen", "allemaal")
sys.path.insert(0, HIER)
import wereld as W

W.start(3300 if SHOT == "vertrek" else 1100 if VELD else 900)
from wereld import *

fijn = not VELD
q_ = lambda a, b: a if fijn else b


def profiel(L, P, m, v, e=2.3, n=None):  # ledemaat langs z
    v.loft([((x, 0, t * L), a, b) for t, a, b, x in P], m, n=n or q_(28, 10), e=e)


def bouw():
    D = {}
    n = q_(12, 5)
    # frame: rol 'w'
    v = V()
    bb = (0.45, 0, 0.29)
    hl = (hx(0.72), 0, 0.72)
    hh = (hx(0.92), 0, 0.92)
    boog = [
        (
            hl[0] * (1 - u) ** 2 + 2 * u * (1 - u) * 0.56 + bb[0] * u * u,
            hl[2] * (1 - u) ** 2 + 2 * u * (1 - u) * 0.30 + bb[2] * u * u,
        )
        for u in np.linspace(0, 1, q_(16, 6))
    ]
    for dz in (0, 0.09):
        v.buis(
            [(x - dz * 0.6, 0, z + dz * (1 - k / len(boog) * 0.2)) for k, (x, z) in enumerate(boog)],
            0.0165,
            "lak",
            n,
        )
    v.buis([hl, hh], 0.024, "lak", n)
    v.buis([bb, (0.24, 0, 0.84)], 0.0165, "lak", n)
    v.buis([(0.24, 0, 0.84), (0.225, 0, 0.915)], 0.012, "chr", n)
    for y in (-0.06, 0.06):
        v.buis([(0.45, y * 0.7, 0.29), (0, y, R)], 0.010, "lak", n)
        v.buis([(0.29, y * 0.4, 0.70), (0, y, R)], 0.009, "lak", n)
        v.buis([(0.22, y, 0.76), (-0.34, y, 0.76)], 0.007, "lak", n)
        v.buis([(-0.25, y, 0.76), (0, y, R)], 0.006, "lak", n)
    for x in (-0.33, -0.2, -0.07, 0.06, 0.18):
        v.buis([(x, -0.06, 0.76), (x, 0.06, 0.76)], 0.006, "lak", n)
    if fijn:
        for y in (-0.025, 0.025):
            v.buis([(0.2, y, 0.762), (-0.33, y, 0.762)], 0.004, "lak", 8)
        a_ = math.radians(157)
        d_ = Vector((math.cos(a_), 0, math.sin(a_)))
        t_ = Vector((-d_.z, 0, d_.x))
        c_ = Vector((0, 0, R))
        v.loft(
            [(c_ + d_ * r, b, b * 1.25) for r, b in ((0.380, 0.017), (0.398, 0.021), (0.402, 0.021))],
            "lak",
            X=(0, 1, 0),
            Y=t_,
            n=24,
            e=2.6,
        )
        v.loft(
            [
                (c_ + d_ * r, b, b * 1.25)
                for r, b in ((0.400, 0.019), (0.412, 0.018), (0.418, 0.012), (0.420, 0.004))
            ],
            "rood",
            X=(0, 1, 0),
            Y=t_,
            n=24,
            e=2.6,
        )
        for y in (-0.055, 0.055):
            v.buis(
                [
                    (0.13 + 0.012 * math.cos(a), y + 0.012 * math.sin(a), 0.88 + a * 0.0014)
                    for a in np.linspace(0, 8 * pi, 60)
                ],
                0.0028,
                "chr",
                6,
            )
        v.schijf((0.45, 0, 0.29), 0.024, 0.13, "chr")
    om = [
        (0.45 + 0.105 * math.cos(a), 0.29 + 0.105 * math.sin(a))
        for a in np.linspace(-pi / 2 - 0.1, pi / 2 - 0.1, q_(24, 6))
    ] + [
        (0.066 * math.cos(a), R + 0.066 * math.sin(a))
        for a in np.linspace(pi / 2 - 0.1, 3 * pi / 2 - 0.1, q_(20, 5))
    ]
    v.plaat(om, 0.036, "lak", -0.078)
    if fijn:
        v.buis(
            [
                (x, -0.096, z)
                for x, z in [(0.225 + (x - 0.225) * 0.93, 0.32 + (z - 0.32) * 0.86) for x, z in om]
            ],
            0.0025,
            "gr",
            6,
            rond=True,
        )
    bg = lambda c, a0, a1, m_, k: [
        (c + (R + 0.035) * math.cos(h), R + (R + 0.035) * math.sin(h))
        for h in np.linspace(math.radians(a0), math.radians(a1), k)
    ]

    def spat(v, c, a0, a1):
        RR = []
        for h in np.linspace(math.radians(a0), math.radians(a1), q_(48, 12)):
            P = []
            for t in np.linspace(-1.25, 1.25, 7):
                r = R + 0.012 + 0.026 * math.cos(t)
                P.append((c + r * math.cos(h), 0.034 * math.sin(t), R + r * math.sin(h)))
            for t in np.linspace(1.25, -1.25, 7):
                r = R + 0.009 + 0.026 * math.cos(t)
                P.append((c + r * math.cos(h), 0.031 * math.sin(t), R + r * math.sin(h)))
            RR.append(v.ring(P))
        v.huid(RR, "lak")

    spat(v, 0, 12, 186)
    for y in (-0.045, 0.045):
        th = np.linspace(math.radians(62), math.radians(168), q_(24, 6))
        v.plaat(
            [(0.368 * math.cos(a), R + 0.368 * math.sin(a)) for a in th]
            + [(0.10 * math.cos(a), R + 0.10 * math.sin(a)) for a in th[::-1]],
            0.003,
            "doek",
            y,
        )
    v.loft(
        [
            ((0.055, 0, 0.935), 0.05, 0.012),
            ((0.065, 0, 0.94), 0.085, 0.026),
            ((0.11, 0, 0.945), 0.098, 0.034),
            ((0.17, 0, 0.943), 0.080, 0.034),
            ((0.23, 0, 0.94), 0.042, 0.030),
            ((0.30, 0, 0.94), 0.024, 0.024),
            ((0.335, 0, 0.936), 0.018, 0.016),
            ((0.342, 0, 0.934), 0.008, 0.008),
        ],
        "leer",
        X=(0, 1, 0),
        Y=(0, 0, 1),
        n=q_(28, 8),
        e=2.2,
    )
    # romp en hoofd, vast op het zadel
    k = q_(36, 12)
    lf = lambda D_, m, e=2.6: v.loft([((x, 0, z), a, b) for x, z, a, b in D_], m, n=k, e=e)
    lf(
        [
            (0.205, 0.985, 0.05, 0.07),
            (0.207, 1.0, 0.082, 0.11),
            (0.21, 1.04, 0.094, 0.128),
            (0.215, 1.09, 0.092, 0.125),
            (0.22, 1.115, 0.080, 0.108),
            (0.222, 1.12, 0.06, 0.08),
        ],
        "gr",
    )
    lf([(0.222, 1.10, 0.066, 0.088), (0.232, 1.17, 0.066, 0.086), (0.243, 1.24, 0.068, 0.09)], "naad")
    if fijn:
        for z in (1.135, 1.155, 1.175, 1.195):
            x = 0.222 + (z - 1.1) * 0.15
            v.loft(
                [
                    ((x, 0, z - 0.007), 0.066, 0.088),
                    ((x, 0, z - 0.004), 0.071, 0.093),
                    ((x, 0, z + 0.004), 0.071, 0.093),
                    ((x, 0, z + 0.007), 0.066, 0.088),
                ],
                "gr",
                n=36,
                e=2.6,
            )
    lf(
        [
            (0.241, 1.212, 0.06, 0.08),
            (0.242, 1.217, 0.078, 0.104),
            (0.246, 1.235, 0.088, 0.118),
            (0.258, 1.30, 0.103, 0.142),
            (0.264, 1.333, 0.108, 0.152),
            (0.265, 1.337, 0.104, 0.147),
        ],
        "wit",
    )
    lf([(0.265, 1.330, 0.102, 0.144), (0.267, 1.348, 0.102, 0.146)], "naad")
    lf(
        [
            (0.267, 1.342, 0.105, 0.149),
            (0.268, 1.346, 0.110, 0.155),
            (0.276, 1.40, 0.112, 0.163),
            (0.286, 1.45, 0.103, 0.158),
            (0.293, 1.485, 0.084, 0.128),
            (0.297, 1.505, 0.056, 0.085),
            (0.298, 1.51, 0.03, 0.05),
        ],
        "wit",
    )
    v.loft(
        [
            ((0.296, 0, 1.49), 0.043, 0.047),
            ((0.300, 0, 1.54), 0.036, 0.040),
            ((0.305, 0, 1.60), 0.038, 0.042),
        ],
        "gr",
        n=k,
        e=2,
    )
    if fijn:
        v.loft(
            [((0.385, 0, 1.385), 0.004, 0.010), ((0.391, 0, 1.385), 0.004, 0.010)],
            "bl",
            X=(0, 0, 1),
            Y=(0, 1, 0),
            n=20,
            e=2,
        )
        v.loft([((0.30, 0, 1.525), 0.044, 0.049), ((0.301, 0, 1.531), 0.044, 0.049)], "naad", n=k, e=2)
    # hoofd: witte schaal met zwart vizier
    hd = [
        (0.300, 1.578, 0.045, 0.045),
        (0.303, 1.584, 0.066, 0.062),
        (0.308, 1.60, 0.084, 0.076),
        (0.312, 1.64, 0.101, 0.089),
        (0.310, 1.69, 0.108, 0.095),
        (0.304, 1.735, 0.104, 0.092),
        (0.298, 1.77, 0.086, 0.078),
        (0.294, 1.79, 0.058, 0.054),
        (0.292, 1.798, 0.026, 0.025),
    ]
    lf(hd, "wit", 2.25)
    K = []
    nz, ny = q_(18, 6), q_(26, 8)

    def opp(z):
        zz = [h[1] for h in hd]
        return [np.interp(z, zz, [h[i] for h in hd]) for i in (0, 2, 3)]

    for i in range(nz + 1):
        u = -1 + 2 * i / nz
        w_ = (1 - abs(u) ** 3.2) ** (1 / 3.2) * 1.18
        z = 1.683 + 0.056 * u
        x0, a, b = opp(z)
        rij = []
        for j in range(ny + 1):
            t = w_ * (-1 + 2 * j / ny)
            rand = min(1, (1 - max(abs(u), abs(-1 + 2 * j / ny))) * 9)
            o = 0.0 + 0.0065 * rand**0.5
            ca, sa = math.cos(t), math.sin(t)
            rij.append(
                (
                    x0 + (a + o) * math.copysign(abs(ca) ** (2 / 2.25), ca),
                    (b + o) * math.copysign(abs(sa) ** (2 / 2.25), sa),
                    z,
                )
            )
        K.append(v.ring(rij))
    for a, b in zip(K, K[1:]):
        for j in range(ny):
            v.f.append((a[j], a[j + 1], b[j + 1], b[j]))
            v.m.append(MN.index("viz"))
    for y in (-1, 1):
        v.schijf((0.300, y * 0.094, 1.685), 0.030, 0.018, "gr", q_(28, 8))
        if fijn:
            v.schijf((0.300, y * 0.103, 1.685), 0.019, 0.006, "wit")
        v.bol((0.30, 0.178 * y, 1.455), 0.052, "gr", q_(20, 8))
        v.bol((0.215, 0.095 * y, 1.04), 0.066, "gr", q_(20, 8))
    D["romp"] = v
    # voorvork en stuur: rol 'v'
    v = V()
    for y in (-0.055, 0.055):
        v.buis(
            [(hx(0.68), y, 0.68), (hx(0.45), y, 0.45), (hx(0.40) + 0.01, y, 0.40), (WB, y, R)],
            [0.013, 0.012, 0.011, 0.009],
            "lak",
            n,
        )
    v.buis([(hx(0.68), -0.06, 0.68), (hx(0.68), 0.06, 0.68)], 0.015, "lak", n)
    v.buis([(hx(0.9), 0, 0.9), (hx(1.08), 0, 1.08)], 0.013, "chr", n)
    spat(v, WB, 18, 168)
    v.buis([(hx(0.86), 0, 0.86), (hx(0.86) + 0.075, 0, 0.875)], 0.009, "lak", n)
    a = hx(0.86)
    v.loft(
        [
            ((a + 0.045, 0, 0.879), 0.012, 0.012),
            ((a + 0.055, 0, 0.877), 0.030, 0.030),
            ((a + 0.085, 0, 0.873), 0.045, 0.045),
            ((a + 0.118, 0, 0.868), 0.049, 0.049),
            ((a + 0.121, 0, 0.868), 0.044, 0.044),
        ],
        "lak",
        X=(0, 1, 0),
        Y=(0.12, 0, 1),
        n=q_(28, 8),
        e=2,
    )
    v.loft(
        [
            ((a + 0.112, 0, 0.868), 0.044, 0.044),
            ((a + 0.124, 0, 0.867), 0.036, 0.036),
            ((a + 0.130, 0, 0.866), 0.014, 0.014),
        ],
        "lamp",
        X=(0, 1, 0),
        Y=(0.1, 0, 1),
        n=q_(28, 8),
        e=2,
    )
    for y in (-1, 1):
        c = [
            Vector(p)
            for p in [
                (hx(1.08), 0, 1.08),
                (hx(1.08) + 0.03, 0.10 * y, 1.13),
                (0.70, 0.25 * y, 1.135),
                (0.49, 0.281 * y, 1.098),
            ]
        ]
        P = [
            c[0] * (1 - u) ** 3 + c[1] * 3 * u * (1 - u) ** 2 + c[2] * 3 * u * u * (1 - u) + c[3] * u**3
            for u in np.linspace(0, 1, q_(24, 7))
        ]
        P = [c[0]] + P[1:]
        v.buis(P, 0.011, "chr", n)
        g0, g1 = Vector((0.60, 0.265 * y, 1.117)), Vector((0.485, 0.281 * y, 1.098))
        v.buis([P[int(len(P) * 0.72)], P[int(len(P) * 0.86)], g1], 0.017, "leer", n)
        g = Vector((0.54, 0.274 * y, 1.118))
        d = (g0 - g1).normalized()  # vuist om het handvat
        if fijn:
            for i in range(4):
                p = g + d * (0.036 - 0.024 * i)
                s_ = d.cross(Vector((0, 1, 0))).normalized()
                o = Vector((0, 1, 0))
                v.buis(
                    [
                        p + (s_ * math.cos(t) * 0.028 + o * y * math.sin(t) * 0.028)
                        for t in np.linspace(-0.6, 4.0, 12)
                    ],
                    0.0105,
                    "gr",
                    10,
                )
            v.bol(g + Vector((-0.012, -0.004 * y, 0.022)), 0.036, "wit", 20, 1.25, 0.95, 0.62)
            v.buis(
                [
                    g + d * 0.03 + Vector((0, -0.03 * y, 0.012)),
                    g + d * 0.05 + Vector((0, -0.028 * y, -0.012)),
                ],
                0.011,
                "gr",
                10,
            )
        else:
            v.bol(g, 0.044, "gr", 8)
    D["stuur"] = v
    # wiel (as langs y, om de oorsprong)
    v = V()
    K = q_(96, 20)
    cir = lambda r, k=K: [
        (r * math.cos(a), 0, r * math.sin(a)) for a in np.linspace(0, 2 * pi, k, endpoint=False)
    ]
    v.buis(cir(R - 0.019), 0.019, "rub", q_(12, 5), rond=True)
    v.buis(cir(R - 0.043), 0.010, "chr", q_(8, 4), rond=True)
    v.schijf((0, 0, 0), 0.020, 0.09, "chr", q_(24, 8))
    for i in range(q_(36, 10)):
        a = i * 2 * pi / q_(36, 10)
        b = a + (0.35 if i % 4 < 2 else -0.35) * (1 if fijn else 0)
        y = 0.03 * (-1) ** i
        v.buis(
            [
                (0.018 * math.cos(b), y, 0.018 * math.sin(b)),
                ((R - 0.045) * math.cos(a), 0, (R - 0.045) * math.sin(a)),
            ],
            q_(0.0013, 0.002),
            "chr",
            q_(5, 3),
        )
    if fijn:
        v.buis(
            [
                ((R - 0.05) * math.cos(0.3), 0, (R - 0.05) * math.sin(0.3)),
                ((R - 0.085) * math.cos(0.3), 0, (R - 0.085) * math.sin(0.3)),
            ],
            0.003,
            "rub",
            6,
        )
    D["wiel"] = v
    v = V()
    v.loft(
        [
            ((-0.02, 0, 0), 0.010, 0.007),
            ((0, 0, 0), 0.017, 0.009),
            ((0.15, 0, 0), 0.011, 0.007),
            ((0.182, 0, 0), 0.010, 0.006),
        ],
        "chr",
        X=(0, 0, 1),
        Y=(0, 1, 0),
        n=q_(16, 6),
    )
    D["crank"] = v
    v = V()
    v.loft(
        [
            ((-0.045, 0, 0), 0.010, 0.038),
            ((-0.04, 0, 0), 0.013, 0.045),
            ((0.04, 0, 0), 0.013, 0.045),
            ((0.045, 0, 0), 0.010, 0.038),
        ],
        "rub",
        X=(0, 0, 1),
        Y=(0, 1, 0),
        n=q_(20, 8),
        e=5,
    )
    D["pedaal"] = v
    # voet: rol 'w', oorsprong op pedaal
    v = V()
    v.loft(
        [
            ((-0.085, 0, 0.026), 0.012, 0.026),
            ((-0.078, 0, 0.030), 0.022, 0.036),
            ((-0.03, 0, 0.036), 0.028, 0.042),
            ((0.05, 0, 0.032), 0.022, 0.046),
            ((0.10, 0, 0.027), 0.016, 0.042),
            ((0.118, 0, 0.024), 0.008, 0.028),
        ],
        "gr",
        X=(0, 0, 1),
        Y=(0, 1, 0),
        n=q_(24, 8),
        e=3,
    )
    v.loft(
        [
            ((-0.045, 0, 0.045), 0.036, 0.037),
            ((-0.043, 0, 0.065), 0.036, 0.036),
            ((-0.04, 0, 0.10), 0.026, 0.028),
        ],
        "wit",
        n=q_(24, 8),
    )
    if fijn:
        v.loft(
            [
                ((0.00, 0, 0.054), 0.034, 0.026),
                ((0.02, 0, 0.058), 0.040, 0.034),
                ((0.05, 0, 0.052), 0.036, 0.036),
                ((0.075, 0, 0.044), 0.018, 0.026),
            ],
            "wit",
            X=(0.35, 0, 0.2),
            Y=(0, 1, 0),
            n=24,
            e=2.4,
        )
    D["voet"] = v
    L = 0.44
    v = V()
    profiel(
        L,
        [
            (0.02, 0.03, 0.03, 0),
            (0.035, 0.056, 0.056, 0.0),
            (0.10, 0.068, 0.066, 0.003),
            (0.30, 0.070, 0.065, 0.008),
            (0.60, 0.058, 0.055, 0.006),
            (0.80, 0.049, 0.048, 0.002),
            (0.86, 0.040, 0.040, 0),
        ],
        "wit",
        v,
    )
    profiel(L, [(0.78, 0.034, 0.030, 0), (1.0, 0.030, 0.028, 0)], "gr", v, n=q_(20, 8))
    if fijn:
        profiel(L, [(0.445, 0.0672, 0.0632, 0.0072), (0.455, 0.0667, 0.0628, 0.0072)], "naad", v)
    v.schijf((0, 0, L), 0.052, 0.082, "gr", q_(32, 8))
    if fijn:
        for y in (-1, 1):
            v.schijf((0, 0.043 * y, L), 0.034, 0.008, "wit")
            v.schijf((0, 0.047 * y, L), 0.012, 0.006, "naad")
    D["dij"] = v
    v = V()
    profiel(
        L,
        [
            (0.10, 0.036, 0.036, 0.004),
            (0.12, 0.047, 0.045, 0.004),
            (0.20, 0.054, 0.050, -0.002),
            (0.38, 0.056, 0.050, -0.008),
            (0.62, 0.044, 0.042, -0.004),
            (0.84, 0.034, 0.034, 0),
            (0.87, 0.026, 0.026, 0),
        ],
        "wit",
        v,
    )
    profiel(L, [(0, 0.028, 0.026, 0), (0.14, 0.032, 0.030, 0)], "gr", v, n=q_(20, 8))
    profiel(L, [(0.84, 0.023, 0.023, 0), (1, 0.023, 0.023, 0)], "gr", v, n=q_(20, 8))
    if fijn:
        profiel(L, [(0.60, 0.0462, 0.0438, -0.0045), (0.612, 0.0456, 0.0432, -0.0043)], "naad", v)
        v.schijf((0, 0, L * 0.985), 0.034, 0.066, "gr")
    D["scheen"] = v
    L = 0.29
    v = V()
    v.bol((0, 0, -0.004), 0.063, "wit", q_(24, 8))
    profiel(L, [(0.14, 0.036, 0.036, 0), (0.30, 0.036, 0.035, 0)], "naad", v, n=q_(20, 8))
    profiel(
        L,
        [
            (0.24, 0.036, 0.036, 0),
            (0.26, 0.045, 0.044, 0),
            (0.45, 0.048, 0.046, 0),
            (0.76, 0.041, 0.040, 0),
            (0.80, 0.032, 0.032, 0),
        ],
        "wit",
        v,
    )
    profiel(L, [(0.76, 0.026, 0.024, 0), (1, 0.024, 0.022, 0)], "gr", v, n=q_(20, 8))
    v.schijf((0, 0, L), 0.040, 0.066, "gr", q_(28, 8))
    if fijn:
        for y in (-1, 1):
            v.schijf((0, 0.034 * y, L), 0.025, 0.006, "wit")
    D["boven"] = v
    L = 0.27
    v = V()
    profiel(
        L,
        [
            (0.13, 0.030, 0.030, 0),
            (0.15, 0.040, 0.039, 0),
            (0.35, 0.043, 0.040, 0),
            (0.70, 0.033, 0.031, 0),
            (0.80, 0.030, 0.028, 0),
            (0.82, 0.024, 0.023, 0),
        ],
        "wit",
        v,
    )
    profiel(L, [(0, 0.024, 0.022, 0), (0.16, 0.028, 0.026, 0)], "gr", v, n=q_(20, 8))
    profiel(L, [(0.78, 0.022, 0.021, 0), (0.97, 0.022, 0.021, 0)], "gr", v, n=q_(20, 8))
    D["onder"] = v
    return {k: x.mesh(k) for k, x in D.items()}


DEEL = bouw()
ONDER = [("romp", "romp"), ("stuur", "stuur"), ("wa", "wiel"), ("wv", "wiel")] + [
    (f"{a}{s}", b)
    for s in "rl"
    for a, b in (
        ("cr", "crank"),
        ("pe", "pedaal"),
        ("vo", "voet"),
        ("dij", "dij"),
        ("sch", "scheen"),
        ("bo", "boven"),
        ("on", "onder"),
    )
]


# ---------- standen ----------
def knik(a, b, l1, l2, naar):
    d = b - a
    L = min(d.length, (l1 + l2) * 0.999)
    e = d.normalized()
    x = (l1 * l1 - l2 * l2 + L * L) / (2 * L)
    h = math.sqrt(max(l1 * l1 - x * x, 0))
    n = naar - e * naar.dot(e)
    return a + e * x + h * n.normalized()


def bot(a, b, L, zij):  # z langs het bot, y langs de scharnieras
    z = b - a
    l = z.length
    z = z / l
    y = (zij - z * zij.dot(z)).normalized()
    x = y.cross(z)
    m = Matrix((x, y, z * (l / L))).transposed().to_4x4()
    m.translation = a
    return m


def stand(q, ver=(0, 0)):
    q = [float(x) for x in q]
    W = Matrix.Translation((q[0] + ver[0], q[1] + ver[1], q[2])) @ Quaternion(q[3:7]).to_matrix().to_4x4()
    O = Matrix.Translation((FX, 0, R))
    VV = W @ O @ rot((-S_, 0, C_), q[9]) @ O.inverted()
    T = Matrix.Translation
    M3 = W.to_3x3()
    X = M3 @ Vector((1, 0, 0))
    Yv = M3 @ Vector((0, 1, 0))
    o = {
        "romp": W,
        "stuur": VV,
        "wa": W @ T((0, 0, R)) @ rot((0, 1, 0), q[7]),
        "wv": VV @ T((WB, 0, R)) @ rot((0, 1, 0), q[10]),
    }
    for s, y in (("r", -1), ("l", 1)):
        h = q[8] + (pi if y > 0 else 0)
        px, pz = 0.45 + 0.165 * math.cos(h), 0.29 - 0.165 * math.sin(h)
        o["cr" + s] = W @ T((0.45, 0.105 * y, 0.29)) @ rot((0, 1, 0), h)
        o["pe" + s] = W @ T((px, 0.155 * y, pz))
        o["vo" + s] = W @ T((px, 0.155 * y, pz))
        a = W @ Vector((0.22, 0.095 * y, 1.04))
        e = W @ Vector((px - 0.04, 0.155 * y, pz + 0.09))
        k = knik(a, e, 0.44, 0.44, X)
        o["dij" + s] = bot(a, k, 0.44, Yv)
        o["sch" + s] = bot(k, e, 0.44, Yv)
        sch = W @ Vector((0.30, 0.20 * y, 1.47))
        g = VV @ Vector((0.54, 0.274 * y, 1.125))
        el = knik(sch, g, 0.29, 0.27, M3 @ Vector((-0.3, 0.5 * y, -1)))
        o["bo" + s] = bot(sch, el, 0.29, Yv)
        o["on" + s] = bot(el, g, 0.27, Yv)
    return o


def st(Q, t, hz=50):
    x = min(max(t, 0) * hz, len(Q) - 1.001)
    i = int(x)
    a = x - i
    p, q = Q[i].astype(float), Q[i + 1].astype(float)
    q[3:7] *= np.sign(p[3:7] @ q[3:7]) or 1
    r = p * (1 - a) + q * a
    r[3:7] /= np.linalg.norm(r[3:7])
    return r


gl = lambda x, a, b: (lambda u: u * u * (3 - 2 * u))(min(max((x - a) / (b - a), 0), 1))
# ---------- shots ----------
CFG = dict(
    stil=dict(m=(17, 40), T=3.2),
    dichtbij=dict(m=(44, 24), T=4.6),
    start=dict(m=(4, 42), T=4.4),
    val=dict(m=(34, 34), T=4.2),
    vertrek=dict(T=3.8),
    omkiepen=dict(T=5.2),
    molen=dict(m=(28, 36), T=4.0),
    allemaal=dict(T=3.2),
    opening=dict(m=(-10, 44), T=6.25),
)[SHOT]
if STAAND and not VELD:
    CFG["m"] = {"opening": (-25, 33), "val": (25, 36), "molen": (20, 50)}[SHOT]
BAN = [(j - 15.5) * 2.6 for j in range(32)]
if VELD:
    WIEK = landschap(
        BAN=BAN, BR=1.15, LN=0.035, WAT=((49, 1.4), (58, 2.2)), BOOM=84, MOL=(60, 68), grasx=None
    )
    licht(energie=6.6, blauw=0.38)
    render_instellingen(0.18)
else:
    WIEK = landschap(
        MOL=CFG["m"],
        grasx={"molen": (-10, 46), "opening": (-30, 14) if STAAND else (-14, 14), "start": (-6, 16)}.get(
            SHOT, (-5, 14)
        ),
    )
    licht((0.62, 0.45, -0.55) if SHOT == "opening" else (0.50, 0.40, -0.62))
    render_instellingen(0.25)
co, cd = camera()
if STAAND:
    sc.render.resolution_x, sc.render.resolution_y = 1080, 1920
    cd.shift_y = -0.05
# ---------- fietsers ----------
laad = lambda n: np.load(EV + n + ".npz")["Q"]
if not VELD:
    OB = {k: obj(k, DEEL[m]) for k, m in ONDER}
    Q = {
        "start": lambda: laad("p1_0020")[:, 843],
        "molen": lambda: laad("p1_0150")[:, 350],
        "opening": lambda: laad("p1_0020")[:, 324],
    }.get(SHOT, lambda: laad("p1_0000")[:, 22])()
    tijd = {
        "stil": lambda s: 0,
        "dichtbij": lambda s: 0,
        "start": lambda s: s - 1.2,
        "val": lambda s: s - 0.6,
        "molen": lambda s: 3 + s,
        "opening": lambda s: s,
    }[SHOT]
else:
    v0 = np.load(EV + "veld_0000.npz")
    orde = np.load(HIER + "/orde.npy")
    QV = (v0 if SHOT != "allemaal" else np.load(EV + "veld_0150.npz"))["Q"]
    r1 = np.random.RandomState(1)
    pl = []
    for rij in range(32):
        ids = orde[rij * 32 : (rij + 1) * 32].copy()
        r1.shuffle(ids)
        pl += [(int(ids[j]), (-(31 - rij) * 4.0, BAN[j])) for j in range(32)]
    tijd = {"vertrek": lambda s: s - 2.8, "omkiepen": lambda s: s - 0.5, "allemaal": lambda s: 3 + s}[SHOT]
    nD = len(ONDER)
    I0 = np.tile([1, 0, 0, 0], (1024 * nD, 1))
    RUIT = strooi(
        "fietsers",
        np.zeros((1024 * nD, 3)),
        I0,
        np.ones((1024 * nD, 3)),
        np.tile(np.arange(nD), 1024),
        [DEEL[m] for _, m in ONDER],
        quat=True,
    )


def zet(s):
    if not VELD:
        q = st(Q, tijd(s))
        for k, m in stand(q).items():
            OB[k].matrix_world = m
    else:
        q = None
        P = np.empty((1024, nD, 3), np.float32)
        RO = np.empty((1024, nD, 4), np.float32)
        SC = np.ones((1024, nD, 3), np.float32)
        for i, (k, p) in enumerate(pl):
            o = stand(st(QV[:, k], tijd(s)), p)
            for j, (n_, _) in enumerate(ONDER):
                a, b, c = o[n_].decompose()
                P[i, j] = a
                RO[i, j] = b
                SC[i, j] = c
        e = RUIT.data
        e.vertices.foreach_set("co", P.ravel())
        e.attributes["ro"].data.foreach_set("value", RO.ravel())
        e.attributes["sc"].data.foreach_set("vector", SC.ravel())
        e.update()
    WIEK(0.5 + s * 0.7)
    return q


def staand(
    s, q
):  # onderwerp tussen 15 en 75 procent van de hoogte; azimut volgt de molen zodat die in beeld blijft
    m = CFG.get("m")
    naar = lambda x, y: math.degrees(math.atan2(m[1] - y, m[0] - x))
    if SHOT == "opening":
        return (q[0] + 0.55, q[1] * 0.9, 0.90), 4.7, naar(q[0] + 2.7, q[1] - 2.8) + 7.5, -4
    if SHOT == "val":
        e = gl(s, 1.5, 2.8)
        return (q[0] + 0.50 + 0.16 * e, -0.1 - 0.35 * e, 0.90 - 0.35 * e), 4.9 - 0.2 * e, 64, -4 - 3 * e
    if SHOT == "molen":
        return (q[0] + 0.52, q[1], 0.92), 4.75, naar(q[0], q[1] - 5) + 5.5 - 1.2 * s, -4
    if SHOT == "omkiepen":
        return (-90 + 1.5 * s, 4, 0), 27 + 1.5 * s, 19, -19
    if SHOT == "allemaal":
        return (-84, 2, 0), 30, 13, -18


def cam(s, q):
    if SHOT == "stil":
        k = ((0.55, 0, 0.86), 4.1 - 0.13 * s, 90, -4)
    elif SHOT == "dichtbij":
        e = gl(s, 0.5, 4.2)
        k = ((-0.42 - 0.06 * e, 0, 0.46 + 0.90 * e), 2.05 - 0.35 * e, 62 + 6 * e, -3)
    elif SHOT == "start":
        k = ((q[0] + 0.28, q[1], 0.82), 3.2, 118, -5)
    elif SHOT == "val":
        e = gl(s, 1.6, 2.8)
        k = ((0.95 + 0.2 * e, -0.25 - 0.35 * e, 0.62 - 0.08 * e), 3.7 + 0.3 * e, 64, -3)
    elif SHOT == "vertrek":
        k = ((-62 + 3 * s, 0, 0), 82 - 3.5 * s, 20, -26)
    elif SHOT == "omkiepen":
        k = ((-84 + 1.5 * s, 4, 0), 42 + 2 * s, 30, -16)
    elif SHOT == "molen":
        k = ((q[0] + 0.55, q[1], 0.98), 5.0, 84 - 3.5 * s, -4)
    elif SHOT == "allemaal":
        k = ((-80, 2, 0), 40, 9, -13)
    else:
        k = ((q[0] + 0.22, q[1] * 0.8, 0.86), 3.7 - 0.04 * s, 136 - 1.5 * s, -5)
    if STAAND:
        k = staand(s, q)
    richt(co, cd, *k, 0.75 if not VELD else 0.35, 1.0 if not VELD else 0.8)


def beeld(k, s, pad):
    sc.frame_set(k)
    cam(s, zet(s))
    sc.render.filepath = pad
    t = time.time()
    bpy.ops.render.render(write_still=True)
    return time.time() - t


if MODE == "kader":  # waar zit de fietser in beeld (0-100, van links en van boven), zonder te renderen
    from bpy_extras.object_utils import world_to_camera_view as wcv

    for k in range(0, round(CFG["T"] * 24), 12):
        q = zet(k / 24)
        cam(k / 24, q)
        bpy.context.view_layer.update()
        P = [wcv(sc, co, o.matrix_world @ v.co) for o in OB.values() for v in list(o.data.vertices)[::7]]
        X = [p.x * 100 for p in P]
        Y = [100 - p.y * 100 for p in P]
        mo = wcv(sc, co, Vector((*CFG["m"], 9.5)))
        print(
            "KADER",
            SHOT,
            k,
            "x %.0f-%.0f y %.0f-%.0f" % (min(X), max(X), min(Y), max(Y)),
            "molen %.0f,%.0f" % (mo.x * 100, 100 - mo.y * 100),
            "q",
            q[:2].round(1),
        )
    sys.exit()
ST = "_staand" if STAAND else ""
if MODE == "still":
    s = float(A[2])
    k = round(s * 24)
    t = []
    for i in range(int(os.environ.get("HERH", "1"))):
        t0 = time.time()
        beeld(
            k + i,
            s + i / 24,
            f"{HIER}/stills/{SHOT}{ST}{os.environ.get('NA', '')}.png"
            if i == 0
            else f"{HIER}/stills/_tmp.png",
        )
        t.append(round(time.time() - t0, 2))
    print("SECONDEN", SHOT, t)
else:
    os.makedirs(f"{HIER}/frames{ST}/{SHOT}", exist_ok=True)
    n = round(CFG["T"] * 24)
    a, b = (int(A[2]), int(A[3])) if len(A) > 3 else (0, n)
    t0 = time.time()
    for k in range(a, b):
        beeld(k, k / 24, f"{HIER}/frames{ST}/{SHOT}/{k:04d}.png")
    print("KLAAR", SHOT, b - a, round(time.time() - t0, 1), "s")
