"""Render the seasonal ASCII desk scenes: python3 scripts/render.py [winter summer monsoon autumn]

A small 3D scene is ray marched, lit, and then drawn with coloured characters.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLS, ROWS, CW, CH = 150, 50, 7, 14
SX, SY = 2, 4  # samples per character
FRAMES, MS = 100, 80
FONT = "/System/Library/Fonts/Menlo.ttc"  # shortcut: macOS font path, change it to render elsewhere
RAMP = " .:-=+*#%@"
EDGES = " .`',:;-_=+*/\\#%@"
BG = np.array([7, 8, 12])
TAU = 2 * np.pi
ASSETS = Path(__file__).resolve().parent.parent / "assets"
V = lambda *a: np.array(a, float)

SKIN, CLOTH = V(0.86, 0.55, 0.38), V(0.15, 0.155, 0.19)
WINDOW = (-1.15, 2.25, 0.30, 2.62)  # x0, x1, y0, y1 on the wall
WALL_Z = -1.7
HEAD_TURN = 0.58  # towards the camera
HEAD_SIZE = 1.04

SEASONS = {
    "winter": dict(drink=V(0.72, 0.40, 0.18), wall=V(0.20, 0.15, 0.24),
                   fill=V(0.50, 0.52, 0.66), back=V(0.35, 0.55, 1.0), lamp=V(1.5, 0.85, 0.40)),
    "summer": dict(drink=V(1.0, 0.62, 0.08), wall=V(0.42, 0.27, 0.16),
                   fill=V(0.82, 0.74, 0.62), back=V(1.2, 0.85, 0.4), lamp=V(0, 0, 0)),
    "monsoon": dict(drink=V(0.72, 0.40, 0.18), wall=V(0.12, 0.20, 0.22),
                    fill=V(0.48, 0.60, 0.62), back=V(0.35, 0.8, 0.8), lamp=V(1.4, 0.85, 0.42)),
    "autumn": dict(drink=V(0.72, 0.40, 0.18), wall=V(0.30, 0.15, 0.13),
                   fill=V(0.66, 0.52, 0.46), back=V(1.2, 0.6, 0.25), lamp=V(1.4, 0.8, 0.35)),
}


# ---------- distance functions ----------
def length(q):
    return np.sqrt((q * q).sum(-1))


def ell(p, c, r):
    q = p - V(*c)
    r = V(*r)
    k = length(q / r)
    return k * (k - 1) / (length(q / r**2) + 1e-9)


def cap(p, a, b, ra, rb):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = b - a
    h = np.clip((p - a) @ ba / (ba @ ba), 0, 1)
    return length(p - a - h[:, None] * ba) - (ra + (rb - ra) * h)


def box(p, c, h, r=0.01):
    q = np.abs(p - V(*c)) - V(*h) + r
    return length(np.maximum(q, 0)) + np.minimum(q.max(-1), 0) - r


def cyl(p, c, r, h, flare=0.0):
    q = p - V(*c)
    dx = np.hypot(q[:, 0], q[:, 2]) - (r + flare * q[:, 1])
    dy = np.abs(q[:, 1]) - h
    return np.minimum(np.maximum(dx, dy), 0) + np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))


def melt(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def yaw(p, origin, a):
    q = p - V(*origin)
    c, s = np.cos(a), np.sin(a)
    return np.stack([q[:, 0] * c - q[:, 2] * s, q[:, 1], q[:, 0] * s + q[:, 2] * c], -1)


def ease(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------- animation ----------
BODY, BODY_TURN = V(-1.30, 0, 0.15), 0.25  # turned towards the laptop
HEAD = BODY + V(0.46 * np.cos(BODY_TURN), 1.42, -0.46 * np.sin(BODY_TURN))
LAPTOP, LAPTOP_YAW = V(-0.24, 0, -0.16), 0.5
AHEAD = V(np.cos(LAPTOP_YAW), 0, -np.sin(LAPTOP_YAW))  # from the keyboard to the screen
ACROSS = V(np.sin(LAPTOP_YAW), 0, np.cos(LAPTOP_YAW))
REST = V(0.40, 0.22, 0.66)
SIP = HEAD + V(0.50 * np.cos(HEAD_TURN), -0.27, 0.50 * np.sin(HEAD_TURN))
HOLD = V(-0.23, -0.05, 0.13)  # palm, seen from the middle of the mug


def typed(t):
    """Share of the code typed so far; it stops while the hand is on the cup."""
    return round((min(t, 0.36) + max(0, t - 0.97)) / 0.39, 9)


def pose(t):
    """Type, reach for the cup, sip, put it back, type again."""
    lift = ease(0.46, 0.58, t) - ease(0.78, 0.88, t)
    reach = ease(0.36, 0.45, t) - ease(0.89, 0.97, t)
    sip = ease(0.57, 0.64, t) - ease(0.72, 0.78, t)
    cup = REST + (SIP - REST) * lift + V(0.10, 0, 0.16) * np.sin(np.pi * lift)

    def on_keys(side, k):
        drift = 0.05 * np.sin(TAU * k * t + side) * (1 - reach)
        return LAPTOP - 0.10 * AHEAD + (0.24 * side + drift) * ACROSS + V(0, 0.17 + 0.03 * np.sin(TAU * 9 * t + side), 0)

    near = on_keys(1, 3)
    near = near + (cup + HOLD + 0.13 * AHEAD - near) * reach + V(0, 0.16, 0) * np.sin(np.pi * reach)
    # Each finger strikes in its own rhythm.
    taps = [[(1 - reach) * max(0, np.sin(TAU * (k * t + 0.37 * i + 0.5 * h))) for i, k in enumerate((13, 17, 11, 19))]
            for h in range(2)]
    return dict(cup=cup, tilt=0.80 * sip, near=near, far=on_keys(-1, 2),
                taps=taps, grab=reach, look=0.30 * (1 - lift) - 0.30 * sip, nod=0.012 * np.sin(TAU * 4 * t) * (1 - reach))


def elbow(s, h, l1, l2, out):
    d = h - s
    n = min(np.sqrt(d @ d), l1 + l2 - 0.01)
    d = d / np.sqrt(d @ d)
    a = (l1**2 - l2**2 + n**2) / (2 * n)
    side = out - (out @ d) * d
    return s + d * a + side / np.sqrt(side @ side) * np.sqrt(max(l1**2 - a**2, 0))




def laptop(p):
    q = yaw(p, LAPTOP, LAPTOP_YAW)
    lid = q - V(0.36, 0.03, 0)
    c, s = np.cos(-0.24), np.sin(-0.24)
    lid = np.stack([lid[:, 0] * c + lid[:, 1] * s, -lid[:, 0] * s + lid[:, 1] * c, lid[:, 2]], -1)
    return q, lid


def scene(p, name, po, t):
    """Every object as (material, distance)."""
    o, head = BODY, HEAD + V(0, po["nod"], 0)
    b = yaw(p, o, BODY_TURN)
    cloth = cap(b, (-0.26, -0.7, 0), (0.12, 0.48, 0), 0.44, 0.37)
    cloth = melt(cloth, ell(b, (0.15, 0.66, 0), (0.27, 0.27, 0.52)), 0.22)
    cloth = melt(cloth, ell(b, (0.20, 0.96, 0), (0.27, 0.15, 0.31)), 0.16)  # fabric bunched at the neck
    q = yaw(p, head, -HEAD_TURN) / HEAD_SIZE
    c, s = np.cos(po["look"]), np.sin(po["look"])
    q = np.stack([q[:, 0] * c - q[:, 1] * s, q[:, 0] * s + q[:, 1] * c, q[:, 2]], -1)
    hood = ell(q, (-0.07, 0.02, 0), (0.41, 0.46, 0.38))
    hood = melt(hood, ell(q, (-0.33, 0.24, 0), (0.20, 0.17, 0.18)), 0.16)  # peak
    face = ell(q, (0.36, -0.04, 0), (0.50, 0.38, 0.31))
    rim = np.maximum(np.abs(hood) - 0.022, np.abs(face) - 0.030) * HEAD_SIZE
    hood = np.maximum(hood, -face)
    cloth = melt(cloth, hood * HEAD_SIZE, 0.06)
    void = ell(q, (-0.02, -0.03, 0), (0.31, 0.37, 0.32)) * HEAD_SIZE
    skin = np.full(len(p), 9.0)
    out = []
    for h, (hand, side) in enumerate(((po["near"], 1), (po["far"], -1))):
        s = o + V(0.24 * np.cos(BODY_TURN) + 0.47 * side * np.sin(BODY_TURN), 0.76,
                  0.47 * side * np.cos(BODY_TURN) - 0.24 * np.sin(BODY_TURN))
        grab = po["grab"] if side == 1 else 0
        grip = hand - 0.13 * AHEAD + V(0, 0.01, 0.03 * grab)
        e = elbow(s, grip, 0.76, 0.76, V(-0.55, -0.55, 0.75 * side))
        cloth = melt(cloth, cap(p, s, e, 0.17, 0.145), 0.08)
        if name == "summer":  # sleeves rolled up
            skin = np.minimum(skin, cap(p, e, grip, 0.11, 0.075))
        else:
            cloth = melt(cloth, cap(p, e, grip + (e - grip) * 0.14, 0.145, 0.10), 0.05)
        skin = np.minimum(skin, ell(yaw(p, grip + 0.04 * AHEAD, LAPTOP_YAW), (0, 0, 0), (0.15, 0.08, 0.135)))
        for i in range(4):
            ahead, across = AHEAD + (V(0.99, 0, -0.1) - AHEAD) * grab, ACROSS + (V(0, 1, 0) - ACROSS) * grab
            root = grip + 0.11 * ahead + (i - 1.5) * (0.072 - 0.012 * grab) * across
            tip = root + (0.15 - 0.02 * grab) * ahead + V(0, 0.055 - 0.13 * po["taps"][h][i] * (1 - grab) - 0.055 * grab, 0)
            skin = np.minimum(skin, cap(p, root, tip, 0.040, 0.033))
    out += [("cloth", cloth), ("skin", skin), ("void", void), ("rim", rim)]
    out.append(("string", np.minimum(cap(b, (0.44, 0.84, 0.10), (0.57, 0.46, 0.15), 0.022, 0.022),
                                     cap(b, (0.38, 0.84, 0.26), (0.47, 0.44, 0.33), 0.022, 0.022))))

    out.append(("desk", box(p, (1.15, -0.09, 0.0), (2.05, 0.08, 1.05), 0.03)))
    q, lid = laptop(p)
    out.append(("metal", box(q, (0, 0.025, 0), (0.38, 0.022, 0.60))))
    out.append(("screen", box(lid, (0, 0.46, 0), (0.018, 0.45, 0.66))))

    c, s = np.cos(po["tilt"]), np.sin(po["tilt"])
    m = p - po["cup"]
    m = np.stack([m[:, 0] * c - m[:, 1] * s, m[:, 0] * s + m[:, 1] * c, m[:, 2]], -1)
    if name == "summer":
        out.append(("cup", cyl(m, (0, 0.05, 0), 0.115, 0.23, 0.12)))
        out.append(("straw", cap(m, (0.02, 0.2, 0), (-0.10, 0.50, 0.0), 0.022, 0.022)))
    else:
        handle = np.hypot(np.hypot(m[:, 0] - 0.20, m[:, 1]) - 0.105, m[:, 2]) - 0.032
        mug = np.maximum(cyl(m, (0, 0, 0), 0.19, 0.20), -cyl(m, (0, 0.14, 0), 0.155, 0.16))
        out.append(("mug", np.minimum(mug, handle)))
        out.append(("chai", cyl(m, (0, 0.06, 0), 0.158, 0.08)))

    if name == "summer":
        f = yaw(p, (1.42, 0.95, -0.25), -0.9)
        rim = np.hypot(np.hypot(f[:, 1], f[:, 2]) - 0.55, f[:, 0]) - 0.03
        a = np.arctan2(f[:, 1], f[:, 2]) + TAU * t * 8 / 3 * 5
        blade = np.maximum(np.abs(f[:, 0] - 0.05 * np.sin(3 * a)) - 0.02,
                           np.maximum(length(f) - 0.48, 0.12 - 0.3 * (np.cos(3 * a) + 0.35))) * 0.5
        stand = np.minimum(cap(p, (1.42, 0, -0.25), (1.42, 0.9, -0.25), 0.05, 0.05), cyl(p, (1.42, 0.03, -0.25), 0.3, 0.03))
        out += [("fan", np.minimum(np.minimum(rim, length(f) - 0.09), stand)), ("blade", blade)]
        for x, z in ((0.98, 0.72), (1.25, 0.62), (1.13, 0.86)):
            out.append(("mango", ell(p, (x, 0.12, z), (0.17, 0.12, 0.12))))
    else:
        j1, j2 = (1.55, 0.75, -0.2), (1.15, 1.22, -0.1)
        arm = np.minimum(cap(p, (1.42, 0, -0.2), j1, 0.03, 0.03), cap(p, j1, j2, 0.03, 0.03))
        out.append(("lamp", np.minimum(arm, cyl(p, (1.42, 0.03, -0.2), 0.22, 0.03))))
        out.append(("shade", np.maximum(cap(p, j2, (1.02, 1.05, 0.0), 0.07, 0.23), -cap(p, (1.06, 1.0, 0), (0.95, 0.8, 0.05), 0.17, 0.22))))
        for i, w in enumerate((0.36, 0.32, 0.27)):
            out.append((f"book{i}", box(p, (1.28 + 0.03 * i, 0.055 + 0.105 * i, 0.32), (w, 0.048, 0.24))))
    if name == "monsoon":
        out.append(("plate", cyl(p, (1.05, 0.02, 0.78), 0.27, 0.018, 0.8)))
        for x, y, z in ((0.95, 0.08, 0.80), (1.11, 0.08, 0.85), (1.06, 0.08, 0.68), (1.04, 0.17, 0.78)):
            out.append(("pakora", length(p - V(x, y, z)) - 0.09 + 0.012 * np.sin(40 * p[:, 0]) * np.sin(40 * p[:, 1])))
    if name == "autumn":
        for x in (0.88, 1.22):
            out.append(("diya", ell(p, (x, 0.05, 0.82), (0.13, 0.06, 0.11))))
            k = 1 + 0.12 * np.sin(TAU * 9 * t + 5 * x)
            out.append(("flame", ell(p, (x + 0.03, 0.17, 0.82), (0.035, 0.085 * k, 0.035))))
    return out


# ---------- colour ----------
def mix(stops, v):
    pos = [s[0] for s in stops]
    return np.stack([np.interp(v, pos, [s[1][i] for s in stops]) for i in range(3)], -1)


RNG = np.random.default_rng(5)
CODE = RNG.random((24, 12))


def code_colour(u, v, t):
    """Syntax-coloured code; the bottom line is typed out, then the page moves up."""
    lines = typed(t) * 24
    shown = np.floor(v * 12).astype(int)
    row = (shown + int(lines)) % 24
    word = np.floor(u * 9).astype(int)
    r = CODE[row, np.clip(word, 0, 11)]
    indent = (CODE[row, 11] * 3).astype(int)
    on = (v * 12 % 1 < 0.7) & (word >= indent) & (word < indent + 3 + CODE[row, 10] * 5) & (u * 9 % 1 < 0.86)
    last, reach = shown >= 11, lines % 1 * 0.9
    on &= ~last | (u < reach)
    pal = np.array([(0.35, 0.95, 0.65), (0.45, 0.75, 1.0), (1.0, 0.60, 0.80), (1.0, 0.85, 0.45)])
    col = np.where(on[:, None], pal[(r * 4).astype(int)], V(0.05, 0.10, 0.20))
    col[last & (u >= reach) & (u < reach + 0.08)] = 1, 1, 1  # cursor
    return col


def hills(x, base, amp, k):
    return base + amp * (np.sin(x * k + 1) + 0.5 * np.sin(x * k * 2.3 + 4) + 0.25 * np.sin(x * k * 5.1))


def lightning(t):
    return max(np.exp(-(((t - 0.30) / 0.02) ** 2)), 0.8 * np.exp(-(((t - 0.36) / 0.015) ** 2)))


def outside(name, x, y, t):
    if name == "winter":
        col = mix([(0.4, (0.20, 0.30, 0.58)), (1.6, (0.09, 0.14, 0.36)), (2.8, (0.03, 0.05, 0.18))], y)
        moon = np.hypot(x - 1.6, y - 2.2)
        col = col + np.exp(-moon[:, None] * 3.5) * V(0.35, 0.40, 0.5)
        col[moon < 0.2] = 1, 0.97, 0.85
        for base, amp, k, c in ((1.45, 0.13, 1.7, (0.36, 0.46, 0.72)), (1.05, 0.10, 2.6, (0.70, 0.80, 0.98))):
            col[y < hills(x, base, amp, k)] = c
        for tx, h in ((0.35, 0.9), (0.95, 0.65), (1.95, 1.0)):
            d = y - 0.85
            tree = (d > 0) & (d < h) & (np.abs(x - tx) < (h - d) * 0.38 * (0.65 + 0.35 * ((d * 5) % 1 < 0.6)))
            col[tree] = 0.08, 0.26, 0.28
            col[tree & ((d * 5) % 1 > 0.62)] = 0.75, 0.88, 1.0
    elif name == "summer":
        col = mix([(0.5, (1.0, 0.72, 0.36)), (1.5, (0.95, 0.74, 0.42)), (2.2, (0.45, 0.68, 0.80)), (2.8, (0.18, 0.50, 0.85))], y)
        sun = np.hypot(x - 0.05, y - 2.38)
        rays = 0.5 + 0.5 * np.sin(np.arctan2(y - 2.38, x - 0.05) * 12 + TAU * t)
        col = col + (np.exp(-sun * 2.6) * (0.4 + 0.6 * rays))[:, None] * V(0.7, 0.4, 0.05)
        col[sun < 0.27] = 1, 0.98, 0.7
        wob = 0.02 * np.sin(y * 30 + TAU * 3 * t)
        col[y < hills(x + wob, 1.2, 0.10, 2)] = 0.72, 0.46, 0.20
        col[y < hills(x + wob, 0.9, 0.05, 3)] = 0.86, 0.62, 0.26
        col[(np.abs(x - 1.85) < 0.07) & (y < 1.7)] = 0.35, 0.20, 0.10
        for cx, cy, r in ((1.85, 1.95, 0.42), (1.5, 1.75, 0.28), (2.2, 1.7, 0.3)):
            leaf = np.hypot(x - cx - 0.02 * np.sin(TAU * t), y - cy) + 0.05 * np.sin(x * 40) * np.sin(y * 40) < r
            col[leaf] = 0.14, 0.45, 0.13
        for cx, cy in ((1.45, 1.55), (1.75, 1.62), (2.05, 1.42), (1.65, 1.95)):
            col[np.hypot((x - cx - 0.02 * np.sin(TAU * t)) * 1.3, y - cy) < 0.075] = 1.0, 0.72, 0.1
    elif name == "monsoon":
        swirl = np.sin(x * 2 + np.sin(y * 5) + TAU * t) * np.sin(y * 6 + np.sin(x * 3 - TAU * t))
        col = mix([(0.5, (0.32, 0.46, 0.46)), (1.6, (0.20, 0.30, 0.34)), (2.8, (0.09, 0.14, 0.19))], y)
        col = col * (1 + 0.35 * swirl[:, None])
        flash = lightning(t)
        col = col + flash * V(0.32, 0.36, 0.5)
        bolt = 1.25 + 0.10 * np.sin(y * 13) + 0.05 * np.sin(y * 31)
        if flash > 0.25:
            col[(np.abs(x - bolt) < 0.03) & (y > 1.35)] = 1, 1, 0.9
        for base, amp, k, c in ((1.40, 0.16, 1.8, (0.12, 0.34, 0.27)), (1.05, 0.10, 2.7, (0.16, 0.52, 0.24))):
            col[y < hills(x, base, amp, k)] = c
        col[(np.abs(x - 0.45 - 0.01 * np.sin(y * 20 + TAU * 4 * t)) < 0.035) & (y < 1.5) & (y > 0.9)] = 0.85, 0.95, 1
    else:
        col = mix([(0.5, (1.0, 0.55, 0.22)), (1.5, (0.80, 0.30, 0.32)), (2.8, (0.22, 0.13, 0.36))], y)
        sun = np.hypot(x - 1.02, y - 1.40)
        col = col + np.exp(-sun[:, None] * 2.5) * V(0.5, 0.3, 0.05)
        col[sun < 0.27] = 1, 0.85, 0.45
        col[y < hills(x, 1.28, 0.11, 1.9)] = 0.42, 0.17, 0.24
        col[y < hills(x, 0.95, 0.07, 2.8)] = 0.62, 0.30, 0.10
        col[(np.abs(x + 0.05 - 0.1 * (y - 1)) < 0.05) & (y < 2)] = 0.20, 0.10, 0.08
        for cx, cy, r in ((0.05, 2.1, 0.42), (-0.35, 1.9, 0.33), (0.4, 1.9, 0.27)):
            leaf = np.hypot(x - cx - 0.02 * np.sin(TAU * t), y - cy) + 0.06 * np.sin(x * 33) * np.sin(y * 37) < r
            col[leaf] = 0.95, 0.48, 0.10
    return col


def wall(name, x, y, t):
    """Wall, window frame and view. Returns colour and where the open view is."""
    x0, x1, y0, y1 = WINDOW
    col = SEASONS[name]["wall"] * 0.3 * (0.75 + 0.12 * np.sin(x * 9))[:, None]
    inside = (x > x0) & (x < x1) & (y > y0) & (y < y1)
    edge = np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y))
    bars = (np.abs(x - (x0 + x1) / 2) < 0.045) | (np.abs(y - 2.05) < 0.035)
    view = inside & (edge > 0.09) & ~bars
    col[inside & ~view] = V(0.30, 0.20, 0.14)
    if view.any():
        col[view] = outside(name, x[view], y[view] + 0.32, t)
    if name == "winter":  # fairy lights
        for i, lx in enumerate(np.linspace(-2.3, 2.6, 15)):
            ly = 2.28 - 0.16 * abs(np.sin(i * np.pi / 3.5))
            d = np.hypot(x - lx, y - ly)
            glow = 0.55 + 0.45 * np.sin(TAU * 2 * t + i * 2.1)
            c = (V(1, 0.75, 0.3), V(1, 0.35, 0.35), V(0.4, 0.9, 0.7))[i % 3]
            col = col + (np.exp(-((d / 0.09) ** 2)) * glow)[:, None] * c * 1.3
            view = view & (d > 0.1)
    if name == "autumn":  # akash kandil
        sway = 0.05 * np.sin(TAU * t)
        lx, ly = x - 1.55 - sway * (2.6 - y), y - 1.72
        body = np.abs(lx) / 0.30 + np.abs(ly) / 0.36 < 1
        tails = (ly < -0.25) & (ly > -0.80) & (np.abs(lx) < 0.17) & (np.sin(lx * 55 + 2 * np.sin(ly * 9 + TAU * 2 * t)) > 0)
        glow = np.exp(-np.hypot(lx, ly) * 4) * (0.6 + 0.08 * np.sin(TAU * 3 * t))
        col = col + glow[:, None] * V(1, 0.55, 0.15)
        col[(np.abs(lx) < 0.012) & (ly > 0.3) & (y < y1)] = 0.7, 0.6, 0.5
        col[tails] = 1.0, 0.45, 0.55
        star = np.abs(np.abs(lx) / 0.30 + np.abs(ly) / 0.36 - 0.62) < 0.1
        col[body] = 1.0, 0.42, 0.10
        col[body & star] = 1.0, 0.92, 0.45
        view = view & ~body & ~tails
    return col, view


MATS = dict(straw=V(0.95, 0.35, 0.40), rim=V(0.30, 0.31, 0.36), chai=V(0.80, 0.42, 0.16), string=V(0.95, 0.92, 0.88), skin=SKIN, void=V(0, 0, 0), desk=V(0.46, 0.27, 0.16), metal=V(0.30, 0.33, 0.42),
            fan=V(0.80, 0.84, 0.88), blade=V(0.35, 0.65, 0.85), mango=V(1.0, 0.62, 0.10), lamp=V(0.65, 0.62, 0.58),
            shade=V(0.85, 0.40, 0.20), book0=V(0.20, 0.45, 0.70), book1=V(0.80, 0.70, 0.35), book2=V(0.35, 0.60, 0.40),
            plate=V(0.85, 0.88, 0.90), pakora=V(0.85, 0.50, 0.14), diya=V(0.72, 0.32, 0.16), flame=V(1, 0.8, 0.3))

# ---------- camera ----------
EYE, PITCH, SPAN = V(-0.22, 2.50, 6.05), -0.245, 0.312
_u = ((np.arange(COLS * SX) + 0.5) / (COLS * SX) * 2 - 1) * SPAN
_v = -((np.arange(ROWS * SY) + 0.5) / (ROWS * SY) * 2 - 1) * SPAN * ROWS * CH / (COLS * CW)
_U, _W = np.meshgrid(_u, _v)
RAYS = np.stack([_U, _W * np.cos(PITCH) + np.sin(PITCH), _W * np.sin(PITCH) - np.cos(PITCH)], -1).reshape(-1, 3)
RAYS /= length(RAYS)[:, None]


def project(p):
    d = np.asarray(p) - EYE
    depth = -d[2] * np.cos(PITCH) + d[1] * np.sin(PITCH)
    up = d[1] * np.cos(PITCH) + d[2] * np.sin(PITCH)
    return ((0.5 - up / depth / (SPAN * ROWS * CH / (COLS * CW)) / 2) * ROWS, (0.5 + d[0] / depth / SPAN / 2) * COLS)


def shade(name, t):
    cfg, po = SEASONS[name], pose(t)
    dist = lambda p: np.min([d for _, d in scene(p, name, po, t)], 0)
    far = (WALL_Z - EYE[2]) / RAYS[:, 2]
    depth = np.full(len(RAYS), 3.8)
    live = np.arange(len(RAYS))
    hit = np.zeros(len(RAYS), bool)
    for _ in range(70):
        d = dist(EYE + RAYS[live] * depth[live, None])
        depth[live] += d * 0.9
        hit[live[d < 0.004]] = True
        live = live[(d >= 0.004) & (depth[live] < far[live])]
        if not len(live):
            break
    w = EYE + RAYS * far[:, None]
    rgb, view = wall(name, w[:, 0], w[:, 1], t)
    view &= ~hit

    p = EYE + RAYS[hit] * depth[hit, None]
    parts = scene(p, name, po, t)
    which = np.argmin([d for _, d in parts], 0)
    e = 0.004
    k = np.array([(1, -1, -1), (-1, -1, 1), (-1, 1, -1), (1, 1, 1)], float)
    n = sum(kk * dist(p + e * kk)[:, None] for kk in k)
    n /= length(n)[:, None] + 1e-9
    ao = np.clip(0.35 + dist(p + n * 0.16) / 0.16 * 0.65, 0.3, 1)[:, None]

    albedo, glow = np.zeros_like(p), np.zeros_like(p)
    for i, (mat, _) in enumerate(parts):
        s = which == i
        q = p[s]
        if mat == "cloth":
            c = np.tile(CLOTH, (len(q), 1))
            c *= (0.93 + 0.10 * np.sin(q[:, 1] * 34 + 5 * np.sin(q[:, 0] * 6)))[:, None]  # folds
        elif mat == "screen":
            _, lid = laptop(q)
            c = np.tile(V(0.25, 0.27, 0.32), (len(q), 1))
            on = (lid[:, 0] < -0.01) & (np.abs(lid[:, 2]) < 0.61) & (np.abs(lid[:, 1] - 0.46) < 0.40)
            g = np.zeros_like(q)
            g[on] = code_colour((lid[on, 2] + 0.61) / 1.22, (0.86 - lid[on, 1]) / 0.8, t)
            glow[s] = g
        elif mat == "metal":  # backlit keys
            k, _ = laptop(q)
            c = np.tile(MATS[mat], (len(q), 1))
            keys = (k[:, 0] > -0.12) & (k[:, 0] < 0.30) & (np.abs(k[:, 2]) < 0.54) & (k[:, 1] > 0.035)
            lit = keys & ((k[:, 0] + 0.12) / 0.14 % 1 < 0.66) & ((k[:, 2] + 0.54) / 0.135 % 1 < 0.70)
            c[keys] = 0.04, 0.05, 0.08
            glow[s] = lit[:, None] * V(0.30, 0.80, 1.0)
        elif mat == "cup":
            h = (q - po["cup"])[:, 1]
            c = np.where((h < 0.10)[:, None], cfg["drink"], V(0.85, 0.90, 0.92))
            glow[s] = c * 0.42
        elif mat == "mug":  # cream enamel with a coloured band
            h = (q - po["cup"])[:, 1]
            c = np.where((np.abs(h + 0.04) < 0.045)[:, None], V(1.0, 0.32, 0.20), V(1.0, 0.94, 0.82))
            glow[s] = c * 0.7
        elif mat == "desk":
            c = MATS[mat] * (0.9 + 0.16 * np.sin(q[:, 2] * 26 + 2 * np.sin(q[:, 0] * 3)))[:, None]
        else:
            c = np.tile(MATS[mat], (len(q), 1))
            glow[s] += c * dict(flame=1, string=0.45, rim=0.55, chai=0.9, skin=0.38, straw=0.4).get(mat, 0)
        albedo[s] = c

    def point(pos, colour, reach):
        d = V(*pos) - p
        r = length(d)[:, None]
        return np.clip((d / r * n).sum(-1), 0, 1)[:, None] * colour / (1 + (r / reach) ** 2)

    sun = lambda d: np.clip(n @ (V(*d) / np.linalg.norm(d)), 0, 1)[:, None]
    light = 0.42 * cfg["fill"] * (0.30 + 0.85 * sun((-0.35, 0.75, 0.75)))
    back = cfg["back"] * (1 + (2 * lightning(t) if name == "monsoon" else 0))
    light = light + back * 0.9 * sun((0.35, 0.55, -0.75))
    light = light + point(LAPTOP + V(0.05, 0.60, 0.12), V(0.55, 1.15, 1.5), 1.1)
    light = light + point((0.95, 0.85, 0.15), cfg["lamp"] * 0.5, 0.6)
    if name == "autumn":
        light = light + point((1.05, 0.3, 0.95), V(1.4, 0.7, 0.2), 0.45)
    # Window light catches the edges, so black cloth still stands out from a dark room.
    cloth = np.isin(which, [i for i, (mat, _) in enumerate(parts) if mat in ("cloth", "rim")])[:, None]
    facing = np.clip(-(n * RAYS[hit]).sum(-1), 0, 1)[:, None]
    toward = 0.35 + 0.65 * np.clip(n @ V(0.8, 0.6, 0), 0, 1)[:, None]
    glow += cloth * ((1 - facing) ** 1.7 * toward * back * 1.25 + CLOTH * 0.35)
    rgb[hit] = albedo * light * ao * 1.25 + glow
    return np.clip(rgb, 0, 1.4), view, po


# ---------- things that move in front of the picture ----------
def weather(name, t, put):
    rng = np.random.default_rng(3)
    count = dict(winter=150, summer=0, monsoon=230, autumn=26)[name]
    for _ in range(count):
        x, y, near, ph = rng.random() * COLS, rng.random(), rng.random(), rng.random() * TAU
        # n copies spaced 1/n apart each move 1/n per loop, so any speed still loops.
        if name == "monsoon":
            row = (y + t * (9 + int(near * 5))) % 1 * ROWS
            put(row, x - row * 0.35, "/", V(200, 235, 245) * (0.65 + 0.35 * near))
            continue
        n = 1 if near > 0.6 else 2
        for k in range(n):
            row, a = (y + (k + t) / n) % 1 * ROWS, TAU * (t + k / n) + ph
            if name == "winter":
                put(row, x + 1.8 * np.sin(a), "*" if near > 0.6 else "o" if near > 0.4 else "+" if near > 0.2 else ".",
                    V(255, 255, 255) * (0.8 + 0.2 * near))
            else:
                put(row, x + 5 * np.sin(a), "~/|\\"[int(a / TAU * 8) % 4],
                    (V(255, 190, 60), V(255, 120, 50), V(240, 80, 50))[int(near * 9) % 3])
    if name == "summer":  # birds
        for i in range(3):
            put(9 + 2 * i + np.sin(TAU * 2 * t + i), (t * COLS + i * 5) % COLS, "v" if (t * 24 + i) % 2 < 1 else "-", V(60, 45, 50))


def steam(t, po, put):
    row, col = project(po["cup"] + V(0.06, 0.2, 0))
    for k in range(9):
        a = (t * 4 + k / 9) % 1
        put(row - 1 - a * 9, col + (1 + 2 * a) * np.sin(a * 7 + k * 2.1), "~(')"[k % 4], V(255, 250, 240) * (1 - 0.6 * a))


def atlas():
    font = ImageFont.truetype(FONT, 12, index=1)
    out = {}
    for ch in map(chr, range(32, 127)):
        im = Image.new("L", (CW, CH))
        ImageDraw.Draw(im).text((CW / 2, 11), ch, 255, font, anchor="ms")
        out[ch] = np.asarray(im) / 255
    return out


ATLAS = atlas()
# Average ink in each part of the cell, so a character can follow the edges inside it.
_inks = np.stack([np.asarray(Image.fromarray((ATLAS[c] * 255).astype("uint8")).resize((SX, SY), Image.Resampling.BOX)) / 255
                  for c in EDGES])
INKS = _inks.reshape(len(EDGES), -1) / np.sort(_inks.mean((1, 2)))[-1]


def frame(job):
    name, t = job
    rgb, view, po = shade(name, t % 1)
    rgb = rgb.reshape(ROWS, SY, COLS, SX, 3).transpose(0, 2, 1, 3, 4).reshape(ROWS, COLS, -1, 3)
    view = view.reshape(ROWS, SY, COLS, SX).mean((1, 3)) > 0.8
    lum = np.clip(rgb.max(-1), 0, 1) ** 0.8
    edge = np.array(list(EDGES))[((lum[:, :, None] - INKS) ** 2).sum(-1).argmin(-1)]
    flat = np.array(list(RAMP))[np.minimum((lum.mean(-1) * len(RAMP)).astype(int), len(RAMP) - 1)]
    chars = np.where(lum.std(-1) > 0.13, edge, flat)
    mean = np.clip(rgb.mean(2), 0, 1)
    peak = mean.max(-1, keepdims=True) + 1e-6
    ink = mean / peak * np.clip(0.28 + 0.95 * peak**0.75, 0, 1) * 255

    def put(row, col, ch, colour, mask=view):
        r, c = int(row), int(col)
        if 0 <= r < ROWS and 0 <= c < COLS and mask[r, c]:
            chars[r, c], ink[r, c] = ch, colour

    weather(name, t % 1, put)
    if name != "summer":
        steam(t % 1, po, lambda *a: put(*a, mask=np.ones_like(view)))
    label = f"  DEVDATTA RANE // {name.upper()} // PUNE  "
    start = (COLS - len(label)) // 2
    chars[-2, start : start + len(label)] = list(label)
    ink[-2, start : start + len(label)] = 235, 235, 240
    back = BG + mean * 255 * 0.26  # faint cell tint keeps shapes solid
    back[-2, start : start + len(label)] = BG
    glyph = np.stack([ATLAS[c] for c in chars.ravel()]).reshape(ROWS, COLS, CH, CW, 1)
    img = back[:, :, None, None] + (ink - back)[:, :, None, None] * glyph
    return np.clip(img, 0, 255).astype("uint8").transpose(0, 2, 1, 3, 4).reshape(ROWS * CH, COLS * CW, 3)


def render(name, pool):
    # The extra frame at t=1 must equal the first, or the loop would jump.
    arrays = pool.map(frame, [(name, i / FRAMES) for i in range(FRAMES + 1)], chunksize=2)
    assert np.array_equal(arrays.pop(), arrays[0]), "loop does not close"
    frames = [Image.fromarray(a) for a in arrays]
    sheet = Image.fromarray(np.concatenate(arrays[:: FRAMES // 5]))
    palette = sheet.quantize(128)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    path = ASSETS / f"{name}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=MS, loop=0,
                   optimize=True)  # stores only the pixels that change
    size = path.stat().st_size / 1e6
    print(f"{path.name}: {size:.2f} MB")
    assert size < 5, "GIF is over 5 MB"


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    with Pool() as pool:
        for season in sys.argv[1:] or SEASONS:
            render(season, pool)
