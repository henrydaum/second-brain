"""Second Brain Display: the logo lettering's rules, carried to a whole alphabet.

Measured from the logotype (px, cap 302 = 700 units): stem 54 = 125, hairline 19 = 44, counter 88 = 204,
x-height 231 = 535. Outer corners are square on a stem and round on a bowl, counters are stadiums, and where two
letters meet, the notch between them is filled to a circle about 74 units in radius (the join).
"""
from collections import defaultdict
from pathlib import Path as File
import pathops
from shapely.geometry import Polygon, box as rect
from shapely.affinity import translate
from shapely.ops import unary_union
from pathops import Path, PathOp, op, LineCap, LineJoin
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString

HERE = File(__file__).resolve().parent
WEB = HERE.parent / "plugins/http/web/kit/v1/fonts/second-brain-display.woff2"      # the pages' copy

S, H, C, X, CAP, DESC = 125, 44, 204, 535, 700, -200
RO, RI, RJ = 143, 102, 74            # bowl, counter, join
W = S + C + S                        # 454
K = 0.5523


# --- shapes -----------------------------------------------------------------------------------------------------
def rr(x0, y0, x1, y1, r=0, tl=None, tr=None, br=None, bl=None):
    tl, tr, br, bl = [r if v is None else v for v in (tl, tr, br, bl)]
    p = Path(); n = p.getPen()
    k = 1 - K
    n.moveTo((x0, y0 + bl)); n.lineTo((x0, y1 - tl))
    if tl: n.curveTo((x0, y1 - tl * k), (x0 + tl * k, y1), (x0 + tl, y1))
    n.lineTo((x1 - tr, y1))
    if tr: n.curveTo((x1 - tr * k, y1), (x1, y1 - tr * k), (x1, y1 - tr))
    n.lineTo((x1, y0 + br))
    if br: n.curveTo((x1, y0 + br * k), (x1 - br * k, y0), (x1 - br, y0))
    n.lineTo((x0 + bl, y0))
    if bl: n.curveTo((x0 + bl * k, y0), (x0, y0 + bl * k), (x0, y0 + bl))
    n.closePath()
    return p


def poly(*pts):
    p = Path(); n = p.getPen(); n.moveTo(pts[0])
    for q in pts[1:]: n.lineTo(q)
    n.closePath(); return p


def ell(cx, cy, rx, ry=None):
    ry = rx if ry is None else ry
    p = Path(); n = p.getPen(); a, b = rx * K, ry * K
    n.moveTo((cx - rx, cy)); n.curveTo((cx - rx, cy + b), (cx - a, cy + ry), (cx, cy + ry))
    n.curveTo((cx + a, cy + ry), (cx + rx, cy + b), (cx + rx, cy)); n.curveTo((cx + rx, cy - b), (cx + a, cy - ry), (cx, cy - ry))
    n.curveTo((cx - a, cy - ry), (cx - rx, cy - b), (cx - rx, cy)); n.closePath(); return p


def add(*ps):
    out = ps[0]
    for p in ps[1:]: out = op(out, p, PathOp.UNION)
    return out


def cut(p, *qs):
    for q in qs: p = op(p, q, PathOp.DIFFERENCE)
    return p


def both(a, b): return op(a, b, PathOp.INTERSECTION)


def move(p, dx=0, dy=0, sx=1, sy=1): return p.transform(sx, 0, 0, sy, dx, dy)


def turn(p, w, h): return p.transform(-1, 0, 0, -1, w, h)     # half a turn inside a w x h box


def shape(p):                         # a Path as a shapely polygon, its curves flattened
    q = Path(p); q.convertConicsToQuads(0.25); q.simplify(fix_winding=True)
    rings, cur = [], []
    for verb, pts in q.segments:
        if verb == "moveTo": cur = [pts[0]]
        elif verb == "lineTo": cur.append(pts[0])
        elif verb == "qCurveTo":
            ctrl, end = list(pts[:-1]), pts[-1]
            for n, c in enumerate(ctrl):
                e = end if n == len(ctrl) - 1 else ((c[0] + ctrl[n + 1][0]) / 2, (c[1] + ctrl[n + 1][1]) / 2); a = cur[-1]
                cur += [tuple((1 - t) ** 2 * a[k] + 2 * t * (1 - t) * c[k] + t * t * e[k] for k in (0, 1)) for t in [x / 10 for x in range(1, 11)]]
        elif verb == "curveTo":
            a = cur[-1]; b, c, e = pts
            cur += [tuple((1 - t) ** 3 * a[k] + 3 * t * (1 - t) ** 2 * b[k] + 3 * t * t * (1 - t) * c[k] + t ** 3 * e[k] for k in (0, 1)) for t in [x / 14 for x in range(1, 15)]]
        elif cur: rings.append(cur); cur = []
    out = Polygon()
    for r in rings:                    # even-odd: a counter inside a letter is a hole
        if len(r) > 2: out = out.symmetric_difference(Polygon(r).buffer(0))
    return out


def unshape(s):
    p = Path(); n = p.getPen()
    for g in getattr(s, "geoms", [s]):
        if g.geom_type != "Polygon" or g.area < 40: continue
        for r in [g.exterior, *g.interiors]:
            c = list(r.simplify(0.35).coords)[:-1]
            if len(c) < 3: continue
            n.moveTo(c[0]); [n.lineTo(q) for q in c[1:]]; n.closePath()
    return p


def mouths(s, d):                      # (the letter walled up on its right, d = 1, or left, d = -1; the openings alone)
    x0, y0, x1, y1 = s.bounds; ys = [y0 + 2 + 4 * k for k in range(int((y1 - y0) / 4))]; f = []
    for y in ys:
        q = s.intersection(rect(x0 - 9, y - .1, x1 + 9, y + .1)); f.append(None if q.is_empty else q.bounds[2] if d > 0 else -q.bounds[0])
    low = -1e9; f = [low if v is None else v for v in f]
    up = [max(f[:k + 1]) for k in range(len(f))]; down = [max(f[k:]) for k in range(len(f))]
    walls = [rect(*(lambda p, q: (min(p, q), y - 2.1, max(p, q), y + 2.1))(d * (v - 20), d * w)) for y, v, w in zip(ys, f, map(min, up, down)) if v > low and w - v > 40]
    if not walls: return s, Polygon()
    o = unary_union(walls); return s.union(o), o


def shut(s, r): return s.buffer(r, quad_segs=24).buffer(-r, quad_segs=24)
def close(p, r):                      # fill every notch a disc of radius r cannot enter: her joins
    a = shape(p); return unshape(a.union(shut(a, r)))


def box(p): return p.bounds


# --- parts ------------------------------------------------------------------------------------------------------
def bowl(h=X, w=W, **k): return rr(0, 0, w, h, RO, **k)
def hole(y0, y1, w=W, r=RI, **k): return rr(S, y0, w - S, y1, min(r, (y1 - y0) / 2), **k)
def stem(x=0, y0=0, y1=X): return rr(x, y0, x + S, y1)
def dip(x, y): return ell(x, y + 58, 62, 72)                    # the shallow scoop beside a stem, as over her n


def arch(h=X, w=W, top=X):
    p = cut(rr(0, 0, w, top, RO, tl=0, bl=0, br=0), rr(S, -9, w - S, top - H, RI, bl=0, br=0))
    return cut(p, dip(S + 42, top))


def hooked(h, w=W, top=True, bottom=True):                     # c, C, G: a bowl whose right side is two thin hooks
    p = cut(rr(0, 0, w, h, RO), rr(S, H, w - H, h - H, RI + 8))
    gap0 = 128 if bottom else -9
    return cut(p, rr(w - S - 40, gap0, w + 9, h - 128 if top else h + 9))


def foot(w, term):                                             # a stem's end turned right into a thin hook, 260 high
    r = min(RI, (w - H - S) / 2)
    return cut(rr(0, 0, w, 260, r + 40, tl=0, tr=0), rr(S, H, w - H, 270, r, tl=0, tr=0), rr(S, term, w + 9, 270))


def tail(w=280, y1=X, term=112): return add(foot(w, term), rr(0, 200, S, y1))


def top_hook(w, h, base=0, term=122):                          # f, r: the same at the top
    return add(move(foot(w, term), 0, h, 1, -1), rr(0, base, S, h - 200))


def ess(h):                                                    # her S is the same after half a turn; the s is it, lower
    top, mid = 19, 302 - 38
    def Y(y):                                                  # px from the top of the S, as units up from the baseline
        k = CAP / 302
        inner = h - 2 * H
        return h - y * k if y <= top else (302 - y) * k if y >= 302 - top else H + (302 - top - y) / mid * inner
    def P(x, y): return (x * 2.318, Y(y))
    p = Path(); n = p.getPen()
    half = [((159, 55),), ((140, 55),), ((135, 30), (121, 19), (98, 19)), ((71, 19), (54, 36), (54, 63)), ((54, 76), (58, 84), (66, 93)),
            ((142, 179),), ((155, 194), (159, 205), (159, 221))]
    pts = half + [((159, 280), (134, 302), (98, 302)), ((62, 302),), ((26, 302), (5, 285), (0, 247))] + [tuple((159 - x, 302 - y) for x, y in s) for s in half[1:]] \
        + [((0, 22), (25, 0), (61, 0)), ((97, 0),), ((133, 0), (154, 17), (159, 55))]
    n.moveTo(P(*pts[0][0]))
    for s in pts[1:]:
        if len(s) == 1: n.lineTo(P(*s[0]))
        else: n.curveTo(*[P(*q) for q in s])
    n.closePath()
    return op(p, p, PathOp.UNION)


def pinch(y0, y1, x=0):                                        # the neck between her i and its dot
    m, r = (y0 + y1) / 2, (y1 - y0) / 2
    return [ell(x - 6, m, 60, r), ell(x + S + 6, m, 60, r)]


def dotted(y0): return cut(rr(0, y0, S, CAP + 30), *pinch(X + 12, CAP - 42))


def bar(x0, x1, y, t=H): return rr(x0, y, x1, y + t)
def soft(p, r=22): return close(p, r)                         # a drawn crotch is never sharp


def glyphs():
    g = {}
    # lower case -----------------------------------------------------------------------------------------------
    o = cut(bowl(), hole(H, X - H)); g["o"] = o
    e = cut(bowl(), hole(290, X - H, r=88), rr(S, H, W - H, 246, 92, tl=76, tr=0), rr(W - S - 9, 128, W + 9, 246)); g["e"] = e
    a = cut(rr(0, 0, W, X, RO, br=0), rr(S, H, W - S, 246, 92), rr(H, 290, W - S, X - H, 92, br=76, bl=0), rr(-9, 290, S + 9, X - 128))
    g["a"] = cut(a, dip(W - S - 42, -116))
    g["c"] = hooked(X, 410)
    d = cut(rr(0, 0, W, X, RO, tr=0, br=0), hole(H, X - H))
    g["d"] = cut(close(add(d, stem(W - S, 0, CAP)), RJ), dip(W - S - 42, -116), hole(H, X - H))
    g["b"] = cut(close(add(move(d, W, 0, -1, 1), stem(0, 0, CAP)), RJ), dip(S + 42, -116), hole(H, X - H))
    g["p"] = cut(close(add(move(d, W, 0, -1, 1), stem(0, DESC, X)), RJ), dip(S + 42, X), hole(H, X - H))
    g["q"] = cut(close(add(d, stem(W - S, DESC, X)), RJ), dip(W - S - 42, X), hole(H, X - H))
    under = cut(rr(0, DESC, W, 60, RO, tl=0, tr=0), rr(H, DESC + H, W - S, 70, RI, tl=0, tr=0), rr(-9, DESC + 112, W - S, 70))
    g["g"] = cut(add(cut(close(d, 1), dip(W - S - 42, X)), cut(under, rr(-9, -9, W - S, 70)), stem(W - S, -50, X)), hole(H, X - H))
    n = arch(); g["n"] = n
    g["h"] = cut(close(add(cut(rr(0, 0, W, X, RO, tl=0, bl=0, br=0), rr(S, -9, W - S, X - H, RI, bl=0, br=0)), stem(0, 0, CAP)), RJ),
                 rr(S, -99, W - S, X - H, RI, bl=0, br=0))
    m1 = arch(w=S * 2 + 160); g["m"] = add(m1, move(m1, S + 160)); g["m"] = add(cut(g["m"], dip(S * 2 + 160 + 42, X)))
    g["u"] = turn(n, W, X); g["w"] = turn(g["m"], S * 3 + 320, X)
    g["r"] = cut(top_hook(330, X), dip(S + 30, X))
    i = add(rr(0, 0, S, X), dotted(X - 60)); g["i"] = i
    g["j"] = move(add(rr(200, -60, 200 + S, X), move(dotted(X - 60), 200),
                      cut(rr(0, DESC, 200 + S, 60, 118, tl=0, tr=0), rr(H - 8, DESC + H, 200, 70, 84, tl=0, tr=0), rr(-9, DESC + 112, 200, 70))), 0)
    g["l"] = tail(270, CAP)
    g["t"] = add(soft(add(rr(70, 200, 70 + S, CAP - 60), bar(0, 330, X - H)), 30), move(tail(286, 400), 70))
    g["f"] = add(soft(add(rr(70, 0, 70 + S, 600), bar(0, 330, X - H)), 30), move(top_hook(300, CAP, term=100), 70))
    g["s"] = ess(X)
    g["v"] = soft(add(poly((0, X), (134, X), (290, 0), (160, 0)), poly((384, X), (432, X), (290, 0), (230, 0))), 40)
    g["y"] = add(cut(turn(n, W, X), rr(-9, -9, 0, 0)), stem(W - S, -50, X), cut(under, rr(-9, -9, W - S, 70)))
    g["x"] = soft(add(poly((0, X), (142, X), (440, 0), (298, 0)), poly((372, X), (424, X), (68, 0), (16, 0))), 40)
    g["z"] = soft(add(bar(10, 420, X - H), bar(0, 424, 0), poly((276, X), (420, X), (144, 0), (0, 0))), 26)
    g["k"] = soft(add(stem(0, 0, CAP), poly((360, X), (414, X), (170, 222), (S, 222), (S, 262)), poly((170, 300), (240, 345), (440, 0), (296, 0))), 34)
    # capitals ---------------------------------------------------------------------------------------------------
    B = cut(rr(0, 0, W, CAP, RO, tl=0, bl=0), rr(S, H, W - S, 328, RI, tl=76, bl=76), rr(S, 372, W - S, CAP - H, RI, tl=76, bl=76))
    g["B"] = cut(B, ell(W + 34, 350, 62, 46))
    D = lambda w=W + 30: cut(rr(0, 0, w, CAP, 170, tl=0, bl=0), rr(S, H, w - S, CAP - H, 112, tl=76, bl=76)); g["D"] = D()
    O = cut(rr(0, 0, W + 30, CAP, 170), rr(S, H, W + 30 - S, CAP - H, 117)); g["O"] = O
    g["Q"] = add(O, poly((250, 170), (330, 170), (500, -96), (404, -96)))
    g["C"] = hooked(CAP, W)
    g["G"] = add(cut(hooked(CAP, W + 10), rr(W + 10 - S, 0, W + 99, 300)), cut(rr(200, 0, W + 10, 330, RO, tl=0, tr=0, br=0), rr(190, H, W + 10 - S, 286, RI, tl=0, tr=0, bl=0)))
    g["P"] = cut(rr(0, 270, W, CAP, RO, tl=0, bl=0), rr(S, 314, W - S, CAP - H, RI, tl=76, bl=76)); P = g["P"]
    g["P"] = add(P, stem(0, 0, 400))
    g["R"] = soft(add(g["P"], poly((190, 314), (300, 314), (470, 0), (326, 0))), 34)
    g["A"] = cut(rr(0, 0, W, CAP, RO + 20, bl=0, br=0), rr(S, 300, W - S, CAP - H, RI, bl=60, br=60), rr(S, -9, W - S, 256, 60, bl=0, br=0))
    arms = lambda mid: add(stem(0, 0, CAP), bar(0, 390, CAP - H), bar(0, 340, mid))
    g["E"] = soft(add(arms(328), bar(0, 400, 0), rr(346, CAP - 112, 390, CAP), rr(356, 0, 400, 112)), 40)
    g["F"] = soft(add(arms(328), rr(346, CAP - 112, 390, CAP)), 40)
    g["H"] = soft(add(stem(0, 0, CAP), stem(W - S, 0, CAP), bar(0, W, 328)), 50)
    g["I"] = stem(0, 0, CAP)
    g["J"] = cut(rr(0, 0, 390, CAP, RO, tl=0, tr=0), rr(H, H, 390 - S, CAP + 9, RI, tl=0, tr=0), rr(-9, 128, 390 - S, CAP + 9))
    g["K"] = soft(add(stem(0, 0, CAP), poly((390, CAP), (446, CAP), (180, 300), (S, 300), (S, 340)), poly((190, 390), (262, 436), (482, 0), (334, 0))), 34)
    g["L"] = soft(add(stem(0, 0, CAP), bar(0, 390, 0), rr(346, 0, 390, 112)), 40)
    g["N"] = arch(top=CAP, w=W + 20)
    M1 = arch(top=CAP, w=S * 2 + 180); g["M"] = cut(add(M1, move(M1, S + 180)), dip(S * 2 + 180 + 42, CAP))
    g["W"] = turn(g["M"], S * 3 + 360, CAP)
    g["U"] = turn(g["N"], W + 20, CAP); g["U"] = add(g["U"], rr(W + 20 - S, 0, W + 20, 80))
    g["S"] = ess(CAP)
    g["T"] = soft(add(stem(160, 0, CAP), bar(0, 445, CAP - H), rr(0, CAP - 112, 44, CAP), rr(401, CAP - 112, 445, CAP)), 40)
    g["V"] = soft(add(poly((0, CAP), (134, CAP), (300, 0), (170, 0)), poly((410, CAP), (458, CAP), (300, 0), (240, 0))), 40)
    g["X"] = soft(add(poly((0, CAP), (144, CAP), (470, 0), (326, 0)), poly((394, CAP), (446, CAP), (72, 0), (20, 0))), 40)
    g["Y"] = soft(add(poly((0, CAP), (138, CAP), (292, 300), (167, 300)), poly((404, CAP), (456, CAP), (292, 300), (230, 300)), stem(167, 0, 320)), 40)
    g["Z"] = soft(add(bar(10, 440, CAP - H), bar(0, 446, 0), poly((302, CAP), (440, CAP), (138, 0), (0, 0)), rr(10, CAP - 112, 54, CAP), rr(402, 0, 446, 112)), 26)
    # figures ----------------------------------------------------------------------------------------------------
    g["zero"] = cut(rr(0, 0, W, CAP, RO), rr(S, H, W - S, CAP - H, RI))
    g["one"] = soft(add(stem(130, 0, CAP), poly((0, 560), (0, 512), (140, 640), (140, CAP), (130, CAP))), 30)
    hook = cut(rr(0, 300, W, CAP, RO, bl=0, br=0), rr(H, 290, W - S, CAP - H, RI, bl=0, br=0), rr(-9, 290, W - S, CAP - 128))
    g["two"] = soft(add(cut(hook, rr(-9, 290, 500, 470)), poly((W - S, 480), (W, 480), (W, 440), (170, 0), (0, 0), (W - S, 440)), bar(0, W, 0), rr(W - H, 0, W, 112)), 20)
    three = cut(rr(0, 0, W, CAP, RO), rr(H, H, W - S, 328, RI, tl=0), rr(H, 372, W - S, CAP - H, RI, bl=0), rr(-9, 128, 150, CAP - 128))
    g["three"] = cut(three, ell(W + 34, 350, 62, 46))
    g["four"] = soft(add(stem(270, 0, CAP), bar(0, 470, 170), poly((0, 170), (0, 214), (280, CAP), (336, CAP), (60, 200))), 24)
    g["five"] = add(cut(rr(0, 0, W, 440, RO, tl=0), rr(H, H, W - S, 396, RI, tl=0), rr(-9, 128, S, 390)), rr(0, 330, S, CAP), bar(0, 420, CAP - H))
    g["five"] = cut(g["five"], rr(-9, 128, S, 330))
    g["six"] = cut(rr(0, 0, W, CAP, RO), rr(S, H, W - S, 366, RI), rr(S, 410, W - H, CAP - H, 92, bl=76, br=0), rr(W - S - 9, 410, W + 9, CAP - 128))
    g["six"] = cut(g["six"], cut(rr(W - 100, 310, W + 9, 415), rr(W - 300, 200, W, 410, 100)))
    g["nine"] = turn(g["six"], W, CAP)
    g["seven"] = soft(add(bar(0, 430, CAP - H), rr(0, CAP - 112, 44, CAP), poly((296, CAP), (430, CAP), (430, 650), (236, 0), (100, 0), (300, 640))), 26)
    g["eight"] = cut(rr(0, 0, W, CAP, RO), rr(S, H, W - S, 328, RI), rr(S, 372, W - S, CAP - H, RI), ell(W + 34, 350, 62, 46), ell(-34, 350, 62, 46))
    # marks ------------------------------------------------------------------------------------------------------
    dot = rr(0, 0, S, S); com = cut(rr(0, -110, S, S, 0, br=100), rr(-9, -120, 66, 0))
    g["period"] = dot; g["comma"] = com
    g["colon"] = add(dot, move(dot, 0, X - S)); g["semicolon"] = add(com, move(dot, 0, X - S))
    g["ellipsis"] = add(dot, move(dot, 215), move(dot, 430))
    g["exclam"] = cut(rr(0, 0, S, CAP), *pinch(100, 212))
    q = cut(hook, rr(-9, 290, 500, 470))
    g["question"] = soft(add(q, cut(rr(150, 0, 150 + S, 340), *pinch(100, 212, 150)), poly((W - S, 480), (W, 480), (W, 430), (275, 300), (150, 300), (150, 340), (W - S, 440))), 24)
    g["quotesingle"] = rr(0, 470, 90, CAP); g["quotedbl"] = add(rr(0, 470, 90, CAP), rr(150, 470, 240, CAP))
    qr = move(com, 0, CAP - S); g["quoteright"] = qr; g["quoteleft"] = turn(qr, S, CAP * 2 - S - 110)
    g["quotedblright"] = add(qr, move(qr, 175)); g["quotedblleft"] = add(g["quoteleft"], move(g["quoteleft"], 175))
    g["hyphen"] = bar(0, 240, 246); g["endash"] = bar(0, 380, 246); g["emdash"] = bar(0, 700, 246); g["underscore"] = bar(0, 480, -110)
    par = cut(rr(0, -130, 260, CAP + 40, 190, tr=0, br=0), rr(S, -90, 400, CAP, 150, tr=0, br=0), rr(230, -200, 400, 900)); g["parenleft"] = par; g["parenright"] = move(par, 230, 0, -1, 1)
    br = cut(rr(0, -130, 210, CAP + 40), rr(S, -86, 220, CAP - 4)); g["bracketleft"] = br; g["bracketright"] = move(br, 210, 0, -1, 1)
    g["braceleft"] = add(move(br, 60), poly((0, 285), (70, 340), (70, 230))); g["braceright"] = move(g["braceleft"], 270, 0, -1, 1)
    g["slash"] = poly((0, -60), (56, -60), (330, CAP + 20), (274, CAP + 20)); g["backslash"] = move(g["slash"], 330, 0, -1, 1); g["bar"] = rr(0, -130, H, CAP + 40)
    g["plus"] = soft(add(bar(0, 360, 246), rr(158, 88, 202, 448)), 24); g["equal"] = add(bar(0, 360, 330), bar(0, 360, 162)); g["asciitilde"] = move(both(ess(CAP), ess(CAP)), 0, 420, .9, .2)
    g["less"] = soft(poly((0, 246), (0, 290), (360, 460), (360, 408), (70, 268), (360, 128), (360, 76)), 16); g["greater"] = move(g["less"], 360, 0, -1, 1)
    star = add(*[both(rr(-22, 0, 22, 140).transform(c, s, -s, c, 140, 560), rr(-99, 0, 999, 999)) for c, s in [(1, 0), (.309, .951), (-.809, .588), (-.809, -.588), (.309, -.951)]]); g["asterisk"] = soft(star, 24)
    ring = cut(rr(0, 0, 230, 300, 100), rr(80, H, 150, 256, 35)); g["percent"] = add(move(ring, 0, 400), move(ring, 420, 0), move(g["slash"], 160, 0))
    g["numbersign"] = soft(add(bar(0, 480, 430), bar(0, 480, 220), rr(110, 60, 170, 640), rr(310, 60, 370, 640)), 20)
    g["dollar"] = add(ess(CAP), rr(162, CAP - 10, 206, CAP + 90), rr(162, -90, 206, 10))
    g["ampersand"] = soft(add(cut(rr(30, 330, 380, CAP, 130), rr(140, 374, 280, CAP - H, 66)), cut(rr(0, 0, 420, 374, 140), rr(S, H, 310, 330, 90)), poly((300, 0), (440, 0), (520, 210), (476, 210))), 24)
    g["at"] = cut(rr(0, -110, 700, 590, 220), rr(66, -66, 656, 546, 180), rr(560, -120, 720, 60)); g["at"] = add(g["at"], move(g["a"], 170, 70, .74, .74), rr(490, 70, 700, 114))
    g["asciicircum"] = soft(poly((0, 480), (52, 480), (160, 640), (268, 480), (320, 480), (184, CAP), (136, CAP)), 14); g["grave"] = poly((0, CAP), (110, CAP), (170, 580), (120, 580))
    g["periodcentered"] = move(dot, 0, 205); g["bullet"] = move(dot, 0, 205)
    g["dotlessi"] = rr(0, 0, S, X)
    return g


# accents, over a letter's middle: name -> (shape, centred on x = 0 with its foot at y = 0)
def accents():
    dot = rr(0, 0, 84, 84); hat = poly((-120, 0), (-64, 0), (0, 76), (64, 0), (120, 0), (36, 126), (-36, 126))
    return {"acute": poly((-50, 0), (0, 0), (84, 130), (-26, 130)), "grave": poly((50, 0), (0, 0), (-84, 130), (26, 130)),
            "circumflex": hat, "caron": move(hat, 0, 126, 1, -1), "dieresis": add(move(dot, -119), move(dot, 35)),
            "ring": cut(ell(0, 72, 72), ell(0, 72, 34)), "tilde": soft(add(rr(-120, 40, 10, 84, 40, br=0, bl=0), rr(-10, 0, 120, 44, 40, tl=0, tr=0), rr(-20, 20, 20, 64)), 14),
            "cedilla": add(rr(-14, -70, 14, 10), cut(rr(-70, -170, 70, -50, 50), rr(-90, -126, 26, -94), rr(-90, -126, -20, -40)))}


ACCENTED = {"acute": "aeiouyAEIOUYcnszCNSZ", "grave": "aeiouAEIOU", "circumflex": "aeiouAEIOU", "dieresis": "aeiouyAEIOUY",
            "tilde": "anoANO", "ring": "aA", "caron": "cszCSZ", "cedilla": "cC"}


STRAIGHT_L = set("bhiklmnpruBDEFHIKLMNPR"); STRAIGHT_R = set("adghijmnquyHIMNUJAW"); STRAIGHT_L |= set("UWA")
TIGHT_L = set("ctfsvwxyzCGOQSTVXYZejoqdga"); LC = "abcdefghijklmnopqrstuvwxyz"; UC = LC.upper()
SIDE = 56


def bearings(n):
    if len(n) > 1 or n not in LC + UC: return 45, 45
    left = SIDE if n in STRAIGHT_L else 6
    right = SIDE if n in STRAIGHT_R else 6
    if n in "vxkzXVYKZT": left, right = (SIDE if n in "kK" else 14), 14
    if n in "frtlLEFcCs": right = 16
    if n == "j": left = -110
    return left, right


def main():
    g = glyphs()
    for n in g: g[n] = op(g[n], g[n], PathOp.UNION)
    adv, placed = {}, {}
    for n, p in g.items():
        l, r = bearings(n); b = box(p); x0 = 0 if n != "j" else 0
        placed[n] = move(p, l - (b[0] if n != "j" else 0)); adv[n] = round(b[2] - (b[0] if n != "j" else 0) + l + r)
    twins = defaultdict(list)                     # an accented letter joins as its plain one does
    marks = accents()
    for mark, bases in ACCENTED.items():
        for b in bases:
            src = "dotlessi" if b == "i" else b; body = move(g["dotlessi"], SIDE) if b == "i" else placed[src]
            bb = box(body); m = (bb[0] + bb[2]) / 2; n = b + mark
            placed[n] = add(body, move(marks[mark], m, 0 if mark == "cedilla" else bb[3] + 46)); adv[n] = adv[b]; twins[b].append(n)
    # joins: what the disc fills between two letters and in neither alone, kept beside the gap
    sh = {n: shape(placed[n]) for n in LC + UC}
    side = {(n, d): mouths(sh[n], d) for n in sh for d in (1, -1)}      # each letter with its openings on that side walled up
    joins, use = {}, defaultdict(list)
    for a in LC + UC:
        L = translate(sh[a], -adv[a]); fullL, openL = [translate(q, -adv[a]) for q in side[a, 1]]
        for b in (LC if a in LC else LC + UC):
            R = sh[b]; fullR, openR = side[b, -1]
            x0, x1 = L.bounds[2], (90 if b == "j" else R.bounds[0]); m = (x0 + x1) / 2
            top = CAP if (a in UC and b in UC) else X
            disc = lambda y, rx, ry: shape(ell(m, y, rx, ry))
            if a in STRAIGHT_R and (b in STRAIGHT_L or b == "j"):
                lo, hi, r = 0.27 * top, 0.75 * top, (x1 - x0) / 2
                js = rect(x0 - 14, lo, x1 + 14, hi).difference(disc(hi, r, r * 1.1)).difference(disc(lo, r, r * 1.1))
            elif b in "ft":                            # their crossbar reaches back to the letter before
                js = rect(x0 - 24, X - H, x1 + 14, X).intersection(unary_union([rect(x0, 0, x1 + 14, X), L])) if a not in "rfkvwxyzFKPTVY" and a in LC else Polygon()
                if js.is_empty: continue
            else:
                solid = fullL.union(fullR)
                js = shut(solid, RJ).intersection(rect(x0 - 110, 0, x1 + 110, top)).difference(solid)
                for q in (openL, openR):              # nothing is filled in front of an opening
                    for gg in getattr(q, "geoms", [q]):
                        if not gg.is_empty: js = js.difference(rect(-999, gg.bounds[1] + 4, 999, gg.bounds[3] - 4))
                gap = js.intersection(rect(m - 1, -9, m + 1, top + 9)).area / 2
                if gap > 0.62 * top:                  # a wall of ink from foot to head hides both letters
                    js = js.intersection(rect(-999, .2 * top, 999, .8 * top)).difference(disc(.8 * top, 50, 60)).difference(disc(.2 * top, 50, 60))
                js = unary_union([q for q in getattr(js.buffer(.5), "geoms", [js.buffer(.5)]) if q.distance(L) < 2 and q.distance(R) < 2 and q.area > 150])
                if js.is_empty: continue
                js = js.buffer(12).intersection(unary_union([js, L, R])).buffer(-.6).buffer(.6)
            j = unshape(js)
            if not list(j.segments): continue
            key = tuple((s, tuple((round(x / 4), round(y / 4)) for x, y in pts)) for s, pts in j.segments)
            name = joins.setdefault(key, (f"join{len(joins)}", j))[0]
            use[name].append((a, b))
    for name, j in joins.values(): placed[name] = j; adv[name] = 0
    placed["space"] = Path(); adv["space"] = 230
    placed["uni00A0"] = Path(); adv["uni00A0"] = 230
    placed[".notdef"] = cut(rr(40, 0, 360, CAP), rr(84, H, 316, CAP - H)); adv[".notdef"] = 400
    order = [".notdef", "space", "uni00A0"] + [n for n in placed if n not in (".notdef", "space", "uni00A0")]
    from fontTools.agl import AGL2UV
    cmap = {AGL2UV[n]: n for n in order if n in AGL2UV}; cmap[0xA0] = "uni00A0"; cmap[ord("|")] = "bar"
    fb = FontBuilder(1000, isTTF=True); fb.setupGlyphOrder(order); fb.setupCharacterMap(cmap)
    glyf = {}
    for n in order:
        t = TTGlyphPen(None); p = Path(placed[n])
        if len(list(p.segments)):
            p.simplify(fix_winding=True, keep_starting_points=False); p.draw(Cu2QuPen(t, 0.8, reverse_direction=True))
        glyf[n] = t.glyph()
    fb.setupGlyf(glyf)
    fb.setupHorizontalMetrics({n: (max(adv[n], 0), 0) for n in order})
    gl = fb.font["glyf"]
    fb.setupHorizontalMetrics({n: (max(adv[n], 0), getattr(gl[n], "xMin", 0) or 0) for n in order})
    fb.setupHorizontalHeader(ascent=880, descent=-240)
    fb.setupNameTable(dict(familyName="Second Brain Display", styleName="Regular", version="Version 0.2",
                           uniqueFontIdentifier="SecondBrainDisplay-0.2", fullName="Second Brain Display", psName="SecondBrainDisplay-Regular"))
    fb.setupOS2(sTypoAscender=880, sTypoDescender=-240, sTypoLineGap=0, usWinAscent=1000, usWinDescent=260, sxHeight=X, sCapHeight=CAP)
    fb.setupPost()
    # letters whose joins are the same on that side share a rule
    table = {(a, b): n for n, ps in use.items() for a, b in ps}
    letters = LC + UC
    def group(key):
        d = defaultdict(list)
        for x in letters: d[key(x)].append(x)
        return list(d.values())
    lefts = group(lambda a: tuple(table.get((a, b)) for b in letters)); rights = group(lambda b: tuple(table.get((a, b)) for a in letters))
    wide = lambda xs: [y for x in xs for y in (x, *twins[x])]
    lefts = [(ls[0], wide(ls)) for ls in lefts]; rights = [(rs[0], wide(rs)) for rs in rights]
    rules, looks = [], defaultdict(set)
    for l0, ls in lefts:
        for r0, rs in rights:
            n = table.get((l0, r0))
            if n: rules.append(f"sub [{' '.join(ls)}]' lookup add_{n} [{' '.join(rs)}];"); looks[n] |= set(ls)
    fea = "".join(f"lookup add_{n} {{ {' '.join(f'sub {a} by {a} {n};' for a in sorted(ls))} }} add_{n};\n" for n, ls in looks.items())
    addOpenTypeFeaturesFromString(fb.font, "languagesystem DFLT dflt; languagesystem latn dflt;\n" + fea + "feature calt {\n" + "\n".join(rules) + "\n} calt;")
    fb.save(HERE / "SecondBrainDisplay.ttf"); fb.font.flavor = "woff2"; fb.font.save(WEB)
    print(len(g), "drawn,", len(joins), "joins,", len(rules), "rules")


main()
