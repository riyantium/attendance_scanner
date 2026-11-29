"""Attendance sheet scanner: photo -> rectified table -> grid -> per-cell Present/Absent/Blank.

Pure OpenCV/NumPy heuristics (no training needed). Every cell gets a confidence so the
review screen can highlight the doubtful ones.
"""
from dataclasses import dataclass, field
import io
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

PRESENT, ABSENT, BLANK = "P", "AB", "BLANK"


@dataclass
class CellResult:
    row: int
    status: str
    confidence: float
    ink_ratio: float
    width_frac: float
    red_frac: float
    box: tuple  # x0, y0, x1, y1 in rectified image
    ab_text: float = 0.0   # OCR evidence that the cell reads 'AB'
    left_box: tuple = None  # x0, y0, x1, y1 of the printed Roll/Name part of the same row (follows the row's slope)


@dataclass
class ScanResult:
    rectified: np.ndarray
    n_rows_found: int
    n_expts: int
    cells: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    debug: np.ndarray = None
    name_right: int = 0              # x where the printed Roll/Name columns end
    vt: tuple = (0.0, 0.0)           # column lean model: a column line at x leans dx/dy = vt[0] + vt[1]*x
    all_columns: dict = field(default_factory=dict)  # col_idx (1-based) -> list of CellResult
    column_headers: dict = field(default_factory=dict) # col_idx -> crop of header above this column
    column_dates: dict = field(default_factory=dict)   # col_idx -> detected date string
    active_columns: list = field(default_factory=list) # active col indices


# ----------------------------------------------------------------------------- loading
def load_image(data: bytes, max_side=2000) -> np.ndarray:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    h, w = arr.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        arr = cv2.resize(arr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return arr


# ----------------------------------------------------------------------------- helpers
def _line_masks(gray, h_div=18, v_div=22):
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 12)
    H, W = gray.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(W // h_div, 20), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(H // v_div, 20)))
    hor = cv2.dilate(cv2.erode(bw, hk), hk)
    ver = cv2.dilate(cv2.erode(bw, vk), vk)
    return hor, ver


def _order_quad(pts):
    pts = pts.reshape(4, 2).astype("float32")
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype="float32")


def _rectify_hull(img):
    """Find the big table outline and warp it flat. Falls back to the original image."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    hor, ver = _line_masks(gray)
    grid = cv2.dilate(cv2.bitwise_or(hor, ver), np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img, False
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.25 * img.shape[0] * img.shape[1]:
        return img, False
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad = ap
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    q = _order_quad(np.asarray(quad))
    w = int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[3] - q[2])))
    h = int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2])))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE), True


def _printed_mask(img):
    """Printed rules only: dark, thin and *unsaturated*. Blue/red pen ink is saturated, so signatures and AB
    marks do not hide or fake grid lines."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 9)
    bw[hsv[..., 1] > 70] = 0
    return bw


def _hough_rules(mask, horizontal, min_len, gap=30):
    k = max(15, max(mask.shape) // 40)
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1) if horizontal else (1, k)))
    raw = cv2.HoughLinesP(m, 1, np.pi / 720, threshold=40, minLineLength=int(min_len), maxLineGap=gap)
    out = []
    for x1, y1, x2, y2 in (raw.reshape(-1, 4) if raw is not None else []):
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if (horizontal and abs(ang) < 8) or (not horizontal and abs(abs(ang) - 90) < 8):
            out.append((float(x1), float(y1), float(x2), float(y2)))
    return out


def _cluster_rules(segs, horizontal, mid, tol):
    """Group segments lying on the same ruling line. Returns [dict(pos, pts, extent)] sorted by pos."""
    items = []
    for x1, y1, x2, y2 in segs:
        if horizontal:
            if x2 == x1:
                continue
            pos = y1 + (mid - x1) * (y2 - y1) / (x2 - x1)
        else:
            if y2 == y1:
                continue
            pos = x1 + (mid - y1) * (x2 - x1) / (y2 - y1)
        items.append((pos, (x1, y1, x2, y2)))
    items.sort(key=lambda t: t[0])
    groups = []
    for pos, sg in items:
        if groups and abs(pos - groups[-1]["pos"]) <= tol:
            g = groups[-1]
            g["segs"].append(sg)
            g["pos"] = float(np.mean([p for p, _ in g["raw"]] + [pos]))
            g["raw"].append((pos, sg))
        else:
            groups.append(dict(pos=pos, segs=[sg], raw=[(pos, sg)]))
    for g in groups:
        pts = np.array([[s[0], s[1]] for s in g["segs"]] + [[s[2], s[3]] for s in g["segs"]], np.float32)
        g["pts"] = pts
        g["extent"] = float((pts[:, 0].max() - pts[:, 0].min()) if horizontal else (pts[:, 1].max() - pts[:, 1].min()))
    return groups


def _fit(g):
    vx, vy, x0, y0 = cv2.fitLine(g["pts"], cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    return np.array([x0, y0]), np.array([vx, vy])


def _intersect(l1, l2):
    (p1, d1), (p2, d2) = l1, l2
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def find_table_quad(img):
    """Find the table from its printed rules (robust to ink over the grid and to broken border lines).

    1. long horizontal rules + long vertical rules from the pen-free printed-line mask
    2. a rule belongs to the table only if >=2 long vertical lines cross it (page-header rules have none)
    3. top / bottom edge = first / last full-width rule; left / right edge = robust line through the rules' ends
    """
    H, W = img.shape[:2]
    m = _printed_mask(img)
    hs = _hough_rules(m, True, 0.12 * W)
    vs = _hough_rules(m, False, 0.08 * H)
    vcl = [g for g in _cluster_rules(vs, False, H / 2, 0.012 * W) if g["extent"] >= 0.30 * H]
    hcl = [g for g in _cluster_rules(hs, True, W / 2, 0.006 * H) if g["extent"] >= 0.45 * W]
    if len(vcl) < 2 or len(hcl) < 4:
        return None
    tol = 0.014 * H
    spans = [(g["pts"][:, 1].min(), g["pts"][:, 1].max()) for g in vcl]
    inside = [g for g in hcl if sum(a - tol <= g["pos"] <= b + tol for a, b in spans) >= 2]
    if len(inside) < 4:
        return None
    full = max(g["extent"] for g in inside)
    rules = [g for g in inside if g["extent"] >= 0.8 * full]
    if len(rules) < 4:
        return None
    top, bot = min(rules, key=lambda g: g["pos"]), max(rules, key=lambda g: g["pos"])
    lp = np.array([g["pts"][np.argmin(g["pts"][:, 0])] for g in rules], np.float32)
    rp = np.array([g["pts"][np.argmax(g["pts"][:, 0])] for g in rules], np.float32)

    def hub(p):
        vx, vy, x0, y0 = cv2.fitLine(p, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        return np.array([x0, y0]), np.array([vx, vy])

    L, R, T, B = hub(lp), hub(rp), _fit(top), _fit(bot)
    q = [_intersect(T, L), _intersect(T, R), _intersect(B, R), _intersect(B, L)]     # TL TR BR BL
    if any(p is None for p in q):
        return None
    q = np.array(q, np.float32)
    if cv2.contourArea(q) < 0.2 * H * W or q[1, 0] - q[0, 0] < 0.4 * W:
        return None
    return q


def _wmedian(vals, weights):
    o = np.argsort(vals)
    v, w = np.asarray(vals)[o], np.asarray(weights)[o]
    return float(v[np.searchsorted(np.cumsum(w), 0.5 * w.sum())])


def deskew_table(img):
    """Flexible table finder for photos taken at an angle: level the page using the tilt of the printed rules,
    crop to the regular run of ruled rows, and learn how the column lines lean across the page.
    -> (table_bgr, (a, b)) where a column line at x leans dx/dy = a + b*x, or None."""
    H, W = img.shape[:2]
    hs = _hough_rules(_printed_mask(img), True, 0.12 * W, gap=40)
    long_ = [(np.degrees(np.arctan2(y2 - y1, x2 - x1)), np.hypot(x2 - x1, y2 - y1))
             for x1, y1, x2, y2 in hs if np.hypot(x2 - x1, y2 - y1) >= 0.15 * W]
    if len(long_) < 8:
        return None
    th = _wmedian([a for a, _ in long_], [w for _, w in long_])
    if abs(th) > 12:
        return None
    rot = img
    if abs(th) > 0.15:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), th, 1.0)
        rot = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    m = _printed_mask(rot)
    hs = _hough_rules(m, True, 0.10 * W, gap=40)
    cl = [g for g in _cluster_rules(hs, True, W / 2, 0.005 * H) if g["extent"] >= 0.15 * W]
    if len(cl) < 8:
        return None
    pos = np.array([g["pos"] for g in cl])
    d = np.diff(pos)
    P0 = float(np.median(d[d > 8])) if (d > 8).any() else 0.0
    if P0 < 8:
        return None
    runs, cur = [], [0]
    for i in range(1, len(cl)):                       # a run of ruled rows; a big gap starts a new run
        if pos[i] - pos[i - 1] > 2.6 * P0:
            runs.append(cur)
            cur = []
        cur.append(i)
    runs.append(cur)
    run = max(runs, key=len)
    if len(run) < 8:
        return None
    mid = run[len(run) // 5: len(run) - len(run) // 5] or run          # the student rows dominate the middle
    xl = float(np.median([cl[i]["pts"][:, 0].min() for i in mid]))
    xr = float(np.percentile([cl[i]["pts"][:, 0].max() for i in mid], 75))
    if xr - xl < 0.4 * W:
        return None
    y0 = int(max(0, cl[run[0]]["pos"] - 1.0 * P0))
    y1 = int(min(H, cl[run[-1]]["pos"] + 1.3 * P0))
    x0, x1 = int(max(0, xl - 6)), int(min(W, xr + 6))
    table = rot[y0:y1, x0:x1].copy()
    # how do the vertical rules lean (dx/dy) as a function of x?  linear model, robust to outliers
    vs = _hough_rules(_printed_mask(table), False, 0.08 * table.shape[0], gap=40)
    pts = []
    for ax, ay, bx, by in vs:
        if abs(by - ay) > 1:
            pts.append(((ax + bx) / 2, (bx - ax) / (by - ay), abs(by - ay)))
    a_, b_ = 0.0, 0.0
    if len(pts) >= 4:
        X, S, Wt = (np.array(c) for c in zip(*pts))
        keep = np.ones(len(X), bool)
        for _ in range(3):
            if keep.sum() < 3:
                break
            b_, a_ = np.polyfit(X[keep], S[keep], 1, w=Wt[keep])
            res = np.abs(S - (a_ + b_ * X))
            keep = res <= max(0.006, 2.5 * np.median(res[keep]))
        if abs(a_) > 0.15 or abs(b_ * table.shape[1]) > 0.15:
            a_, b_ = 0.0, 0.0
    return table, (float(a_), float(b_))


def rectify(img):
    """Warp the table flat. Border-line fit first; convex-hull method as a fallback."""
    q = None
    try:
        q = find_table_quad(img)
    except Exception:
        q = None
    if q is None:
        return _rectify_hull(img)
    w = int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[3] - q[2])))
    h = int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2])))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), True


def _peaks(profile, min_val, min_gap):
    """Positions of line centres in a 1-D projection."""
    idx = np.where(profile >= min_val)[0]
    if len(idx) == 0:
        return []
    groups, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > min_gap:
            groups.append((start, prev))
            start = i
        prev = i
    groups.append((start, prev))
    return [int((a + b) / 2) for a, b in groups]


def _printed_line_mask(table):
    """Mask of thin dark *unsaturated* strokes (printed grid), ignoring blue/red pen ink."""
    gray = cv2.cvtColor(table, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(table, cv2.COLOR_BGR2HSV)
    paper = float(np.percentile(gray, 70))
    m = ((gray < paper - 35) & (hsv[..., 1] < 90)).astype(np.uint8) * 255
    return m


def _row_comb(table):
    """Student rows are evenly spaced: fit a comb (period + phase) to the left-column line
    profile, refine each line, and keep the longest run of strong lines."""
    H, W = table.shape[:2]
    gray = cv2.cvtColor(table, cv2.COLOR_BGR2GRAY).astype(np.float32)
    left = gray[:, int(0.02 * W): int(0.28 * W)]
    paper = np.percentile(left, 75)
    prof = np.clip(paper - left, 0, None).mean(1)
    prof = prof - cv2.blur(prof.reshape(-1, 1), (1, 31)).ravel()
    prof = cv2.GaussianBlur(np.clip(prof, 0, None).reshape(-1, 1), (1, 5), 0).ravel()
    lo, hi = max(12, H // 70), max(30, H // 14)
    ac = np.array([np.dot(prof[:-l], prof[l:]) for l in range(lo, hi)])
    P = lo + int(np.argmax(ac))
    # refine period to sub-pixel by scanning +-6%
    best = (-1, P, 0)
    for Pf in np.arange(P * 0.94, P * 1.06, 0.1):
        for y0 in range(int(Pf)):
            ks = np.arange(0, int((H - y0) / Pf))
            v = prof[np.clip((y0 + ks * Pf).astype(int), 0, H - 1)].sum()
            if v > best[0]:
                best = (v, Pf, y0)
    _, Pf, y0 = best
    lines = []
    for k in range(int((H - y0) / Pf) + 1):
        c = int(y0 + k * Pf)
        w = max(3, int(0.22 * Pf))
        a, b = max(0, c - w), min(H, c + w + 1)
        if b - a < 3:
            continue
        j = a + int(np.argmax(prof[a:b]))
        lines.append((j, float(prof[j])))
    strengths = np.array([s for _, s in lines])
    thr = 0.3 * np.percentile(strengths, 80)
    strong = strengths >= thr
    run, start = (0, 0), None
    for i, g in enumerate(list(strong) + [False]):
        if g and start is None:
            start = i
        elif not g and start is not None:
            if i - start > run[1] - run[0]:
                run = (start, i)
            start = None
    ys = [lines[i][0] for i in range(run[0], run[1])]
    return ys, Pf


def _line_y(line, x):
    return line[0] * x + line[1]


def detect_rows(table):
    """Row separators as individual slanted lines (y = m*x + c). Paper is rarely flat, so rules in the
    middle of the page can slope differently from the table edges - each rule is tracked on its own.
    Rules hidden by ink are re-inserted from the regular row spacing.  Returns (lines sorted top->bottom, period)."""
    H, W = table.shape[:2]
    m = _printed_mask(table)
    hs = _hough_rules(m, True, 0.18 * W, gap=45)
    cl = [g for g in _cluster_rules(hs, True, W / 2, 0.007 * H) if g["extent"] >= 0.4 * W]
    lines = []
    for g in cl:
        p, d = _fit(g)
        if abs(d[0]) < 1e-6:
            continue
        sl = float(d[1] / d[0])
        lines.append((sl, float(p[1] - sl * p[0]), g["extent"]))
    xm = 0.72 * W
    lines.sort(key=lambda l: _line_y(l, xm))
    if len(lines) < 4:
        return [], 0.0, []
    ys = np.array([_line_y(l, xm) for l in lines])
    d = np.diff(ys)
    P = float(np.median(d[d > 0.4 * np.median(d)]))
    # merge duplicates (two clusters for the same rule)
    keep = [lines[0]]
    for l in lines[1:]:
        if _line_y(l, xm) - _line_y(keep[-1], xm) < 0.5 * P:
            if l[2] > keep[-1][2]:
                keep[-1] = l
        else:
            keep.append(l)
    lines = keep
    # re-insert rules hidden by ink
    filled = [lines[0]]
    for l in lines[1:]:
        prev = filled[-1]
        gap = _line_y(l, xm) - _line_y(prev, xm)
        n = int(round(gap / P))
        for k in range(1, n):
            t = k / n
            filled.append((prev[0] + t * (l[0] - prev[0]), prev[1] + t * (l[1] - prev[1]), 0.0))
        filled.append(l)
    lines = filled
    # closing rule lost at the crop edge
    last = lines[-1]
    if H - _line_y(last, xm) >= 0.75 * P:
        lines.append((last[0], last[1] + P, 0.0))
    flags = []
    for i, l in enumerate(lines):
        if l[2] > 0:                                   # a rule that was really seen: measure it
            hit = 0
            xs_ = np.arange(int(.03 * W), int(.24 * W))
            for x in xs_:
                y = int(round(_line_y(l, x)))
                if 2 <= y < H - 2 and m[y - 2:y + 3, x].any():
                    hit += 1
            flags.append(hit / len(xs_) >= 0.5)
        else:
            flags.append(None)                         # re-inserted: decided from its neighbours below
    for i, f in enumerate(flags):
        if f is None:
            prev = next((flags[j] for j in range(i - 1, -1, -1) if flags[j] is not None), False)
            nxt = next((flags[j] for j in range(i + 1, len(flags)) if flags[j] is not None), None)
            flags[i] = bool(prev and (nxt is None or nxt))
    return [(l[0], l[1]) for l in lines], P, flags


def detect_columns(table, top, P, n_cols=10):
    """x positions of the (n_cols+1) vertical lines that delimit n_cols attendance columns,
    found in the 'Attd (Sign)' header band just above the first student row (top = its y).
    Anchors to the rightmost *strong* vertical line in the header band instead of the
    image edge, so slightly-cropped or angled photos still land on the correct columns."""
    H, W = table.shape[:2]
    y_a, y_b = max(0, int(top - 0.85 * P)), max(1, int(top - 0.12 * P))
    gray = cv2.cvtColor(table, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(table, cv2.COLOR_BGR2HSV)
    dark = np.clip(np.percentile(gray, 75) - gray, 0, None)
    dark[hsv[..., 1] > 90] = 0                       # ignore coloured pen ink
    prof = dark[y_a:y_b].mean(0)
    prof = prof - cv2.blur(prof.reshape(1, -1), (25, 1)).ravel()
    prof = np.clip(prof, 0, None)

    def peak(c, r=4):
        a_, b_ = max(0, int(c - r)), min(W, int(c + r + 1))
        if b_ <= a_:
            return int(np.clip(c, 0, W - 1)), 0.0
        return a_ + int(np.argmax(prof[a_:b_])), float(prof[a_:b_].max())

    # Find the rightmost *strong* vertical line instead of hard-coding W-1.
    # Look in the right 60% of the image for a clear peak; fall back to W-1.
    search_start = int(0.40 * W)
    right_prof = prof[search_start:].copy()
    if right_prof.max() > 0:
        # Find all peaks above 25% of max in the right region
        threshold = 0.25 * right_prof.max()
        candidate_xs = search_start + np.where(right_prof > threshold)[0]
        if len(candidate_xs):
            # Cluster nearby candidates and take rightmost cluster centre
            edge_x = int(candidate_xs[-1])
            # refine within ±20 px
            edge, _ = peak(edge_x, 20)
        else:
            edge, _ = peak(W - 1, 25)
    else:
        edge, _ = peak(W - 1, 25)

    # Column-width search: for 10 theory cols width is ~4–9% W; for 5 practical cols ~8–15% W
    min_w = 0.03 * W * (10 / max(n_cols, 1))
    max_w = 0.11 * W * (10 / max(n_cols, 1))
    best = (-1, None, 0)
    for w in np.arange(min_w, max_w, 0.5):
        for cv_ in np.linspace(-0.06 * w, 0.06 * w, 13):
            pos = [edge - i * w - cv_ * i * (n_cols - i) / (n_cols / 2.0) for i in range(n_cols + 1)]
            sc = sum(peak(p, 3)[1] for p in pos)
            if sc > best[0]:
                best = (sc, w, cv_)
    _, w, cv_ = best
    return sorted(peak(edge - i * w - cv_ * i * (n_cols - i) / (n_cols / 2.0),
                       max(3, int(0.08 * w)))[0] for i in range(n_cols + 1))


# ----------------------------------------------------------------------------- classify
def _ink_mask(cell_bgr, paper):
    gray = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    ink = (gray < paper - 55).astype(np.uint8)
    hsv = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2HSV)
    colored = ((hsv[..., 1] > 90) & (hsv[..., 2] < paper - 20)).astype(np.uint8)
    m = cv2.bitwise_or(ink, colored)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return m, hsv


FEATURE_NAMES = ["ink_ratio", "span_x", "span_y", "n_comp", "red_frac",
                 "bbox_w", "bbox_h", "fill", "biggest_comp", "hline", "edge_touch", "skel_len", "stroke_w"]
MODEL_PATH = Path(__file__).with_name("model.json")
_MODEL = None


def _skeleton_len(m):
    """Length (pixels) of the 1-px skeleton of a small binary mask (Lantuejoul morphological skeleton)."""
    img = (m > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    skel = np.zeros_like(img)
    for _ in range(40):
        er = cv2.erode(img, k)
        op = cv2.dilate(er, k)
        skel |= img & (1 - op)
        img = er
        if not img.any():
            break
    return float(skel.sum())


def cell_features(cell_bgr, paper):
    """Numeric description of one cell crop. Returns (feature_vector, ink_ratio, span_x, red_frac).
    Describes the *shape of the ink* (size, stroke length, long strokes, edge contact) - not who signed."""
    m, hsv = _ink_mask(cell_bgr, paper)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    h, w = m.shape
    ink_ratio = float(m.mean())
    ys, xs = np.where(m > 0)
    nf = len(FEATURE_NAMES)
    if len(xs) < 5:
        return np.zeros(nf), ink_ratio, 0.0, 0.0
    span_x = float((np.percentile(xs, 95) - np.percentile(xs, 5)) / w)
    span_y = float((np.percentile(ys, 95) - np.percentile(ys, 5)) / h)
    hue = hsv[..., 0][m > 0]
    red = float(np.mean((hue < 10) | (hue > 165)))
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    n_comp = min(10, n_lab - 1)
    areas = stats[1:, cv2.CC_STAT_AREA]
    biggest = float(areas.max() / max(1, areas.sum()))
    bw_ = float((xs.max() - xs.min() + 1) / w)
    bh_ = float((ys.max() - ys.min() + 1) / h)
    fill = float(len(xs) / max(1.0, bw_ * w * bh_ * h))
    longest = 0
    for row in m:                                   # longest unbroken horizontal stroke (underlines, strike-throughs)
        r = np.diff(np.concatenate([[0], (row > 0).astype(np.int8), [0]]))
        st_, en_ = np.where(r == 1)[0], np.where(r == -1)[0]
        if len(st_):
            longest = max(longest, int((en_ - st_).max()))
    mg = max(2, int(0.1 * w))
    touch = float(((m[:, :mg] > 0).any() + (m[:, -mg:] > 0).any()) / 2.0)
    sk = _skeleton_len(m)
    stroke = float(len(xs) / max(1.0, sk))
    f = np.array([ink_ratio, span_x, span_y, n_comp, red, bw_, bh_, fill, biggest,
                  longest / w, touch, sk / (w + h), stroke])
    return f, ink_ratio, span_x, red


def _load_model():
    global _MODEL
    if _MODEL is None and MODEL_PATH.exists():
        mod = json.loads(MODEL_PATH.read_text())
        _MODEL = mod if mod.get("features") == FEATURE_NAMES else False   # stale model (old feature set): ignore
    return _MODEL or None


def _forest_proba(mod, f):
    """P(signature) from a random forest exported by train.py as plain arrays (no sklearn needed at run time)."""
    tot = 0.0
    for t in mod["trees"]:
        n = 0
        while t["left"][n] != -1:
            n = t["left"][n] if f[t["feature"][n]] <= t["threshold"][n] else t["right"][n]
        tot += t["p"][n]
    return tot / len(mod["trees"])


def classify_cell(cell_bgr, paper):
    """Return (status, confidence, ink_ratio, width_frac, red_frac)."""
    f, ink_ratio, span_x, red = cell_features(cell_bgr, paper)
    if ink_ratio < 0.006:
        return BLANK, 0.97, ink_ratio, span_x, red
    if ink_ratio < 0.02 and span_x < 0.3:
        return BLANK, 0.70, ink_ratio, span_x, red       # stray dot / line fragment
    mod = _load_model()
    if mod and mod.get("type") == "forest":
        p = _forest_proba(mod, f)                                                      # P(signature)
    elif mod:
        z = (f - np.array(mod["mean"])) / np.array(mod["scale"])
        p = 1 / (1 + np.exp(-(float(z @ np.array(mod["coef"])) + mod["intercept"])))  # P(signature)
    else:  # crude fallback: small + compact = AB
        p = 0.25 if (ink_ratio < 0.2 and span_x < 0.6) else 0.8
    if p >= 0.5:
        return PRESENT, float(p), ink_ratio, span_x, red
    return ABSENT, float(1 - p), ink_ratio, span_x, red


# ----------------------------------------------------------------------------- AB-first evidence
_AB_RE = re.compile(r"^[^A-Z0-9]*(A|4|\u0394)\s*[-.]?\s*(B|8|13)[^A-Z0-9]*$")


def ab_text_score(cell_bgr):
    """Evidence that the cell literally contains the handwritten mark 'AB'.
    RapidOCR takes 2.4s per call on CPU which freezes the UI.
    Gemini Vision now handles semantic AB/Signature detection in a single batch.
    Returns 0.0 to keep local processing instant (milliseconds)."""
    return 0.0


def refine_with_sheet_context(cells, features):
    """Pens, paper and lighting differ between sheets, so absolute thresholds are fragile.
    Compare every cell with the *other signed cells on the same sheet*: an AB mark is much smaller /
    lighter than a typical signature on that sheet, whatever pen was used.

    features: list of (feature_vector, ink_ratio, span_x, red) per cell, same order as cells.
    Mutates cells in place (status / confidence)."""
    inked = [i for i, c in enumerate(cells) if c.status != BLANK]
    for i in inked:
        c = cells[i]
        _, ink_ratio, span_x, red = features[i]
        # Red ink suggests an absence, with low confidence until the mark is read.
        if red >= 0.12:
            c.status = ABSENT
            c.confidence = 0.70

    solid = [features[i][1] for i in inked if cells[i].status == PRESENT and cells[i].confidence >= 0.8]
    if len(solid) < 4:
        return
    ref_ink = float(np.median(solid))
    ref_span = float(np.median([features[i][2] for i in inked if cells[i].status == PRESENT and cells[i].confidence >= 0.8]))
    for i in inked:
        c = cells[i]
        rel_ink = features[i][1] / max(ref_ink, 1e-6)
        rel_span = features[i][2] / max(ref_span, 1e-6)
        # When ink is noticeably smaller/lighter than signatures on this sheet, it's an AB mark
        if c.status == PRESENT and (rel_ink < 0.36 or (rel_ink < 0.42 and rel_span < 0.60)):
            c.status = ABSENT
            c.confidence = 0.70
        elif rel_ink < 0.45:
            c.confidence = float(min(c.confidence, 0.70))


# ----------------------------------------------------------------------------- main API
LAYOUTS = {"practical": 5, "theory": 10}      # selectable attendance columns per sheet type


def _lean(vt, x):
    """dx/dy of a vertical rule at x (column lines lean differently across an obliquely photographed page)."""
    return vt[0] + vt[1] * x


def _roll_text_info(table, top, bot, x0, x1, vt, P):
    """(is_roll_row, xmin, xmax) for one band: is there a printed roll number inside it, and where does it start/end?
    Works on any layout - header rows, blank rows and slivers of a neighbouring row do not qualify."""
    H, W = table.shape[:2]
    xc = (x0 + x1) / 2
    ya, yb = int(_line_y(top, xc)), int(_line_y(bot, xc))
    if not 0.6 * P <= yb - ya <= 1.5 * P:
        return False, 0.0, 0.0
    sh = _lean(vt, xc) * ((ya + yb) / 2 - H / 2)
    cell = type("Row", (), {})()
    cell.left_box = cell.box = (0, ya, 0, yb)
    tl = _text_line(table, cell, max(0, int(x0 + sh)), min(W, int(x1 + sh)))
    if tl is None:
        return False, 0.0, 0.0
    _, xmax, ymin, ymax, xmin = tl
    w, h = (xmax - xmin + 1) / 4.0, (ymax - ymin + 1) / 4.0
    pad = max(2, int(0.2 * (yb - ya)))
    cy = (ymin + ymax) / 8.0 - pad                       # text centre relative to the band's top edge
    ok = (3.5 <= w / max(h, 1) <= 12 and w >= 0.5 * (x1 - x0) and 0.18 * P <= h <= 0.8 * P
          and 0.0 <= cy <= (yb - ya))
    return ok, xmin / 4.0, xmax / 4.0


def _analyse_table(table, vt):
    """Row rules + which bands are student rows (they carry a printed roll number). None if unusable."""
    lines, P, _ = detect_rows(table)
    if len(lines) < 4 or P <= 0:
        return None
    x0, x1 = roll_column(table)
    info = [_roll_text_info(table, lines[i], lines[i + 1], x0, x1, vt, P) for i in range(len(lines) - 1)]
    flags = [f for f, _, _ in info]
    for i in range(1, len(flags) - 1):           # one smudged roll number must not split the list
        if not flags[i] and flags[i - 1] and flags[i + 1]:
            flags[i] = True
    run, start = (0, 0), None
    for i, f in enumerate(flags + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if i - start > run[1] - run[0]:
                run = (start, i)
            start = None
    lo, hi = run
    drift = 0.0
    if hi - lo >= 6:
        # The run can start/end with header rows ("Roll No.", the date row) glued on by the gap bridging above.
        # Two tells, either one trims the row:
        #  1. header text is narrower than a printed roll number (ink noise only ever makes text wider);
        #  2. header text sits somewhere else than the roll numbers: printed roll numbers drift only slowly from
        #     one row to the next (tilt / curved paper), so an end row whose text starts or ends far from its
        #     nearest roll-number neighbour is not a student row. Compared with the neighbour only - never with a
        #     fitted line - so a sheet that bends or shifts half-way down is not eaten away from its ends.
        widths = [info[i][2] - info[i][1] for i in range(lo, hi) if info[i][0]]
        medw = float(np.median(widths))
        tol = max(4.5, 0.15 * P)

        def jumps(i, step):
            j = i + step
            while lo <= j < hi and not info[j][0]:
                j += step
            if not lo <= j < hi:
                return False
            return abs(info[i][1] - info[j][1]) > tol or abs(info[i][2] - info[j][2]) > tol

        off_lo = lambda i: (not info[i][0]) or (info[i][2] - info[i][1]) < 0.85 * medw or jumps(i, 1)
        off_hi = lambda i: (not info[i][0]) or (info[i][2] - info[i][1]) < 0.85 * medw or jumps(i, -1)
        while hi - lo > 3 and off_lo(lo):
            lo += 1
        while hi - lo > 3 and off_hi(hi - 1):
            hi -= 1
        xm = [info[i][1] for i in range(lo, hi) if info[i][0]]
        if len(xm) >= 4:                               # px the roll column wanders down the table: 0 = level
            drift = abs(float(np.median(np.diff(xm)))) * (hi - lo)
    return dict(lines=lines, P=P, run=(lo, hi), count=hi - lo, drift=drift)


def table_candidates(img):
    """Every plausible way of cutting the table out of the photo: (table, column-lean model)."""
    out = []
    try:
        q = find_table_quad(img)
    except Exception:
        q = None
    if q is not None:
        w = int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[3] - q[2])))
        h = int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2])))
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
        out.append((cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, dst), (w, h), flags=cv2.INTER_CUBIC,
                                        borderMode=cv2.BORDER_REPLICATE), (0.0, 0.0)))
    try:
        d = deskew_table(img)
    except Exception:
        d = None
    if d is not None:
        out.append(d)
    if not out:
        t, ok = _rectify_hull(img)
        if ok:
            out.append((t, (0.0, 0.0)))
    return out


def scan_sheet(img, expt_no: int | None = None, n_students: int | None = None, layout: str = "practical") -> ScanResult:
    """Scan attendance sheet table.
    If expt_no is provided (1-based), res.cells holds that column.
    If expt_no is None, res.all_columns holds all columns (1..n_expts), and res.cells defaults to column 1.
    layout 'practical': 5 x (Attd/Sign, Remark) column pairs.  'theory': 10 single date columns."""
    warnings = []
    best = None
    for table_, vt_ in table_candidates(img):
        an_ = _analyse_table(table_, vt_)
        if an_ is None:
            continue
        # most student rows wins; on a tie the better-levelled cut (roll column runs straight down) wins
        if best is None or an_["count"] > best[2]["count"] or (
                an_["count"] == best[2]["count"] and an_["drift"] < best[2]["drift"] - 3.0):
            best = (table_, vt_, an_)
    if best is None or best[2]["count"] < 3:
        # Reading a photo whose table we could not even locate produces confident nonsense (everything blank/AB).
        warnings.append("Couldn't find the attendance table in this photo (the printed grid lines or roll numbers are "
                        "not visible enough - usually a low-resolution or badly tilted photo). Retake it from above, "
                        "with the whole table in frame and at least ~1200 px wide (use the camera, not a screenshot).")
        t0 = best[0] if best else img
        return ScanResult(t0, 0, LAYOUTS.get(layout, 5), [], warnings, t0)
    table, vt, an = best
    H, Wt = table.shape[:2]
    lines, P = an["lines"], an["P"]
    bands = [(lines[i], lines[i + 1]) for i in range(an["run"][0], an["run"][1])]
    if n_students and len(bands) > n_students:
        bands = bands[:n_students]

    yh = _line_y(bands[0][0], 0.8 * Wt) - 0.5 * P             # height at which the column lines were measured
    n_expts = LAYOUTS.get(layout, 5)
    # detect_columns always locates 11 vertical lines (10 sub-columns):
    # theory:    10 date cols   → xs[c-1] to xs[c]  for c_idx 1..10
    # practical: 5 × (Attd+Rem) → xs[2*(c-1)] to xs[2*(c-1)+1] for c_idx 1..5
    n_subcols = 10   # always 10 sub-columns (11 lines) on both sheet types
    xs = detect_columns(table, yh + 0.5 * P, P, n_cols=n_subcols)

    def at(x, y):                                              # where a column line really is at height y
        return x + _lean(vt, x) * (y - yh)

    gray = cv2.cvtColor(table, cv2.COLOR_BGR2GRAY)
    paper = float(np.percentile(gray, 70))
    dbg = table.copy()

    # Determine which columns to scan
    cols_to_scan = list(range(1, n_expts + 1)) if expt_no is None else [expt_no]

    all_columns_res = {}
    header_crops = {}
    for c_idx in cols_to_scan:
        if layout == "theory":
            x0, x1 = xs[c_idx - 1], xs[c_idx]
        else:
            x0, x1 = xs[2 * (c_idx - 1)], xs[2 * (c_idx - 1) + 1]

        # Extract header crop above row 0 (where date is written)
        first_top = bands[0][0]
        y_top_first = int(_line_y(first_top, (x0 + x1) / 2))
        hx0 = max(0, int(at(x0, y_top_first)))
        header_right = xs[2 * c_idx] if layout == "practical" else x1
        hx1 = min(Wt, int(at(header_right, y_top_first)))
        if y_top_first > 10 and hx1 > hx0:
            header_top = max(0, y_top_first - int(4 * P))
            header_crops[c_idx] = table[header_top:y_top_first, hx0:hx1]
        else:
            header_crops[c_idx] = None

        col_cells, feats, crops = [], [], []
        for i, (top, bot) in enumerate(bands):
            ym = (_line_y(top, (x0 + x1) / 2) + _line_y(bot, (x0 + x1) / 2)) / 2
            cx0, cx1 = int(at(x0, ym)), int(at(x1, ym))
            xcell = (cx0 + cx1) / 2
            ya, yb = int(_line_y(top, xcell)), int(_line_y(bot, xcell))
            ya, yb = max(0, ya), min(H, yb)
            if yb - ya < 8 or cx1 - cx0 < 8 or cx0 < 0:
                continue
            ix, iy = int(0.06 * (cx1 - cx0)), int(0.14 * (yb - ya))
            crop = table[ya + iy: yb - iy, cx0 + ix: cx1 - ix]
            if crop.size == 0:
                continue
            st, conf, inkr, wf, rf = classify_cell(crop, paper)
            feats.append(cell_features(crop, paper))
            crops.append(crop)
            nr = int(at(xs[0], ym))
            xname = nr / 2
            lb = (0, max(0, int(_line_y(top, xname))), nr, min(H, int(_line_y(bot, xname))))
            col_cells.append(CellResult(i, st, conf, inkr, wf, rf, (cx0, ya, cx1, yb), left_box=lb))

        refine_with_sheet_context(col_cells, feats)
        # Skip heavy local RapidOCR per cell if Gemini or single column mode
        if len(cols_to_scan) == 1:
            for c, crop in zip(col_cells, crops):
                if c.status == BLANK:
                    continue
                ab = ab_text_score(crop)
                c.ab_text = ab
                if ab >= 0.6:
                    c.status, c.confidence = ABSENT, max(c.confidence if c.status == ABSENT else 0.0, 0.5 + 0.5 * ab)

        all_columns_res[c_idx] = col_cells

    primary_col = expt_no if expt_no is not None else 1
    selected_cells = all_columns_res.get(primary_col, [])

    # Debug visualization for scanned columns
    dbg = render_debug_image(table, all_columns_res, cols_to_scan=cols_to_scan)

    return ScanResult(table, len(bands), n_expts, selected_cells, warnings, dbg,
                      name_right=int(xs[0]), vt=vt, all_columns=all_columns_res,
                      column_headers=header_crops)


def render_debug_image(table, all_columns, cols_to_scan=None, status_overrides=None, highlight_col=None):
    """Render an annotated image of the attendance table with colored bounding boxes and row numbers.
    - Green: Present
    - Red: Absent
    - Grey: Blank
    - status_overrides: optional dict mapping (col_idx, row_idx) -> "Present" / "Absent" / "Blank" or P/AB/BLANK
    - highlight_col: col_idx to highlight with thicker border
    """
    dbg = table.copy()
    if cols_to_scan is None:
        cols_to_scan = sorted(all_columns.keys())

    first_col = cols_to_scan[0] if cols_to_scan else 1

    for c_idx in cols_to_scan:
        is_hl = (highlight_col is not None and c_idx == highlight_col)
        thickness = 3 if is_hl else 2
        for c in all_columns.get(c_idx, []):
            x0_, ya_, x1_, yb_ = c.box
            st = c.status
            if status_overrides and (c_idx, c.row) in status_overrides:
                override = status_overrides[(c_idx, c.row)]
                if isinstance(override, str):
                    st = {"Present": PRESENT, "Absent": ABSENT, "Blank": BLANK}.get(override, st)
                else:
                    st = override

            col = {PRESENT: (0, 170, 0), ABSENT: (0, 0, 220), BLANK: (150, 150, 150)}.get(st, (150, 150, 150))
            cv2.rectangle(dbg, (x0_, ya_), (x1_, yb_), col, thickness)
            if c_idx == first_col:
                cv2.putText(dbg, str(c.row + 1), (max(4, x0_ - 45), int((ya_ + yb_) / 2) + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 3, cv2.LINE_AA)
                cv2.putText(dbg, str(c.row + 1), (max(4, x0_ - 45), int((ya_ + yb_) / 2) + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 0) if st == PRESENT else (0, 0, 230), 2, cv2.LINE_AA)
    return dbg


def render_column_preview(table, all_columns, col_idx, status_overrides=None, name_right=None):
    """Render a compact side-by-side crop: student names on left + active attendance column on right.
    Includes row numbers and live colored bounding boxes according to status_overrides.
    """
    if col_idx not in all_columns or not all_columns[col_idx]:
        return None

    annotated = render_debug_image(table, {col_idx: all_columns[col_idx]}, cols_to_scan=[col_idx],
                                   status_overrides=status_overrides, highlight_col=col_idx)

    H, W = table.shape[:2]
    nr = name_right if name_right is not None else int(W * 0.35)
    nr = max(50, min(W - 50, nr))

    c_cells = all_columns[col_idx]
    x0 = max(0, min(c.box[0] for c in c_cells) - 8)
    x1 = min(W, max(c.box[2] for c in c_cells) + 8)

    names_part = annotated[:, :nr]
    col_part = annotated[:, x0:x1]

    divider = np.full((H, 4, 3), (80, 80, 80), dtype=np.uint8)
    preview = np.hstack([names_part, divider, col_part])
    return preview


# ----------------------------------------------------------------------------- built-in roll-number reader
# The roll numbers are printed in one fixed font, so no general-purpose OCR is needed: the last four digits of each
# row's printed number are cut out and classified by a tiny digit model (digits.npz, trained from labelled sheets with
# train_digits.py). Each row is then scored against every student on the roster and the rows are combined through the
# fact that a sheet lists students consecutively - so a few unclear digits never decide who a row belongs to.
DIGITS_PATH = Path(__file__).with_name("digits.npz")
_DIGITS = None
JUMP_COST = 1.5          # cost of "a student was skipped here" (real skips are rare; noise must not cause them)
MIN_MARGIN = 0.10        # required evidence per row for the best start student over the runner-up
_ALIGN = [(dx, sc) for dx in (-10, -5, 0, 5, 10) for sc in (0.94, 1.0, 1.06)]


def roll_column(t):
    """x range (inside the printed rules) of the Roll No column of the rectified table."""
    H, W = t.shape[:2]
    try:
        m = _printed_mask(t)
        vs = _hough_rules(m[:, :int(.2 * W)], False, 0.25 * H)
        cl = sorted(g["pos"] for g in _cluster_rules(vs, False, H / 2, 0.01 * W)
                    if g["extent"] >= 0.25 * H and g["pos"] < 0.16 * W)
        if len(cl) >= 2 and 0.04 * W < cl[-1] - cl[-2] < 0.14 * W:
            return int(cl[-2]) + 3, int(cl[-1]) - 3
    except Exception:
        pass
    return int(.033 * W) + 3, int(.118 * W) - 3


def _text_line(t, c, x0, x1):
    """Find the printed roll-number text in one row's Roll No cell -> (gray_4x, x_of_last_glyph, y_top, y_bottom)."""
    _, ya, _, yb = c.left_box or c.box
    pad = max(2, int(0.2 * (yb - ya)))
    crop = t[max(0, ya - pad):yb + pad, x0:x1]
    if crop.size == 0:
        return None
    g = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    b[(b > 0).mean(1) > 0.6] = 0                         # horizontal printed rules are not text
    b[:, (b > 0).mean(0) > 0.7] = 0                      # vertical printed rules neither
    b[:, :10] = 0
    b[:, -10:] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    keep = np.zeros_like(b)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a >= 12 and x > 10 and x + w < b.shape[1] - 10:     # drop specks and anything glued to the border
            keep[lab == i] = 255
    prof = (keep > 0).sum(1).astype(float)
    if prof.max() < 5:
        return None
    on = (prof > 0.15 * prof.max()).astype(np.uint8)
    on = cv2.morphologyEx(on.reshape(-1, 1), cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8)).ravel() > 0   # digit strokes split into 2 runs
    best, i = (0.0, None), 0
    while i < len(on):                                   # the strongest run of rows is the text line
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            if prof[i:j].sum() > best[0]:
                best = (prof[i:j].sum(), (i, j - 1))
            i = j
        else:
            i += 1
    if best[1] is None:
        return None
    ymin, ymax = best[1]
    cols = np.where(keep[max(0, ymin - 3):ymax + 4].sum(0) > 0)[0]
    return (g, int(cols.max()), int(ymin), int(ymax), int(cols.min())) if len(cols) >= 10 else None


def _cell_vec(g, xmax, yc, dw, k, dx=0, sc=1.0):
    """Normalised pixels of the k-th of the last four digits (digits are equally wide in this font).
    dw = width of one digit (4x pixels), taken from the whole sheet so a few noisy rows can't distort it."""
    dw = dw * sc
    a, b = int(round(xmax + dx - (4 - k) * dw)), int(round(xmax + dx - (3 - k) * dw))
    half = dw / 0.80 / 2
    y0, y1 = int(yc - half - 5), int(yc + half + 6)
    cell = g[max(0, y0):max(y0 + 4, y1), max(0, a):max(a + 3, b)]
    if cell.size == 0:
        return None
    v = 255 - cv2.resize(cell, (12, 18), interpolation=cv2.INTER_AREA).astype(np.float32)
    return ((v - v.min()) / max(1e-6, v.max() - v.min())).ravel()


class _KNN:
    def __init__(self, X, y, k=5):
        self.X, self.y, self.k, self.n2 = X, y, k, (X ** 2).sum(1)

    def proba(self, V):
        d = np.maximum(self.n2[None, :] + (V ** 2).sum(1)[:, None] - 2 * V @ self.X.T, 0)
        idx = np.argsort(d, 1)[:, :self.k]
        P = np.full((len(V), 10), 1e-3)
        for i in range(len(V)):
            for j in idx[i]:
                P[i, self.y[j]] += 1.0 / (np.sqrt(d[i, j]) + 1e-3)
        return P / P.sum(1, keepdims=True)


def _digit_model():
    global _DIGITS
    if _DIGITS is None:
        _DIGITS = False
        if DIGITS_PATH.exists():
            z = np.load(DIGITS_PATH)
            _DIGITS = _KNN(z["X"].astype(np.float32) / 255.0, z["y"].astype(int))
    return _DIGITS or None


def locate_roll_text(res: ScanResult):
    """-> (per-row text lines, (digit width, typical right edge) in 4x px, roll column x-range) or None."""
    t = res.rectified
    x0, x1 = roll_column(t)
    xc = (x0 + x1) / 2
    lines = []
    for c in res.cells:
        _, la, _, lb = c.left_box or c.box
        sh = int(_lean(res.vt, xc) * ((la + lb) / 2 - t.shape[0] / 2))
        lines.append(_text_line(t, c, max(0, x0 + sh), min(t.shape[1], x1 + sh)))
    good = [tl for tl in lines if tl]
    if len(good) < max(4, 0.6 * len(lines)):
        return None
    widths = np.array([tl[1] - tl[4] + 1 for tl in good], float)
    medw = float(np.median(widths))
    xm = float(np.median([tl[1] for tl in good]))
    dw = 0.1061 * medw          # 9 printed characters; the last four are digits of equal width
    return lines, (dw, xm), (x0, x1)


def _row_anchor(tl, ref):
    """Right edge of the last digit: this row's own, unless stray ink pushed it far from the sheet's typical edge."""
    xr = tl[1]
    return xr if abs(xr - ref[1]) <= 12 else ref[1]


def digit_training_samples(res: ScanResult, row_keys):
    """(X uint8, y) glyph samples from a sheet whose students are known (row_keys[i] like 'AD1027')."""
    loc = locate_roll_text(res)
    if loc is None:
        return np.zeros((0, 216), np.uint8), np.zeros(0, np.uint8)
    lines, ref, _ = loc
    X, y = [], []
    for tl, key in zip(lines, row_keys):
        if not tl or not key or not str(key)[-4:].isdigit():
            continue
        g, _xm, ymin, ymax = tl[:4]
        xmax = _row_anchor(tl, ref)
        for dx in (-6, 0, 6):
            for sc in (0.97, 1.0, 1.03):
                for k in range(4):
                    v = _cell_vec(g, xmax, (ymin + ymax) / 2, ref[0], k, dx, sc)
                    if v is not None:
                        X.append((v * 255).astype(np.uint8))
                        y.append(int(str(key)[-4:][k]))
    return np.array(X, np.uint8).reshape(-1, 216), np.array(y, np.uint8)


def roll_scores(res: ScanResult, roster_keys):
    """S[r][j] in [0,1]: how well row r's printed number matches roster student j (best of several alignments)."""
    model, loc = _digit_model(), locate_roll_text(res)
    if model is None or loc is None:
        return None
    lines, ref, _ = loc
    kd = [[int(ch) for ch in k[-4:]] if str(k)[-4:].isdigit() else [0, 0, 0, 0] for k in roster_keys]
    S = np.full((len(lines), len(roster_keys)), 0.2)
    for r, tl in enumerate(lines):
        if not tl:
            continue
        g, _xm, ymin, ymax = tl[:4]
        xmax = _row_anchor(tl, ref)
        best = np.full(len(roster_keys), -1e9)
        for dx, sc in _ALIGN:
            V = [_cell_vec(g, xmax, (ymin + ymax) / 2, ref[0], k, dx, sc) for k in range(4)]
            if any(v is None for v in V):
                continue
            lp = np.log(model.proba(np.array(V)))
            best = np.maximum(best, np.array([sum(lp[k][d[k]] for k in range(4)) / 4 for d in kd]))
        S[r] = np.exp(best)
    return S


def _dp_offsets(S, jump=JUMP_COST):
    n, R = S.shape
    INF, O = 1e9, R - 1
    dp, back = np.full((n, O + 1), INF), np.zeros((n, O + 1), int)
    for o in range(min(O + 1, R)):
        dp[0][o] = 1 - S[0][o]
    for r in range(1, n):
        best, arg = INF, 0
        for o in range(O + 1):
            if r + o < R:
                stay, jp = dp[r - 1][o], best + jump
                prev, pa = (stay, o) if stay <= jp else (jp, arg)
                if prev < INF:
                    dp[r][o], back[r][o] = prev + 1 - S[r][r + o], pa
            if dp[r - 1][o] < best:
                best, arg = dp[r - 1][o], o
    o = int(np.argmin(dp[n - 1]))
    offs = [0] * n
    for r in range(n - 1, -1, -1):
        offs[r], o = o, back[r][o]
    return offs


def match_rows_builtin(res: ScanResult, roster_keys):
    """Identify the student on every row from the printed roll numbers, with no external OCR.
    -> (aligned [(key, verified)], info) or None if the reader isn't available / the evidence is too weak."""
    S = roll_scores(res, roster_keys)
    if S is None:
        return None
    n, R = S.shape
    if n < 3 or R < n:
        return None
    offs = _dp_offsets(S)
    totals = sorted(sum(1 - S[i][i + o] for i in range(n)) for o in range(R - n + 1))
    margin = (totals[1] - totals[0]) / n if len(totals) > 1 else 1.0
    if margin < MIN_MARGIN:
        return None
    out = []
    for r in range(n):
        j = r + offs[r]
        steady = (r == 0 or offs[r - 1] == offs[r]) and (r == n - 1 or offs[r + 1] == offs[r])
        out.append((roster_keys[j] if j < R else None, bool(steady and j < R)))
    return out, dict(margin=float(margin), skips=len(set(offs)) - 1)


# ----------------------------------------------------------------------------- roll numbers
# OCR is OPTIONAL. Matching rows to students works without it (faculty picks where the sheet starts); OCR is used
# to confirm / correct that assignment when an engine is installed. Supported: rapidocr (old or new package) or
# Tesseract (+ pytesseract).
_RAPID = None
_RAPID_KIND = None


def _rapid():
    global _RAPID, _RAPID_KIND
    if _RAPID is None:
        _RAPID = False
        try:
            from rapidocr_onnxruntime import RapidOCR          # pip install rapidocr-onnxruntime (Python <= 3.12)
            _RAPID, _RAPID_KIND = RapidOCR(), "rapidocr"
        except Exception:
            try:
                from rapidocr import RapidOCR                  # pip install rapidocr onnxruntime (newer package)
                _RAPID, _RAPID_KIND = RapidOCR(), "rapidocr2"
            except Exception:
                _RAPID = False
    return _RAPID or None


def _rapid_lines(img):
    """[(y_centre, text, confidence)] for every text line found, whichever RapidOCR package is installed."""
    eng = _rapid()
    if eng is None:
        return []
    try:
        if _RAPID_KIND == "rapidocr":
            det, _ = eng(img)
            return [((min(p[1] for p in box) + max(p[1] for p in box)) / 2, txt, float(conf))
                    for box, txt, conf in (det or [])]
        out = eng(img)
        if getattr(out, "boxes", None) is None:
            return []
        return [((float(np.min(b[:, 1])) + float(np.max(b[:, 1]))) / 2, str(t), float(c))
                for b, t, c in zip(out.boxes, out.txts, out.scores)]
    except Exception:
        return []


def _tesseract_ok():
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def ocr_engine():
    """Which *external* OCR is usable on this machine: 'rapidocr', 'rapidocr2', 'tesseract' or None."""
    if _rapid():
        return _RAPID_KIND
    if _tesseract_ok():
        return "tesseract"
    return None


_DIGIT_FIX = str.maketrans("OQDILSBZG", "001115826")       # letters OCR confuses with digits


def clean_roll(txt):
    """Normalise OCR text of a printed roll no. (B25AD1027) to a 6-char key 'AD1027'.
    Unknown branch -> '__1027' ('_' matches anything).  None if there are not four digits."""
    t = re.sub(r"[^A-Z0-9]", "", str(txt).upper())
    m = re.search(r"(AD|EL|ET|CO|IT|ME|CE)([0-9OQDILSBZG]{4})", t)
    if m:
        d = m.group(2).translate(_DIGIT_FIX)
        if d.isdigit():
            return m.group(1) + d
    m = re.search(r"([0-9]{4})$", t) or re.search(r"([0-9]{4})", t)
    return "__" + m.group(1) if m else None


def _tess_roll(strip):
    import pytesseract
    g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    g = cv2.copyMakeBorder(g, 12, 12, 12, 12, cv2.BORDER_REPLICATE)
    for th in (cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
               cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)):
        txt = pytesseract.image_to_string(
            th, config="--psm 7 -c tessedit_char_whitelist=B0123456789ADELT").strip()
        r = clean_roll(txt)
        if r:
            return r
    return None


def read_rolls(res: ScanResult):
    """OCR the printed roll number of every detected row (same order as res.cells) -> list of 'AD1027' / '__1027' / None.
    Returns all-None when no engine is installed (matching then relies on the chosen start student)."""
    t = res.rectified
    W = t.shape[1]
    eng = ocr_engine()
    if eng is None:
        return [None] * len(res.cells)
    if eng in ("rapidocr", "rapidocr2"):
        # one pass over the printed Roll/Name columns (x2 upscale for small print), then give each line to its row
        x1 = int(0.22 * W)
        left = cv2.resize(t[:, :x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        lines = [(y / 2, txt) for y, txt, _c in _rapid_lines(left)]
        out = []
        for c in res.cells:
            _, ya, _, yb = c.left_box or c.box
            h = yb - ya
            hits = sorted((abs(y - (ya + yb) / 2), txt) for y, txt in lines if ya - 0.1 * h <= y <= yb + 0.1 * h)
            r = next((r for r in (clean_roll(txt) for _, txt in hits) if r), None)
            if r is None and h > 4:                    # second chance: this row alone, bigger
                strip = cv2.resize(t[max(0, ya):yb, int(.03 * W):int(.2 * W)], None, fx=4, fy=4,
                                   interpolation=cv2.INTER_CUBIC)
                r = next((r for r in (clean_roll(x) for _, x, _c in _rapid_lines(strip)) if r), None)
            out.append(r)
        return out
    out = []
    for c in res.cells:
        _, ya, _, yb = c.left_box or c.box
        strip = t[max(0, ya + 2): max(1, yb - 1), int(.04 * W): int(.16 * W)]
        out.append(_tess_roll(strip) if strip.size else None)
    return out


def _ham(a, b):
    """Position-wise differences between two 6-char roll keys; '_' in either matches anything."""
    return sum(1 for x, y in zip(a, b) if x != "_" and y != "_" and x != y) + abs(len(a) - len(b))


def align_to_roster(readings, roster_keys):
    """Map detected rows -> roster entries.

    Sheets list students in roll order but may skip some (cross-batch students) and OCR makes occasional mistakes.
    Find a monotone mapping row r -> roster index r+offset (offset only ever grows: a skipped student) that best
    agrees with what OCR read, scoring by *how many characters differ* so one misread digit still counts as
    evidence.  Returns [(roster_key, verified)]; verified = the printed number read exactly as that student (or the
    row sits between two exact reads with the same offset)."""
    n, R = len(readings), len(roster_keys)

    def cost(r, o):
        x = readings[r]
        if x is None:
            return 0.35
        return min(1.0, 0.4 * _ham(x, roster_keys[r + o]))

    INF = 1e9
    O = max(1, R - 1)
    dp = [[INF] * (O + 1) for _ in range(n)]
    back = [[0] * (O + 1) for _ in range(n)]
    for o in range(O + 1):
        if o < R:
            dp[0][o] = cost(0, o)
    for r in range(1, n):
        best, arg = INF, 0                 # cheapest previous state with a *smaller* offset
        for o in range(O + 1):
            if r + o < R:
                stay, jump = dp[r - 1][o], best + 0.5
                prev, pa = (stay, o) if stay <= jump else (jump, arg)
                if prev < INF:
                    dp[r][o] = prev + cost(r, o)
                    back[r][o] = pa
            if dp[r - 1][o] < best:
                best, arg = dp[r - 1][o], o
    o = min(range(O + 1), key=lambda k: dp[n - 1][k])
    offs = [0] * n
    for r in range(n - 1, -1, -1):
        offs[r] = o
        o = back[r][o]
    out = []
    for r in range(n):
        j = r + offs[r]
        key = roster_keys[j] if j < R else None
        out.append((key, key is not None and readings[r] is not None and _ham(readings[r], key) == 0))
    anchors = [r for r in range(n) if out[r][1]]
    final = list(out)
    for r in range(n):
        if out[r][1] or out[r][0] is None:
            continue
        before = max((a for a in anchors if a < r), default=None)
        after = min((a for a in anchors if a > r), default=None)
        if before is None or after is None or not offs[before] == offs[after] == offs[r]:
            continue
        # unreadable, or off by a single character between two exact reads with the same offset -> trust the order
        if readings[r] is None or _ham(readings[r], out[r][0]) <= 1:
            final[r] = (out[r][0], True)
    return final


def assign_in_order(n_rows, roster_keys, start_key):
    """No usable OCR: rows are consecutive roster entries starting at the student the faculty named."""
    start = roster_keys.index(start_key) if start_key in roster_keys else 0
    return [(roster_keys[start + i] if start + i < len(roster_keys) else None, True) for i in range(n_rows)]
