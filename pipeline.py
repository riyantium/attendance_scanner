"""Scan a sheet photo -> (ScanResult, review dataframe, share of rows whose printed roll no was read)."""
import pandas as pd
import scanner

REVIEW_BELOW = 0.85      # default: anything under this confidence must be looked at by a human


def scan_to_rows(img_bytes: bytes, expt: int, roster: pd.DataFrame, batch: str | None = None,
                 layout: str = "practical", review_below: float = REVIEW_BELOW, start_key: str | None = None):
    """-> (ScanResult, review dataframe | None, info dict).  info: mode ('ocr' | 'order'), engine, margin, skips.

    The student on each row is identified from the printed roll number: first by the built-in digit reader
    (no install needed), else by an optional external OCR, and only as a last resort assigned *in order starting at
    start_key*. The review dashboard shows the printed name next to every assignment either way."""
    img = scanner.load_image(img_bytes)
    res = scanner.scan_sheet(img, int(expt), 28 if layout == "practical" else None, layout)
    info = dict(mode="order", ocr_share=0.0, engine=scanner.ocr_engine(), margin=None, skips=0)
    if not res.n_rows_found:
        return res, None, info
    keys = list(roster["key"])
    built = scanner.match_rows_builtin(res, keys)          # 1) built-in reader of the printed roll numbers
    if built is not None:
        aligned, binfo = built
        readings = [None] * len(aligned)
        info.update(mode="ocr", engine="built-in reader", margin=binfo["margin"], skips=binfo["skips"], ocr_share=None)
    else:
        readings = scanner.read_rolls(res)                  # 2) optional external OCR (rapidocr / tesseract)
        aligned = scanner.align_to_roster(readings, keys) if any(readings) else None
        exact = sum(1 for r, (k, _) in zip(readings, aligned or []) if r and k and scanner._ham(r, k) == 0) / max(1, len(readings))
        info["ocr_share"] = exact
        if aligned is not None and exact >= 0.35:
            info["mode"] = "ocr"
        else:                                               # 3) last resort: in order from the faculty's start student
            if start_key is None and batch is not None:      # a practical sheet lists its own batch, from the first student
                sub = list(roster[roster["batch"] == batch]["key"])
                start_key = sub[0] if sub else None
            if start_key is None:                           # nothing to go on: the faculty chooses each student
                aligned = [(None, False)] * len(readings)
                info["mode"] = "manual"
            else:
                aligned = scanner.assign_in_order(len(readings), keys, start_key)
    by_key = roster.set_index("key")
    rows = []
    for c, printed, (key, verified) in zip(res.cells, readings, aligned):
        stu = by_key.loc[key] if key else None
        reasons = []
        if info["mode"] == "ocr" and not verified:
            reasons.append("name not confirmed from printed roll no")
        if key is None:
            reasons.append("no student for this row")
        if c.status == "BLANK":
            reasons.append("blank cell (counted absent)")
        elif c.confidence < review_below:
            reasons.append("low confidence")
        rows.append(dict(i=c.row, key=key, roll=stu.roll_no if stu is not None else "",
                         name=stu["name"] if stu is not None else "(choose student)",
                         printed=(printed or "-").replace("_", "?"), verified=verified,
                         auto="Present" if c.status == "P" else "Absent", kind=c.status,
                         conf=round(c.confidence, 2), reason=", ".join(reasons)))
    df = pd.DataFrame(rows)
    df["final"] = df["auto"]
    return res, df, info
