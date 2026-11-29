"""Scan a sheet photo -> (ScanResult, review dataframe, info dict).

Cell classification order:
  1. Gemini Vision (free tier) — if API key provided  [most accurate]
  2. Random Forest (built-in model.json)              [87-93%, no key needed]
  Fallback applies per-cell: Gemini result used when available, RF fills the rest.
"""
import cv2
import numpy as np
import pandas as pd
import scanner

try:
    import gemini_classifier
    _GEMINI_MODULE = True
except ImportError:
    _GEMINI_MODULE = False

REVIEW_BELOW = 0.85      # default: anything under this confidence must be looked at by a human


def scan_to_rows(img_bytes: bytes, expt: int | None, roster: pd.DataFrame, batch: str | None = None,
                 layout: str = "practical", review_below: float = REVIEW_BELOW,
                 start_key: str | None = None, gemini_api_key: str | None = None):
    """-> (ScanResult, review dataframe | None, info dict).
    If expt is None, scans ALL columns at once.
    info keys: mode ('ocr'|'order'|'manual'), engine, margin, skips, classifier, col_idx.
    col_idx: the 1-based column index the review rows belong to (1 when all-columns mode).
    """
    img = scanner.load_image(img_bytes)
    res = scanner.scan_sheet(img, int(expt) if expt is not None else None,
                             28 if layout == "practical" else None, layout)
    # col_idx = which column the review rows come from (primary column in all-columns mode = 1)
    pri_col_idx = expt if expt is not None else 1
    info = dict(mode="order", ocr_share=0.0, engine=scanner.ocr_engine(),
                margin=None, skips=0, classifier="random_forest", col_idx=pri_col_idx)
    if not res.n_rows_found:
        return res, None, info

    # ------------------------------------------------------------------ Gemini Vision (All columns or single)
    uncertain_cells = {}
    header_crops = getattr(res, "column_headers", {})
    if _GEMINI_MODULE and gemini_classifier.is_available(gemini_api_key):
        t = res.rectified
        crops_grid = {}
        for c_idx, cell_list in res.all_columns.items():
            col_crops = [None] * res.n_rows_found
            for c in cell_list:
                x0, ya, x1, yb = c.box
                ix, iy = int(0.04 * (x1 - x0)), int(0.08 * (yb - ya))
                crop = t[max(0, ya + iy): yb - iy, max(0, x0 + ix): x1 - ix]
                col_crops[c.row] = crop if crop.size > 0 else None
            crops_grid[c_idx] = col_crops

        gemini_res = gemini_classifier.classify_grid_gemini(crops_grid, gemini_api_key, header_crops=header_crops)
        if gemini_res and isinstance(gemini_res, dict):
            gemini_grid = gemini_res.get("grid", {})
            res.column_dates = gemini_res.get("dates", {})
            info["classifier"] = "gemini (all columns)"
            for c_idx, results in gemini_grid.items():
                if c_idx in res.all_columns:
                    for cell in res.all_columns[c_idx]:
                        gstatus, gconf = results[cell.row]
                        if gstatus is None:
                            uncertain_cells[c_idx, cell.row] = "Gemini could not read this cell"
                            continue
                        if (cell.status == "P") != (gstatus == "P") and cell.confidence >= 0.70:
                            uncertain_cells[c_idx, cell.row] = "local and Gemini readings disagree"
                        cell.status = gstatus
                        cell.confidence = gconf
        else:
            info["classifier"] = "random_forest (gemini fallback)"

    # Detect active columns (ignore completely blank future/unused columns)
    active_cols = []
    for c_idx, cell_list in res.all_columns.items():
        has_date = bool(res.column_dates.get(c_idx))
        has_marks = any(c.status in ("P", "AB") for c in cell_list)
        if has_date or has_marks:
            active_cols.append(c_idx)
    res.active_columns = [expt] if expt is not None else active_cols

    # Re-render debug image to reflect updated cell statuses
    res.debug = scanner.render_debug_image(res.rectified, res.all_columns, cols_to_scan=res.active_columns)


    # ------------------------------------------------------------------ Roll-number matching
    # Match identity using the widest set of readable rows, then join by physical row.
    res.cells = max(res.all_columns.values(), key=len)
    keys = list(roster["key"])
    built = scanner.match_rows_builtin(res, keys)       # 1) built-in digit reader
    if built is not None:
        aligned, binfo = built
        readings = [None] * len(aligned)
        info.update(mode="ocr", engine="built-in reader",
                    margin=binfo["margin"], skips=binfo["skips"], ocr_share=None)
    else:
        readings = scanner.read_rolls(res)              # 2) optional external OCR
        aligned = scanner.align_to_roster(readings, keys) if any(readings) else None
        exact = sum(1 for r, (k, _) in zip(readings, aligned or [])
                    if r and k and scanner._ham(r, k) == 0) / max(1, len(readings))
        info["ocr_share"] = exact
        if aligned is not None and exact >= 0.35:
            info["mode"] = "ocr"
        else:                                           # 3) in-order from first student
            if start_key is None and batch is not None:
                sub = list(roster[roster["batch"] == batch]["key"])
                start_key = sub[0] if sub else None
            if start_key is None:
                aligned = [(None, False)] * len(readings)
                info["mode"] = "manual"
            else:
                aligned = scanner.assign_in_order(len(readings), keys, start_key)

    by_key = roster.set_index("key")
    rows = []
    identities = {c.row: (printed, key, verified)
                  for c, printed, (key, verified) in zip(res.cells, readings, aligned)}
    row_examples = {cell.row: cell for cells in res.all_columns.values() for cell in cells}
    for c_idx, col_cells in res.all_columns.items():
        col_date = res.column_dates.get(c_idx)
        by_row = {cell.row: cell for cell in col_cells}
        for row in sorted(row_examples):
            c = by_row.get(row)
            printed, key, verified = identities.get(row, (None, None, False))
            stu = by_key.loc[key] if key else None
            reasons = []
            if key is not None and not verified:
                reasons.append("name not confirmed from printed roll no")
            if key is None:
                reasons.append("no student for this row")
            if (c_idx, row) in uncertain_cells:
                reasons.append(uncertain_cells[c_idx, row])
            if c is None:
                reasons.append("attendance cell could not be cropped")
            elif c.confidence < review_below:
                reasons.append("low confidence")
            rows.append(dict(i=row, key=key, col=c_idx, date=col_date,
                             roll=stu.roll_no if stu is not None else "",
                             name=stu["name"] if stu is not None else "(choose student)",
                             printed=(printed or "-").replace("_", "?"), verified=verified,
                             auto="Present" if c and c.status == "P" else "Absent", kind=c.status if c else None,
                             conf=round(c.confidence, 2) if c else 0.0, reason=", ".join(reasons)))
    if not rows:
        return res, None, info
    df = pd.DataFrame(rows)
    df["final"] = df["auto"]
    return res, df, info
