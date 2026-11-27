"""Gemini Vision classifier for attendance cells.

Strategy: stitch all cell crops for one column into a single numbered strip image,
send it to Gemini Flash in ONE API call, parse the JSON response.
This keeps usage well within the free tier (15 RPM, 1500 RPD).

Usage:
    from gemini_classifier import classify_cells_gemini
    results = classify_cells_gemini(crops, api_key)
    # results[i] -> ("P" | "AB" | "BLANK", confidence_float)
"""

import base64
import io
import json
import os
import re
import time

import cv2
import numpy as np

try:
    from google import genai
    from google.genai import types
    _SDK_OK = True
except ImportError:
    _SDK_OK = False

MODEL = "gemini-2.0-flash"          # free tier: 15 RPM, 1500 RPD
STRIP_WIDTH  = 120                   # px width of each cell crop in the strip
STRIP_HEIGHT = 80                    # px height of each cell crop in the strip
MAX_CELLS_PER_CALL = 60             # safety cap (one full sheet fits easily)

_PROMPT = """\
You are reading an Indian college attendance sheet.
The image below is a vertical strip of attendance cells from ONE column of the sheet.
Each cell is separated by a horizontal black line and labelled with a number on the left.

For EACH numbered cell, classify what is written inside:
- "P"     → student has signed (any kind of signature, initials, tick, or scribble that fills most of the cell)
- "AB"    → cell contains the letters AB, A.B, or similar absence mark (usually small, 2-3 characters)
- "BLANK" → cell is empty (no marks at all, or only a faint stray dot)

Rules:
• A signature is usually larger and more sprawling than an AB mark.
• AB marks are compact and usually written near the left side of the cell.
• If in doubt between P and AB, choose AB (safer for attendance).
• Printed grid lines do NOT count as marks.

Return ONLY a JSON array — no explanation, no markdown, no code fences.
One object per cell, in order:
[{"row": 1, "status": "P", "conf": 0.95}, {"row": 2, "status": "AB", "conf": 0.90}, ...]

conf is your confidence from 0.0 to 1.0.
"""


def _make_strip(crops: list) -> bytes:
    """Stack cell crops vertically into a labelled strip image. Returns PNG bytes."""
    label_w = 28
    out_rows = []
    sep = np.zeros((2, STRIP_WIDTH + label_w, 3), dtype=np.uint8)   # black separator

    for i, crop in enumerate(crops):
        if crop is None or crop.size == 0:
            cell = np.full((STRIP_HEIGHT, STRIP_WIDTH, 3), 240, dtype=np.uint8)
        else:
            # Convert BGR→RGB, resize to fixed size
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if crop.ndim == 3 else \
                  cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
            cell = cv2.resize(rgb, (STRIP_WIDTH, STRIP_HEIGHT), interpolation=cv2.INTER_AREA)

        # Label panel on the left
        label = np.full((STRIP_HEIGHT, label_w, 3), 230, dtype=np.uint8)
        cv2.putText(label, str(i + 1), (2, STRIP_HEIGHT // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        row_img = np.hstack([label, cell])
        out_rows.append(row_img)
        out_rows.append(sep)

    strip = np.vstack(out_rows)
    ok, buf = cv2.imencode(".png", strip)
    if not ok:
        raise RuntimeError("Could not encode strip image")
    return buf.tobytes()


def _parse_response(text: str, n: int) -> list:
    """Parse Gemini's JSON response → list of (status, conf) tuples."""
    # Strip markdown code fences if present
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Try to extract array with regex
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group())
            except json.JSONDecodeError:
                data = []
        else:
            data = []

    results = [("BLANK", 0.5)] * n
    for item in data:
        if not isinstance(item, dict):
            continue
        row = item.get("row", 0)
        if not isinstance(row, int) or not (1 <= row <= n):
            continue
        status = str(item.get("status", "BLANK")).upper().strip()
        if status not in ("P", "AB", "BLANK"):
            status = "BLANK"
        conf = float(item.get("conf", 0.75))
        conf = max(0.0, min(1.0, conf))
        results[row - 1] = (status, conf)
    return results


def classify_cells_gemini(crops: list, api_key: str,
                           retry: int = 2) -> list | None:
    """Classify a list of BGR cell crops using Gemini Vision.

    Args:
        crops:   list of np.ndarray BGR images (one per student row).
        api_key: Gemini API key (free tier is fine).
        retry:   number of retries on rate-limit errors.

    Returns:
        list of (status, confidence) tuples in the same order as crops,
        or None if Gemini is unavailable / key missing.
    """
    if not _SDK_OK:
        return None
    if not api_key:
        return None

    n = len(crops)
    if n == 0:
        return []

    # Batch into chunks of MAX_CELLS_PER_CALL
    all_results = []
    for chunk_start in range(0, n, MAX_CELLS_PER_CALL):
        chunk = crops[chunk_start: chunk_start + MAX_CELLS_PER_CALL]
        chunk_result = _call_gemini(chunk, api_key, retry)
        if chunk_result is None:
            return None
        all_results.extend(chunk_result)

    return all_results


def _make_grid_image(crops_grid: dict) -> tuple[bytes, int, int]:
    """Stitch a 2D matrix of cell crops (rows x cols) into a single labeled grid image.
    crops_grid: dict mapping col_idx (1-based) -> list of crops (one per row)
    Returns: (png_bytes, n_rows, n_cols)
    """
    col_keys = sorted(crops_grid.keys())
    n_cols = len(col_keys)
    n_rows = len(crops_grid[col_keys[0]]) if n_cols > 0 else 0

    if n_rows == 0 or n_cols == 0:
        return b"", 0, 0

    cell_w, cell_h = 75, 45
    label_w, header_h = 32, 24

    # Create canvas
    grid_w = label_w + n_cols * cell_w + (n_cols + 1) * 2
    grid_h = header_h + n_rows * cell_h + (n_rows + 1) * 2
    canvas = np.full((grid_h, grid_w, 3), 255, dtype=np.uint8)

    # Draw Column Headers
    for c_i, c_num in enumerate(col_keys):
        x = label_w + c_i * (cell_w + 2) + 2
        cv2.rectangle(canvas, (x, 0), (x + cell_w, header_h), (220, 220, 220), -1)
        cv2.putText(canvas, f"C{c_num}", (x + cell_w // 4, header_h - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

    # Place crops
    for r_i in range(n_rows):
        y = header_h + r_i * (cell_h + 2) + 2
        # Row label
        cv2.rectangle(canvas, (0, y), (label_w, y + cell_h), (235, 235, 235), -1)
        cv2.putText(canvas, f"R{r_i+1}", (3, y + cell_h // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

        for c_i, c_num in enumerate(col_keys):
            x = label_w + c_i * (cell_w + 2) + 2
            crop = crops_grid[c_num][r_i]
            if crop is not None and crop.size > 0:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if crop.ndim == 3 else cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
                resized = cv2.resize(rgb, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
            else:
                resized = np.full((cell_h, cell_w, 3), 245, dtype=np.uint8)

            canvas[y:y + cell_h, x:x + cell_w] = resized
            cv2.rectangle(canvas, (x - 1, y - 1), (x + cell_w + 1, y + cell_h + 1), (0, 0, 0), 1)

    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("Could not encode grid image")
    return buf.tobytes(), n_rows, n_cols


_GRID_PROMPT = """\
You are an expert OCR system reviewing an attendance sheet grid from an Indian college.
The image contains a matrix of attendance cells:
- Rows are student rows labeled R1, R2, R3...
- Columns are lecture/experiment sessions labeled C1, C2, C3...

Classify EVERY single cell as one of:
- "P"     -> Student signature, initial, checkmark, tick, or handwritten ink mark.
- "AB"    -> Handwritten absence mark such as 'AB', 'A.B', 'Ab', 'A'.
- "BLANK" -> Cell is empty or has only faint smudge / printed boundary line.

Rules:
1. Signatures usually take up significant space in the cell.
2. AB marks are small, concise letter marks.
3. If unsure between P and AB, output AB.

Output MUST be a pure JSON 2D dictionary mapping "R<row>" to an object of column statuses:
{
  "R1": {"C1": "P", "C2": "AB", ...},
  "R2": {"C1": "P", "C2": "P", ...}
}
Return ONLY valid JSON.
"""


def classify_grid_gemini(crops_grid: dict, api_key: str, retry: int = 2) -> dict | None:
    """Classify the entire table grid in a SINGLE Gemini 2.0 Flash API call.
    crops_grid: {col_idx: [crop_row_0, crop_row_1, ...]}
    Returns: {col_idx: [(status, conf), ...]} or None
    """
    if not _SDK_OK or not api_key:
        return None

    col_keys = sorted(crops_grid.keys())
    if not col_keys:
        return {}

    n_rows = len(crops_grid[col_keys[0]])
    grid_bytes, rows_cnt, cols_cnt = _make_grid_image(crops_grid)
    if not grid_bytes:
        return None

    client = genai.Client(api_key=api_key)
    prompt = _GRID_PROMPT + f"\nThere are exactly {rows_cnt} rows (R1 to R{rows_cnt}) and columns: {', '.join(f'C{c}' for c in col_keys)}."

    for attempt in range(retry + 1):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=[
                    types.Part.from_bytes(data=grid_bytes, mime_type="image/png"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=3000,
                ),
            )
            raw = response.text or ""
            raw = re.sub(r"```(?:json)?", "", raw).strip()
            data = json.loads(raw)

            # Reconstruct per-column lists
            result_by_col = {c: [] for c in col_keys}
            for r_i in range(1, n_rows + 1):
                r_key = f"R{r_i}"
                r_data = data.get(r_key, {})
                for c_num in col_keys:
                    c_key = f"C{c_num}"
                    st_val = str(r_data.get(c_key, "BLANK")).upper().strip()
                    if st_val not in ("P", "AB", "BLANK"):
                        st_val = "BLANK"
                    conf = 0.95 if st_val in ("P", "AB") else 0.85
                    result_by_col[c_num].append((st_val, conf))

            return result_by_col

        except Exception as e:
            err = str(e).lower()
            if ("quota" in err or "rate" in err or "429" in err) and attempt < retry:
                time.sleep(4 * (attempt + 1))
                continue
            return None

    return None

    """Single Gemini API call for one chunk of crops."""
    strip_bytes = _make_strip(crops)
    n = len(crops)

    client = genai.Client(api_key=api_key)

    prompt_with_count = _PROMPT + f"\n\nThere are exactly {n} cells numbered 1 to {n}."

    for attempt in range(retry + 1):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=[
                    types.Part.from_bytes(data=strip_bytes, mime_type="image/png"),
                    prompt_with_count,
                ],
                config=types.GenerateContentConfig(
                    temperature=0.0,        # deterministic
                    max_output_tokens=1024,
                ),
            )
            text = response.text or ""
            return _parse_response(text, n)

        except Exception as e:
            err = str(e).lower()
            if "quota" in err or "rate" in err or "429" in err:
                if attempt < retry:
                    time.sleep(5 * (attempt + 1))
                    continue
            # Any other error: return None so caller falls back to RF
            return None

    return None


def is_available(api_key: str | None) -> bool:
    """True if the Gemini SDK is installed and an API key is provided."""
    return _SDK_OK and bool(api_key)
