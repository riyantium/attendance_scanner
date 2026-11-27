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


def _call_gemini(crops: list, api_key: str, retry: int) -> list | None:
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
