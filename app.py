"""Attendance scanner - ERP module for faculty.

Flow: 1) choose date / session / class (+ batch for practicals) and upload the signed sheet
      2) scanner marks Present / Absent (AB or blank = absent)
      3) faculty reviews every doubtful row (and can edit any row)
      4) confirm -> download CSV (ERP import format)

Run:  streamlit run app.py
"""
import base64
import csv
import datetime as dt
import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import pipeline
import scanner

try:
    import openpyxl
    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    _XLSX = True
except ImportError:
    _XLSX = False

ROOT = Path(__file__).parent
st.set_page_config(page_title="Attendance Scanner", page_icon=str(ROOT / "assets" / "logo.png"), layout="wide")

OPTIONS = ["Present", "Absent"]
# ---- dropdown lists: edit these to add / rename courses and classes -------------------------------------------
LECTURE_COURSES = ["PS&OOP", "OS", "DM"]
PRACTICAL_COURSES = ["SRP Tutorial", "CE&IL", "PS&OOP LAB", "OSAL", "PCPD Tutorial"]
CLASSES = ["AD-1", "AD-2", "AD-3"]          # students of each class come from roster.csv (column class_name)

# --------------------------------------------------------------------------- theme (matches the ERP sign-in page)
BLUE, INDIGO, ORANGE, LAVENDER = "#1867C0", "#292DC2", "#F39C12", "#F7F8FF"
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Roboto', sans-serif; }}
.stApp {{ background: {LAVENDER}; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ max-width: 1180px; padding-top: 1.6rem; }}

.brand {{ text-align: center; margin: 0 0 .4rem; }}
.brand img {{ width: 84px; height: 84px; }}
.brand h1 {{ font-size: 1.9rem; font-weight: 700; color: {INDIGO}; margin: .5rem 0 0; letter-spacing: .2px; }}
.brand h1 span {{ color: {ORANGE}; }}
.brand p {{ color: #5b6078; margin: .2rem 0 0; font-size: .95rem; }}

/* stepper */
.steps {{ display: flex; justify-content: center; gap: .5rem; margin: 1rem 0 1.4rem; flex-wrap: wrap; }}
.step {{ padding: .35rem .95rem; border-radius: 999px; border: 1.5px solid #c9cbe8; color: #6a6f8e; font-weight: 500; font-size: .85rem; background: #fff; }}
.step.on {{ background: {BLUE}; border-color: {BLUE}; color: #fff; }}
.step.done {{ border-color: {BLUE}; color: {BLUE}; }}

/* inputs: white, rounded, thin grey-lavender border like the sign-in fields */
div[data-baseweb="input"], div[data-baseweb="select"] > div, div[data-baseweb="base-input"] {{
    border-radius: 8px !important; background: #fff !important; border-color: #b9bac0 !important; }}
[data-testid="stFileUploaderDropzone"] {{ background: #fff; border: 1.5px dashed {BLUE}; border-radius: 12px; }}

/* pill buttons, uppercase, like SIGN IN */
.stButton > button, .stDownloadButton > button {{
    border-radius: 999px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase;
    padding: .65rem 1.6rem; border: 1.5px solid {BLUE}; color: {BLUE}; background: #fff; }}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{
    background: {BLUE}; color: #fff; box-shadow: 0 3px 8px rgba(24,103,192,.35); }}
.stButton > button:disabled {{ opacity: .45; box-shadow: none; }}

/* cards */
div[data-testid="stVerticalBlockBorderWrapper"] {{ background: #fff; border-radius: 12px; border-color: #dfe1f3; }}
[data-testid="stMetric"] {{ background: #fff; border: 1px solid #dfe1f3; border-radius: 12px; padding: .7rem 1rem; }}
[data-testid="stMetricValue"] {{ color: {INDIGO}; font-weight: 700; }}
.chip {{ display:inline-block; padding:.1rem .6rem; border-radius:999px; font-size:.78rem; font-weight:500; margin-right:.3rem; }}
.chip.warn {{ background:#fff3dc; color:#a86500; }}
.chip.ok {{ background:#e4f5e9; color:#1d7a3a; }}
.chip.bad {{ background:#fde6e6; color:#b3261e; }}
h2, h3 {{ color: {INDIGO}; }}
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {{ border-radius: 12px; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def logo_b64() -> str:
    return base64.b64encode((ROOT / "assets" / "logo.png").read_bytes()).decode()


def header(stage_i: int):
    st.markdown(f"""
    <div class="brand">
      <img src="data:image/png;base64,{logo_b64()}" />
      <h1>Attendance <span>Scanner</span></h1>
      <p>Marathwada Mitra Mandal College of Engineering · Faculty</p>
    </div>""", unsafe_allow_html=True)
    names = ["1 · Select & upload", "2 · Review", "3 · Export"]
    html = "".join(f'<div class="step {"on" if i == stage_i else "done" if i < stage_i else ""}">{n}</div>'
                   for i, n in enumerate(names))
    st.markdown(f'<div class="steps">{html}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- data
@st.cache_data
def load_roster():
    r = pd.read_csv(ROOT / "roster.csv")
    r["key"] = r["roll_no"].str[3:]                                   # B25AD1027 -> AD1027
    if "class_name" not in r.columns:                                 # older roster files have no class column
        r["class_name"] = CLASSES[0]
    r["label"] = r["roll_no"] + " · " + r["name"].str.title()
    return r


def img_uri(rgb, height=44):
    """Small inline image for a table cell."""
    h, w = rgb.shape[:2]
    if h < 2 or w < 2:
        rgb = np.full((height, height, 3), 255, np.uint8)
        h, w = rgb.shape[:2]
    rgb = cv2.resize(rgb, (max(1, int(w * height / h)), height), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def crop_rgb(t, x0, y0, x1, y1):
    H, W = t.shape[:2]
    x0, x1, y0, y1 = max(0, int(x0)), min(W, int(x1)), max(0, int(y0)), min(H, int(y1))
    return cv2.cvtColor(t[y0:y1, x0:x1], cv2.COLOR_BGR2RGB) if x1 > x0 and y1 > y0 else np.zeros((0, 0, 3), np.uint8)


def row_strip(res, cell):
    """Printed Roll No + Name stitched to this row's attendance cell (red divider) - kept for the zoomed check."""
    t = res.rectified
    x0, ya, x1, yb = cell.box
    lx0, lya, lx1, lyb = cell.left_box or (0, ya, res.name_right, yb)      # rows can slope: use each side's own y
    pad = int(0.2 * (yb - ya))
    h = (yb - ya) + 2 * pad
    def cut(x_a, x_b, y_a):
        y0 = int(np.clip(y_a - pad, 0, max(0, t.shape[0] - h)))
        return t[y0:y0 + h, x_a:x_b]
    left, sig = cut(max(lx0, 0), max(lx1, 10), lya), cut(x0, x1, ya)
    gap = np.full((left.shape[0], 8, 3), (0, 0, 255), np.uint8)
    return cv2.cvtColor(np.hstack([left, gap, sig]), cv2.COLOR_BGR2RGB)


def build_dashboard(res, df, roster, offset=0, page=1, date=None, col_dates=None):
    """One row per student cell on one sheet page. Index is unique cell identifier (page_col_row)."""
    t = res.rectified
    lab = roster.set_index("key")["label"]
    rows, idx = [], []
    col_dates = col_dates or getattr(res, "column_dates", {})
    default_d = date.strftime("%d/%m/%Y") if date else "—"

    for _, r in df.iterrows():
        c_num = int(r.col) if hasattr(r, "col") and pd.notna(r.col) else 1
        col_cells = res.all_columns.get(c_num, res.cells)
        cell = next((c for c in col_cells if c.row == r.i), None)
        if cell is None:
            continue
        x0, ya, x1, yb = cell.box
        lx0, lya, lx1, lyb = cell.left_box or (0, ya, res.name_right, yb)
        flagged = bool(r.reason)
        date_str = col_dates.get(c_num) or getattr(r, "date", None) or default_d
        cell_id = f"p{page}_c{c_num}_r{int(r.i)}"

        rows.append({
            "cell_id": cell_id,
            "page": page,
            "col_idx": c_num,
            "col": str(date_str) if date_str else f"Col {c_num}",
            "sr": int(r.i) + 1,
            "sheet": img_uri(crop_rgb(t, lx0, lya, lx1, lyb)),
            "student": lab.get(r.key) if r.key else None,
            "cell": img_uri(crop_rgb(t, x0, ya, x1, yb)),
            "scanner": f"{r.auto} · {r.conf:.0%}",
            "check": r.reason if flagged else "confident",
            "flagged": flagged,
            "reviewed": not flagged,
            "auto": r.auto,
            "status": r.final,
        })
        idx.append(cell_id)

    return pd.DataFrame(rows, index=idx)


def build_output(full, meta, roster, extras, scan_pages=None, col_dates=None) -> pd.DataFrame:
    by_label = roster.set_index("label")
    col_dates = col_dates or {}
    rows = []

    # If all_columns exists in scan_pages, build multi-column output for active columns only
    if scan_pages and any(p["res"].all_columns for p in scan_pages):
        for p_idx, p in enumerate(scan_pages, 1):
            res = p["res"]
            offset = p["offset"]
            active_cols = getattr(res, "active_columns", sorted(list(res.all_columns.keys())))
            for col_idx in active_cols:
                cells = res.all_columns.get(col_idx, [])
                date_for_col = col_dates.get(col_idx) or getattr(res, "column_dates", {}).get(col_idx) or str(meta["date"])
                for c in cells:
                    cell_id = f"p{p_idx}_c{col_idx}_r{c.row}"
                    if cell_id in full.index:
                        st_val = full.loc[cell_id, "status"]
                        student_label = full.loc[cell_id, "student"]
                    else:
                        st_val = "Present" if c.status == "P" else "Absent"
                        matches = full[full["sr"] == (c.row + 1)]
                        student_label = matches["student"].iloc[0] if len(matches) else None

                    if pd.notna(student_label) and student_label in by_label.index:
                        s = by_label.loc[student_label]
                        rows.append(dict(
                            date=str(date_for_col),
                            session=meta["session"],
                            course=meta["course"],
                            class_name=meta["class_name"],
                            batch=meta["batch"] or "",
                            lecture=f"Col {col_idx}",
                            roll_no=s.roll_no,
                            name=s["name"],
                            status="P" if st_val == "Present" else "A"
                        ))
    else:
        for _, r in full.iterrows():
            if pd.notna(r["student"]) and r["student"] in by_label.index:
                s = by_label.loc[r["student"]]
                rows.append(dict(date=str(meta["date"]), session=meta["session"], course=meta["course"],
                                 class_name=meta["class_name"], batch=meta["batch"] or "", lecture=str(meta["lecture"]),
                                 roll_no=s.roll_no, name=s["name"], status="P" if r["status"] == "Present" else "A"))

    for label, status in extras.items():
        if label in by_label.index:
            s = by_label.loc[label]
            rows.append(dict(date=str(meta["date"]), session=meta["session"], course=meta["course"],
                             class_name=meta["class_name"], batch=meta["batch"] or "", lecture=str(meta["lecture"]),
                             roll_no=s.roll_no, name=s["name"], status="P" if status == "Present" else "A"))

    out = pd.DataFrame(rows)
    return out.sort_values(["roll_no", "lecture"]).reset_index(drop=True)


def build_register(out: pd.DataFrame, all_sessions: list | None = None) -> pd.DataFrame:
    """Convert long-format attendance rows into a traditional wide register with real dates as columns."""
    students = out[["roll_no", "name"]].drop_duplicates().sort_values("roll_no").reset_index(drop=True)

    def col_label(row):
        raw_d = str(row["date"]).strip()
        try:
            d = pd.to_datetime(raw_d, format="mixed").strftime("%d/%m")
        except Exception:
            try:
                d = pd.to_datetime(raw_d, dayfirst=True).strftime("%d/%m")
            except Exception:
                d = raw_d if raw_d and raw_d != "None" else ""
        sess = "L" if row["session"] == "Lecture" else "P"
        lec = row.get("lecture", "")
        return f"{d} {sess}" if d else f"{sess}{lec}"

    out = out.copy()
    out["_col"] = out.apply(col_label, axis=1)
    pivot = out.pivot_table(index="roll_no", columns="_col", values="status", aggfunc="first")
    # Preserve order of appearance in out
    col_order = []
    for c in out["_col"]:
        if c not in col_order:
            col_order.append(c)
    pivot = pivot.reindex(col_order, axis=1)

    reg = students.merge(pivot.reset_index(), on="roll_no", how="left")
    att_cols = [c for c in reg.columns if c not in ("roll_no", "name")]
    reg["Total Present"] = (reg[att_cols] == "P").sum(axis=1)
    reg["Total Absent"]  = (reg[att_cols] == "A").sum(axis=1)
    total = reg["Total Present"] + reg["Total Absent"]
    reg["Attendance %"] = (reg["Total Present"] / total.replace(0, np.nan) * 100).round(1).astype(str) + "%"
    reg.columns.name = None
    reg = reg.rename(columns={"roll_no": "Roll No", "name": "Name"})
    return reg


def build_register_xlsx(reg: pd.DataFrame, meta: dict) -> bytes:
    """Return an .xlsx file of the register with colour-coded cells (green=P, red=A)."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Attendance Register"

    # --- colour palette
    GREEN   = PatternFill("solid", fgColor="C6EFCE")
    RED     = PatternFill("solid", fgColor="FFC7CE")
    YELLOW  = PatternFill("solid", fgColor="FFEB9C")
    HEADER  = PatternFill("solid", fgColor="1867C0")
    hdr_fnt = Font(bold=True, color="FFFFFF", size=11)
    bold    = Font(bold=True, size=10)
    thin    = Side(style="thin", color="B0B0B0")
    border  = Border(left=thin, right=thin, top=thin, bottom=thin)
    centre  = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # --- title row
    n_cols = len(reg.columns)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n_cols)
    title = ws.cell(1, 1,
        f"Attendance Register — {meta['course']} · {meta['class_name']}"
        + (f" · Batch {meta['batch']}" if meta.get("batch") else ""))
    title.font = Font(bold=True, size=13, color="1867C0")
    title.alignment = centre

    # --- sub-title
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=n_cols)
    sub = ws.cell(2, 1, f"Generated: {dt.date.today().strftime('%d %b %Y')}   "
                        f"Session: {meta['session']}   Column: {meta['lecture']}")
    sub.font = Font(italic=True, size=10, color="444444")
    sub.alignment = centre

    # --- header row (row 3)
    for ci, col in enumerate(reg.columns, 1):
        c = ws.cell(3, ci, col)
        c.fill = HEADER; c.font = hdr_fnt; c.alignment = centre; c.border = border

    # --- data rows
    att_cols = {c for c in reg.columns if c not in ("Roll No", "Name", "Total Present", "Total Absent", "Attendance %")}
    for ri, row in reg.iterrows():
        for ci, col in enumerate(reg.columns, 1):
            val = row[col]
            c = ws.cell(ri + 4, ci, val)
            c.alignment = centre; c.border = border; c.font = Font(size=10)
            if col in att_cols:
                if val == "P":   c.fill = GREEN
                elif val == "A": c.fill = RED
            elif col in ("Total Present", "Total Absent"):
                c.font = bold
            elif col == "Attendance %":
                try:
                    pct = float(str(val).replace("%", ""))
                    c.fill = GREEN if pct >= 75 else YELLOW if pct >= 60 else RED
                    c.font = bold
                except ValueError:
                    pass

    # --- column widths
    ws.column_dimensions["A"].width = 14   # Roll No
    ws.column_dimensions["B"].width = 28   # Name
    for ci in range(3, n_cols + 1):
        col_name = reg.columns[ci - 1]
        if col_name in ("Total Present", "Total Absent", "Attendance %"):
            ws.column_dimensions[get_column_letter(ci)].width = 14
        else:
            ws.column_dimensions[get_column_letter(ci)].width = 10
    ws.row_dimensions[1].height = 24
    ws.row_dimensions[2].height = 16
    ws.row_dimensions[3].height = 32
    ws.freeze_panes = "C4"      # freeze Roll No + Name columns and header rows

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def csv_name(meta, suffix=""):
    b = f"_{meta['batch']}" if meta["batch"] else ""
    return f"attendance_{meta['course']}_{meta['class_name'].replace(' · ', '-')}{b}_L{meta['lecture']}_{meta['date']}{suffix}.csv"


def editor(df, key, **kw):
    """st.data_editor across Streamlit versions (width / row_height arguments differ)."""
    for extra in ({"width": "stretch", "row_height": 46}, {"use_container_width": True, "row_height": 46},
                  {"use_container_width": True}, {}):
        try:
            return st.data_editor(df, key=key, **kw, **extra)
        except TypeError:
            continue
    raise RuntimeError("st.data_editor failed")


import os

# --------------------------------------------------------------------------- state
# Auto-load Gemini API key from st.secrets or environment variable
default_key = ""
try:
    default_key = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    default_key = ""
if not default_key:
    default_key = os.environ.get("GEMINI_API_KEY", "")

for k, v in {"stage": "setup", "scan": None, "full": None, "meta": None, "extras": {}, "ver": 0,
             "dash_key": None, "dash_base": None, "info": None, "gemini_key": default_key, "col_dates": {}}.items():
    st.session_state.setdefault(k, v)


def reset():
    for k in [k for k in st.session_state if k.startswith(("dash_", "ex_", "d_in_"))]:
        del st.session_state[k]
    st.session_state.update(stage="setup", scan=None, full=None, meta=None, extras={}, ver=0,
                            dash_key=None, dash_base=None, info=None, col_dates={})


roster = load_roster()
stage_i = ["setup", "review", "done"].index(st.session_state.stage)
header(stage_i)

# =========================================================================== STAGE 1: select & upload
if st.session_state.stage == "setup":
    with st.container(border=True):
        session = st.radio("Session type", ["Lecture", "Practical"], horizontal=True,
                           help="Lecture = theory sheet (10 date columns). Practical = practical sheet (5 Expt columns).")
        layout = "theory" if session == "Lecture" else "practical"
        n_cols = scanner.LAYOUTS[layout]
        c1, c2, c3 = st.columns(3)
        date = c1.date_input("Date", dt.date.today(), format="DD/MM/YYYY")
        course = c2.selectbox("Course / subject", LECTURE_COURSES if session == "Lecture" else PRACTICAL_COURSES,
                              key=f"course_{session}")
        col_options = ["All Columns (Recommended)"] + list(range(1, n_cols + 1))
        lecture = c3.selectbox("Scan Mode / Column",
                               col_options,
                               help="Choose 'All Columns' to read all dates/experiments in one pass, or pick a specific column.")
        d1, d2, d3 = st.columns(3)
        class_name = d1.selectbox("Class", CLASSES)
        batch = None
        in_class = roster[roster["class_name"] == class_name]
        if in_class.empty:
            st.warning(f"No students are listed for **{class_name}** in roster.csv yet. Add its students "
                       "(columns: class_name, batch, roll_no, name) and reload this page.")
            st.stop()
        if session == "Practical":
            batch = d2.selectbox("Batch", sorted(in_class["batch"].unique()))
        else:
            d2.text_input("Batch", "All batches", disabled=True)
        strict = d3.selectbox("Review strictness", ["Balanced (recommended)", "Strict - review more rows",
                                                    "Fast - review fewer rows"],
                              help="Rows the scanner is less sure about than this are marked for checking. "
                                   "Stricter = more rows to check, fewer undetected mistakes.")
        review_below = {"Balanced (recommended)": 0.85, "Strict - review more rows": 0.92,
                        "Fast - review fewer rows": 0.75}[strict]
        if scanner._digit_model() is not None:
            st.caption("Roll numbers are **read from each sheet automatically**, so pages can be uploaded in any order.")
        else:
            eng = scanner.ocr_engine()
            st.caption(f"Roll-number reader: **{eng}**" if eng else "No roll-number reader available.")

    # ---- Gemini API key configuration ----
    has_secret_key = bool(default_key)
    with st.expander("🤖 Gemini AI Vision Status", expanded=not has_secret_key and not st.session_state.gemini_key):
        if has_secret_key or st.session_state.gemini_key:
            st.success("✅ **Gemini Vision Active** (Loaded automatically from secrets/config).")
            st.caption("1 API call per sheet page · Full grid reading active.")
        else:
            st.info("No Gemini key detected in `secrets.toml`. Enter manually or use built-in Random Forest.")
            gkey = st.text_input("Gemini API Key (optional)", value="", type="password", placeholder="AIza...")
            if gkey:
                st.session_state.gemini_key = gkey
                st.rerun()

    files = st.file_uploader("Photos of the attendance sheet - add **every page** for this class",
                             type=["jpg", "jpeg", "png"], accept_multiple_files=True,
                             help="A class is usually too big for one sheet. Select all the pages together (or add "
                                  "them one by one). Use the phone camera (not a screenshot), whole table in frame.")
    if files:
        st.info("📷 **Photo tips for best accuracy:** lay the sheet flat on a table, hold the phone directly above "
                "it (no angle), ensure good lighting with no shadows, and keep the **entire table** in frame. "
                "A tilted or blurry photo leads to wrong student matches and low-confidence readings.",
                icon="💡")
        thumbs = st.columns(min(4, len(files)))
        for k, f in enumerate(files):
            thumbs[k % len(thumbs)].image(f, caption=f"Page {k + 1}: {getattr(f, 'name', '')}", width="stretch")
        st.info(f"Reading **{len(files)} {session.lower()} sheet page(s)** ({n_cols} attendance columns each). "
                "A student is marked **Absent** when the cell has an **AB** mark in any ink, or is left **blank**; "
                "otherwise Present. You will review every student before anything is saved.")
        if st.button(f"Scan & auto-mark {len(files)} page(s)" if len(files) > 1 else "Scan & auto-mark", type="primary"):
            pages, failed, frames, offset = [], [], [], 0
            for f in files:
                name = getattr(f, "name", "page")
                expt_arg = None if str(lecture).startswith("All") else int(lecture)
                with st.spinner(f"Scanning {name} ...\u200b{'(Gemini)' if st.session_state.gemini_key else '(RF model)'}"):
                    res, df, info = pipeline.scan_to_rows(f.getvalue(), expt_arg, in_class, batch, layout=layout,
                                                          review_below=review_below,
                                                          gemini_api_key=st.session_state.gemini_key or None)
                if df is None:
                    failed.append((name, " ".join(res.warnings) or "Couldn't find the attendance table in this photo."))
                    continue
                frames.append(build_dashboard(res, df, roster, offset, len(pages) + 1, date=date, col_dates=getattr(res, "column_dates", {})))
                pages.append(dict(res=res, info=info, name=name, offset=offset, n=len(df)))
                offset += len(df)
            if not frames:
                for name, msg in failed:
                    st.error(f"**{name}**: {msg}")
            else:
                all_col_dates = {}
                for p in pages:
                    all_col_dates.update(getattr(p["res"], "column_dates", {}))
                st.session_state.col_dates = all_col_dates
                st.session_state.scan = dict(pages=pages, failed=failed)
                st.session_state.full = pd.concat(frames)
                st.session_state.meta = dict(session=session, course=course, class_name=class_name,
                                             batch=batch, lecture=lecture, date=date, layout=layout)
                st.session_state.ver += 1
                st.session_state.stage = "review"
                st.rerun()

# =========================================================================== STAGE 2: review dashboard
elif st.session_state.stage == "review":
    pages, failed = st.session_state.scan["pages"], st.session_state.scan["failed"]
    full, meta = st.session_state.full, st.session_state.meta
    multi = len(pages) > 1
    is_all_cols = str(meta.get("lecture", "")).startswith("All")
    b = f" · Batch {meta['batch']}" if meta["batch"] else ""
    col_label = "All Columns" if is_all_cols else f"Column {meta['lecture']}"
    st.subheader(f"Review · {meta['course']} · {meta['class_name']}{b} · {col_label} · {meta['date']:%d %b %Y}")

    def show_img(img_bgr, caption=""):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        try:
            st.image(img_rgb, caption=caption, width="stretch")
        except TypeError:
            st.image(img_rgb, caption=caption, use_container_width=True)

    def _get_page_debug_image(p, full_df, highlight_col=None):
        res = p["res"]
        page_rows = full_df[full_df["page"] == p.get("page_no", 1)] if "page" in full_df.columns else full_df
        status_overrides = {}
        for _, r in page_rows.iterrows():
            try:
                c_i = int(r["col_idx"])
                r_i = int(r["sr"]) - 1
                status_overrides[(c_i, r_i)] = r["status"]
            except (ValueError, KeyError):
                pass
        return scanner.render_debug_image(res.rectified, res.all_columns,
                                          cols_to_scan=getattr(res, "active_columns", None),
                                          status_overrides=status_overrides,
                                          highlight_col=highlight_col)

    def _get_col_preview_image(p, col_idx, full_df):
        res = p["res"]
        page_rows = full_df[full_df["page"] == p.get("page_no", 1)] if "page" in full_df.columns else full_df
        status_overrides = {}
        for _, r in page_rows.iterrows():
            try:
                c_i = int(r["col_idx"])
                r_i = int(r["sr"]) - 1
                status_overrides[(c_i, r_i)] = r["status"]
            except (ValueError, KeyError):
                pass
        return scanner.render_column_preview(res.rectified, res.all_columns, col_idx,
                                             status_overrides=status_overrides,
                                             name_right=getattr(res, "name_right", None))

    for name, msg in failed:
        st.error(f"**{name}** could not be read and is **not included** - {msg}")
    ok_pages = 0
    for k, p in enumerate(pages, 1):
        tag = f"**Page {k} ({p['name']})**: " if multi else ""
        for w in p["res"].warnings:
            st.warning(tag + w)
        mode = p["info"]["mode"]
        if mode == "ocr":
            ok_pages += 1
            if p["info"].get("skips"):
                st.info(f"{tag}{p['info']['skips']} gap(s) in the roll numbering were found (a student missing from the "
                        "list) - rows next to a gap are marked for checking.")
        elif mode == "order":
            st.warning(f"{tag}The printed roll numbers couldn't be read, so students were matched **in order from the "
                       f"first student of batch {meta['batch']}**. Compare *Printed on sheet* with *Student* on every row "
                       "and fix any that differ (dropdown). A sharper, flatter photo usually fixes this.")
        else:
            st.error(f"{tag}The printed roll numbers couldn't be read, so **no student could be assigned**. Choose the "
                     "student on every row of this page (dropdown), or retake the photo flat and well lit.")
    if ok_pages == len(pages):
        st.success("Students identified from the **printed roll numbers** on " +
                   (f"all {len(pages)} pages." if multi else "the sheet."))
    # Show which classifier was used
    classifiers = list({p["info"].get("classifier", "random_forest") for p in pages})
    if any("gemini" in c for c in classifiers):
        st.success("🤖 **Gemini Vision** classified the attendance cells — expect higher accuracy.")

    # ---- Image quality warning: too many low-confidence / unmatched rows signals a bad photo
    low_conf_rows = full["check"].str.contains("low confidence", na=False).sum()
    low_conf_pct = low_conf_rows / max(1, len(full))
    unmatched = full["student"].isna().sum()
    if low_conf_pct >= 0.35 or unmatched >= 5:
        st.warning(
            f"⚠️ **Poor image quality detected** — {low_conf_rows} row(s) ({low_conf_pct:.0%}) have low confidence"
            + (f" and {unmatched} student(s) could not be matched." if unmatched else ".") +
            "\n\n**Please retake the photo:**\n"
            "- Lay the sheet **flat** on a desk (no bends or curves)\n"
            "- Hold the phone **directly overhead** — no tilt or angle\n"
            "- Ensure the **entire table** is in frame\n"
            "- Use **good lighting** — no shadows or glare\n\n"
            "A clearer photo will greatly reduce errors and avoid duplicate-student conflicts."
        )
    if meta["batch"]:                                     # the sheet should belong to the batch that was selected
        blab = roster.set_index("label")["batch"]
        got = [blab.get(x) for x in full["student"].dropna()]
        if got:
            top = max(set(got), key=got.count)
            if top != meta["batch"]:
                st.warning(f"You selected **batch {meta['batch']}**, but the roll numbers printed on the sheet belong to "
                           f"**batch {top}**. The students below follow the sheet. Start over if you picked the wrong batch.")

    # ---- Session Dates & Column Tabs
    all_active_cols = sorted(list({c for p in pages for c in getattr(p["res"], "active_columns", [])}))
    if not all_active_cols:
        all_active_cols = [1]

    if "col_dates" not in st.session_state or not st.session_state.col_dates:
        detected_d = {}
        for p in pages:
            detected_d.update(getattr(p["res"], "column_dates", {}))
        if 1 not in detected_d or not detected_d[1]:
            detected_d[1] = meta["date"].strftime("%d/%m/%Y")
        st.session_state.col_dates = detected_d

    # Choose which column / lecture date to review (one column at a time)
    if "selected_col" not in st.session_state or st.session_state.selected_col not in all_active_cols:
        st.session_state.selected_col = all_active_cols[0]

    with st.container(border=True):
        c_tabs, c_edit = st.columns([3.5, 1.5])
        col_labels = {c: f"📅 {st.session_state.col_dates.get(c, f'Col {c}')} (Col {c})" for c in all_active_cols}
        selected_col = c_tabs.radio("Lecture / Session Date to Review",
                                    all_active_cols,
                                    index=all_active_cols.index(st.session_state.selected_col),
                                    format_func=lambda c: col_labels[c],
                                    horizontal=True)
        st.session_state.selected_col = selected_col

        # Allow editing the date for this selected column
        cur_d_val = st.session_state.col_dates.get(selected_col, "")
        new_d_val = c_edit.text_input(f"Edit Date for Col {selected_col}", value=cur_d_val, key=f"d_edit_{selected_col}")
        if new_d_val != cur_d_val:
            st.session_state.col_dates[selected_col] = new_d_val
            full.loc[full["col_idx"] == selected_col, "col"] = new_d_val
            st.session_state.full = full
            st.rerun()

    # ---- Quick Absentee Glance for this selected date
    col_full = full[full["col_idx"] == selected_col]
    absent_names = col_full[col_full["status"] == "Absent"]["student"].dropna().tolist()
    sel_date_str = st.session_state.col_dates.get(selected_col, f"Col {selected_col}")
    if absent_names:
        short_names = [s.split("·")[-1].strip() if "·" in s else s for s in absent_names]
        st.info(f"📋 **Marked Absent on {sel_date_str} ({len(absent_names)} student{'s' if len(absent_names)>1 else ''}):** " +
                ", ".join(f"**{name}**" for name in short_names) +
                " — *If any of these actually signed, flip their status to Present below.*")
    else:
        st.success(f"✅ All students are marked **Present** on {sel_date_str}.")

    # ---- Visual Sheet Verification & Error Correction on Image
    with st.expander(f"🖼️ Scanned Sheet Image & Visual Corrections for {sel_date_str} (Click to view / correct)", expanded=True):
        v_img_col, v_act_col = st.columns([2.0, 1.8])
        with v_img_col:
            preview_img = _get_col_preview_image(pages[0], selected_col, full)
            if preview_img is not None:
                show_img(preview_img, caption=f"Page 1: Column {selected_col} ({sel_date_str}) — Green=Present, Red=Absent")
            else:
                show_img(_get_page_debug_image(pages[0], full, selected_col), caption=f"Page 1 for {sel_date_str}")

        with v_act_col:
            st.markdown("##### ✏️ Correct Errors on Image")
            st.caption("Spot a box that is green but should be red (Absent), or red but should be green (Present)? "
                       "Pick the row number and flip it instantly.")
            col_rows_data = full[full["col_idx"] == selected_col].sort_values("sr")
            row_options = [
                f"Row #{r['sr']}: {r['student'].split('·')[-1].strip() if pd.notna(r['student']) else '(unassigned)'}  [{r['status']}]"
                for _, r in col_rows_data.iterrows()
            ]
            row_map = {opt: r["sr"] for opt, (_, r) in zip(row_options, col_rows_data.iterrows())}
            if row_options:
                chosen_opt = st.selectbox("Select Row from image:", row_options, key=f"sel_row_{selected_col}")
                target_sr = row_map[chosen_opt]
                cur_st = full.loc[(full["col_idx"] == selected_col) & (full["sr"] == target_sr), "status"].values[0]
                opp_st = "Absent" if cur_st == "Present" else "Present"
                if st.button(f"⇄ Flip Row #{target_sr} to {opp_st.upper()}", type="primary", key=f"btn_flip_{selected_col}_{target_sr}"):
                    full.loc[(full["col_idx"] == selected_col) & (full["sr"] == target_sr), "status"] = opp_st
                    full.loc[(full["col_idx"] == selected_col) & (full["sr"] == target_sr), "reviewed"] = True
                    st.session_state.full = full
                    st.session_state.ver += 1
                    st.rerun()

    # ---- summary (filled in *after* the table below, so it always reflects the latest edits)
    summary = st.container()

    # ---- toolbar (filtered to selected_col)
    t1, t2, t3 = st.columns([2.8, 1.3, 1.3])
    view = t1.radio("Show", ["Needs checking", "All students", "Absent", "Present"], horizontal=True,
                    label_visibility="collapsed")
    if t2.button("✓ Mark flagged reviewed"):
        full.loc[(full["col_idx"] == selected_col) & full["flagged"], "reviewed"] = True
        st.session_state.ver += 1
        st.rerun()
    if t3.button("↺ Undo my edits"):
        full.loc[full["col_idx"] == selected_col, "status"] = full.loc[full["col_idx"] == selected_col, "auto"]
        full.loc[full["col_idx"] == selected_col, "reviewed"] = ~full.loc[full["col_idx"] == selected_col, "flagged"]
        st.session_state.ver += 1
        st.rerun()

    # ---- dashboard for selected column
    dkey = f"dash_{st.session_state.ver}_c{selected_col}_{view}"
    col_mask = (full["col_idx"] == selected_col)
    if st.session_state.dash_key != dkey:
        sel = {
            "All students": col_mask.values,
            "Needs checking": (col_mask & full["flagged"]).values,
            "Absent": (col_mask & (full["status"] == "Absent")).values,
            "Present": (col_mask & (full["status"] == "Present")).values
        }[view]
        st.session_state.dash_key = dkey
        st.session_state.dash_base = full[sel].copy()

    base = st.session_state.dash_base
    # Notice: 'col' (Session Date) removed from table columns since date is selected at the top!
    cols = (["page"] if multi else []) + ["sr", "sheet", "student", "cell", "scanner", "check", "reviewed", "status"]
    edited = editor(
        base[cols], dkey, hide_index=True, num_rows="fixed", column_order=cols,
        disabled=[c for c in ["page", "sr", "sheet", "cell", "scanner", "check"] if c in cols],
        column_config={
            "page": st.column_config.NumberColumn("Page", width="small"),
            "sr": st.column_config.NumberColumn("#", width="small"),
            "sheet": st.column_config.ImageColumn("Printed on sheet", width="large"),
            "student": st.column_config.SelectboxColumn("Student (change if wrong)", options=list(roster["label"]),
                                                        width="large"),
            "cell": st.column_config.ImageColumn("Marked cell", width="medium"),
            "scanner": st.column_config.TextColumn("Scanner read", width="small"),
            "check": st.column_config.TextColumn("Check", width="medium"),
            "reviewed": st.column_config.CheckboxColumn("Reviewed ✓", width="small"),
            "status": st.column_config.SelectboxColumn("Status  ◀ edit here", options=["Present", "Absent"],
                                                       required=True, width="small"),
        })
    for c in ("student", "status", "reviewed"):                  # write the faculty's edits back to the full table
        full.loc[edited.index, c] = edited[c].values
    st.session_state.full = full
    n_pend = int((full["flagged"] & ~full["reviewed"]).sum())
    n_pend_col = int((col_full["flagged"] & ~col_full["reviewed"]).sum())
    with summary:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Students ({sel_date_str})", len(col_full))
        m2.metric("Present", int((col_full["status"] == "Present").sum()))
        m3.metric("Absent", int((col_full["status"] == "Absent").sum()))
        m4.metric("Pending (This / All)", f"{n_pend_col} / {n_pend}")
        if n_pend_col:
            st.warning(f"{n_pend_col} row(s) doubtful for **{sel_date_str}**. Look at the *Marked cell*, correct "
                       "**Status** if needed, and tick **Reviewed**.")
        else:
            st.success(f"Nothing left to check for **{sel_date_str}**.")
    st.caption("Click a **Status** cell to switch Present / Absent. Click a column header to sort. "
               "Doubtful rows are listed in **Needs checking**.")

    with st.expander("Full sheet(s) as scanned (green = present, red = absent, grey = blank)"):
        for k, p in enumerate(pages, 1):
            show_img(_get_page_debug_image(p, full, highlight_col=selected_col), caption=f"Page {k}: {p['name']}")

    with st.expander("Students not on the printed list (e.g. written by hand)"):
        used = set(full["student"].dropna())
        extra = st.multiselect("Add students", [x for x in roster["label"] if x not in used])
        st.session_state.extras = {x: st.radio(x, ["Present", "Absent"], key=f"ex_{x}", horizontal=True) for x in extra}

    # ---- confirm
    dupes = full[full["student"].notna() & full.duplicated(subset=["page", "col_idx", "student"], keep=False)]
    unassigned = full["student"].isna()
    st.divider()
    if len(dupes):
        st.error("The same student is on more than one row on the same page/date: " + ", ".join(sorted(set(dupes["student"]))) +
                 ". Change the Student of one of them.")
    if unassigned.any():
        st.error(f"{int(unassigned.sum())} row(s) have no student chosen.")
    blocked = bool(len(dupes) or unassigned.any() or n_pend)
    if n_pend:
        st.caption(f"Tick **Reviewed** on the {n_pend} remaining doubtful row(s) to enable Confirm.")
    b1, b2, b3, _ = st.columns([1.3, 1.3, 1.3, 2])
    if b1.button("✓ Confirm attendance", type="primary", disabled=blocked):
        st.session_state.stage = "done"
        st.rerun()
    if not blocked:
        b2.download_button("⬇ Draft CSV", build_output(full, meta, roster, st.session_state.extras, pages, st.session_state.get("col_dates"))
                           .to_csv(index=False).encode(), file_name=csv_name(meta, "_DRAFT"), mime="text/csv")
    if b3.button("↩ Start over"):
        reset()
        st.rerun()

# =========================================================================== STAGE 3: export
else:
    full, meta, pages = st.session_state.full, st.session_state.meta, st.session_state.scan["pages"]
    changed = full[full["status"] != full["auto"]]
    out = build_output(full, meta, roster, st.session_state.extras, pages, st.session_state.get("col_dates"))
    n_p, n_a = int((out.status == "P").sum()), int((out.status == "A").sum())
    st.success(f"Attendance confirmed: {n_p} present, {n_a} absent. You corrected {len(changed)} row(s) the scanner got wrong.")

    # ---- Register (wide format) ------------------------------------------------
    reg = build_register(out)
    att_cols = [c for c in reg.columns if c not in ("Roll No", "Name", "Total Present", "Total Absent", "Attendance %")]

    st.subheader("📋 Attendance Register")
    st.caption("Traditional register view — green = Present, red = Absent. "
               "You can double-click any cell below to change P/A if needed before downloading.")

    col_cfg = {
        "Roll No": st.column_config.TextColumn("Roll No", disabled=True),
        "Name": st.column_config.TextColumn("Name", disabled=True),
        "Total Present": st.column_config.NumberColumn("Total Present", disabled=True),
        "Total Absent": st.column_config.NumberColumn("Total Absent", disabled=True),
        "Attendance %": st.column_config.TextColumn("Attendance %", disabled=True),
    }
    for c in att_cols:
        col_cfg[c] = st.column_config.SelectboxColumn(c, options=["P", "A"], required=True)

    edited_reg = editor(reg, "reg_editor", column_config=col_cfg, hide_index=True)
    if not edited_reg.equals(reg):
        reg = edited_reg.copy()
        reg["Total Present"] = (reg[att_cols] == "P").sum(axis=1)
        reg["Total Absent"] = (reg[att_cols] == "A").sum(axis=1)
        tot = reg["Total Present"] + reg["Total Absent"]
        reg["Attendance %"] = (reg["Total Present"] / tot.replace(0, np.nan) * 100).round(1).astype(str) + "%"

    # ---- Download buttons -------------------------------------------------------
    st.subheader("⬇ Download")
    d1, d2, d3 = st.columns(3)

    # 1. Colour-coded Excel register (wide)
    if _XLSX:
        xlsx_bytes = build_register_xlsx(reg, meta)
        d1.download_button("📊 Excel Register (.xlsx)",
                           xlsx_bytes,
                           file_name=csv_name(meta, "_register") .replace(".csv", ".xlsx"),
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           type="primary",
                           help="Colour-coded wide register: one column per lecture, green=P, red=A, % summary")
    else:
        d1.warning("Install `openpyxl` for the coloured Excel file: `pip install openpyxl`")

    # 2. Wide register CSV
    d2.download_button("📋 Register CSV (wide)",
                       reg.to_csv(index=False).encode("utf-8-sig"),
                       file_name=csv_name(meta, "_register"),
                       mime="text/csv",
                       help="Same wide register layout, plain CSV (opens in Excel without colours)")

    # 3. Raw long-format CSV (original, for ERP import)
    d3.download_button("📄 Raw CSV (ERP import)",
                       out.to_csv(index=False).encode(),
                       file_name=csv_name(meta),
                       mime="text/csv",
                       help="Original long format: one row per student per session — use this for ERP bulk import")

    st.divider()

    # Corrections become training data (python train.py --feedback)
    if st.button("Save my reviewed rows to improve the scanner"):
        fb = ROOT / "feedback.csv"
        new = not fb.exists()
        lab_key = roster.set_index("label")["key"]
        with open(fb, "a", newline="") as fh:
            wr = csv.writer(fh)
            if new:
                wr.writerow(scanner.FEATURE_NAMES + ["label"])
            for p in pages:
                res = p["res"]
                t = res.rectified
                paper = float(np.percentile(cv2.cvtColor(t, cv2.COLOR_BGR2GRAY), 70))
                for cell in res.cells:
                    gi = p["offset"] + cell.row
                    if gi not in full.index:
                        continue
                    x0, ya, x1, yb = cell.box
                    ix, iy = int(.06 * (x1 - x0)), int(.14 * (yb - ya))
                    f, ink, *_ = scanner.cell_features(t[ya + iy:yb - iy, x0 + ix:x1 - ix], paper)
                    if ink >= 0.02:
                        wr.writerow(list(f) + ["P" if full.loc[gi, "status"] == "Present" else "AB"])
                keys_rows = [lab_key.get(full.loc[p["offset"] + c.row, "student"]) if p["offset"] + c.row in full.index else None
                             for c in res.cells]
                Xd, yd = scanner.digit_training_samples(res, keys_rows)
                if len(yd):
                    fbd = ROOT / "feedback_digits.npz"
                    if fbd.exists():
                        z = np.load(fbd)
                        Xd, yd = np.vstack([z["X"], Xd]), np.concatenate([z["y"], yd])
                    np.savez_compressed(fbd, X=Xd, y=yd)
        st.toast("Saved. Retrain with: python train.py --feedback  and  python train_digits.py")

    st.caption("Deployment note: replace the CSV download with the ERP's bulk-upload / import API.")
    c1, c2, _ = st.columns([1.2, 1.2, 4])
    if c1.button("↩ Back to review"):
        st.session_state.ver += 1
        st.session_state.stage = "review"
        st.rerun()
    if c2.button("Scan another sheet"):
        reset()
        st.rerun()
