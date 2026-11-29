# Attendance Scanner (ERP module)

    pip install -r requirements.txt
    streamlit run app.py

Optional extra: `pip install -r requirements-ocr.txt` (an external OCR; the app works fine without it).

Course and class are dropdowns (`LECTURE_COURSES`, `PRACTICAL_COURSES` and `CLASSES` at the top of `app.py` - edit to add more;
the course list follows the session type). Each class's students come
from `roster.csv` (columns `class_name, batch, roll_no, name`); all current students are in AD-1 - add the AD-2 / AD-3
students as new rows with their class_name.

Flow: pick session (Lecture = theory sheet, Practical = practical sheet) / course / class (+ batch) / column ->
upload **all pages** of the class's sheet (several photos at once) -> auto-marking -> one review dashboard -> confirm -> register and Excel/CSV downloads.
Pages can be added in any order: each is matched to students by its printed roll numbers and the pages are merged.

- **Absent = an AB mark in any ink, or a blank cell.** Everything else = Present. Signatures are never verified;
  the model only looks at the *shape and amount of ink*.
- Sheet types: Practical = 5 x (Attd, Remark) column pairs; Theory = 10 single date columns. Any number of rows.

## How the scanner reads a sheet (`scanner.py`) - built to cope with different sheets
1. **Find the table** from its printed rules (pen ink is ignored). Two finders run and the cleaner result wins:
   a four-border fit, and a *deskew* finder for tilted / obliquely photographed pages (levels the page by the tilt
   of the printed rules and learns how the column lines lean across it - perspective).
2. **Rows**: each printed rule is followed as its own slanted line, so tilted, curved or bowed paper doesn't shift
   rows; rules hidden by ink are re-inserted from the row spacing.
3. **Which rows are students**: the ones that carry a printed roll number - header rows, blank rows and title text
   are skipped automatically, so any number of rows works (26, 42, ...).
4. **Columns** from the ink-free header band, then followed down the page using the learned lean.
5. **Classify** each cell (random forest on 13 shape features, `model.json`) -> Present / Absent / Blank + confidence.
6. **Identify the student on every row** from the printed roll number with the **built-in reader** (no install):
   the last four digits are cut out (equal-width digits, sized from the whole sheet) and classified by a small model
   (`digits.npz`); every row is scored against every roster student and the rows are combined through the fact that a
   sheet lists students consecutively. Gaps in the numbering are detected and flagged. Fallbacks only if that is too
   weak: optional external OCR; for a practical sheet, in order from the first student of the chosen batch (with a
   warning); otherwise no student is assigned and the faculty chooses each one (Confirm stays blocked until they do).
7. If no table is found the scanner **refuses with a message** instead of guessing.

## Review dashboard
Select a session column to see its flagged cells. Gemini reads handwritten dates from the column headers.
Complete or correct any missing or conflicting dates before confirming.

One row per student in the selected session: *Printed on sheet* image | *Student* (dropdown - change if matched wrongly) | *Marked cell*
image | scanner reading + confidence | *Check* reason | *Reviewed* tick | **Status (last column, editable)**.
Filters: All / Needs checking / Absent / Present. Every flagged row must be ticked "Reviewed" before **Confirm** is
enabled. The confirmed register and Excel include all scanned students and used sessions, including confidently
classified cells. The long CSV export includes date, session, course, class_name, batch, lecture, roll_no, name,
and status (P/A).

## Accuracy (three labelled sheets: 2 practical + 1 theory, 20 columns, ~680 cells)
- **Roll-number reader** (`python train_digits.py --cv`, each sheet held out in turn): right student on
  **26/26, 26/26 and 42/42** rows, including the theory sheet (larger print) seen only through the practical sheets.
- **Cell classifier** (`python train.py --cv`, each sheet held out in turn): **87%, 93% and 88%** of inked cells
  correct (88% = the theory layout seen only through the practical sheets). About 1 cell in 30 is a confident mistake.
- A familiar sheet sends roughly 20-30% of rows to review; a new layout is treated more cautiously (about 45%),
  falling as more labelled sheets are added. "Review strictness" on the first screen trades effort vs missed mistakes.
- `python evaluate.py` re-runs all labelled sheets end to end (optimistic: the shipped model has seen them).
- Only three sheets are labelled so far - treat the numbers as a rough guide.

## Improving it
- After confirming a sheet, "Save my reviewed rows" stores the corrected cell labels (`feedback.csv`) and that sheet's
  digit crops (`feedback_digits.npz`); then run `python train.py --feedback` and `python train_digits.py`.
- Add labelled sheets to `labels.json` (rows 1-based; optional `layout`, `blank_rows`, `skip_rows`) and
  `samples/rolls.json` (first roll of each sheet).

## Photo tips
Phone camera (not a screenshot), whole table in frame, good light, at least ~1200 px wide. Tilt and perspective are
handled, but the printed grid lines must be visible. `samples/theory_sheet_unlabelled.png` is only 573 px wide and
is refused (kept as a test of that refusal).

## Files
`app.py` UI (themed like the ERP Student Sign-In) | `scanner.py` | `pipeline.py` | `train.py` | `train_digits.py` |
`evaluate.py` | `model.json` + `digits.npz` (trained models) | `roster.csv` (class_name, batch, roll_no, name) |
`labels.json` + `samples/` | `assets/logo.png` | `.streamlit/config.toml`
