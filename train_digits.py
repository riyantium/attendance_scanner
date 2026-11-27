"""Train the built-in roll-number digit reader (digits.npz).

samples/rolls.json maps each labelled sheet photo to the roll key of its FIRST row (rows are consecutive).
  python train_digits.py              # train on the sample sheets (+ feedback_digits.npz if present)
  python train_digits.py --cv         # honest check: train on one sheet, match the other
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import scanner

ap = argparse.ArgumentParser()
ap.add_argument("--cv", action="store_true")
args = ap.parse_args()
roster = pd.read_csv("roster.csv")
keys = list(roster["roll_no"].str[3:])
sheets = json.loads(Path("samples/rolls.json").read_text())


def scan(path):
    theory = "theory" in path                       # theory sheets: 10 single date columns, any number of rows
    return scanner.scan_sheet(scanner.load_image(Path(path).read_bytes()), 1, None if theory else 26,
                              "theory" if theory else "practical")


data = {}
for path, first in sheets.items():
    res = scan(path)
    i0 = keys.index(first)
    data[path] = (res, i0, *scanner.digit_training_samples(res, keys[i0:i0 + len(res.cells)]))

if args.cv:
    for held in data:
        X = np.vstack([v[2] for p, v in data.items() if p != held]); y = np.concatenate([v[3] for p, v in data.items() if p != held])
        scanner._DIGITS = scanner._KNN(X.astype(np.float32) / 255.0, y.astype(int))
        res, i0 = data[held][0], data[held][1]
        m = scanner.match_rows_builtin(res, keys)
        if m is None:
            print(f"test on {held}: evidence too weak (falls back to the 'first student' choice)")
            continue
        aligned, info = m
        right = sum(k == keys[i0 + i] for i, (k, _) in enumerate(aligned))
        print(f"test on {held} (reader trained on the OTHER sheet): right student on {right}/{len(aligned)} rows, "
              f"evidence margin {info['margin']:.2f}/row, {info['skips']} skips")

X = np.vstack([v[2] for v in data.values()]); y = np.concatenate([v[3] for v in data.values()])
fb = Path("feedback_digits.npz")
if fb.exists():
    z = np.load(fb); X, y = np.vstack([X, z["X"]]), np.concatenate([y, z["y"]])
np.savez_compressed("digits.npz", X=X, y=y)
print(f"saved digits.npz from {len(y)} digit samples")
