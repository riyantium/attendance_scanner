"""Train the Present-vs-AB classifier from labelled sheets.

labels.json: [{"image": "samples/x.png", "expt": 3, "n_students": 26, "ab_rows": [5, 9], "blank_rows": []}, ...]
Rows are 1-based. Every other row in that column is Present; blank rows are skipped (blank cells never reach the model).

  python train.py              # fit on everything and write model.json
  python train.py --cv         # also print an honest estimate: train on one sheet, test on the other
  python train.py --feedback   # also use feedback.csv saved from the app's export screen
"""
import argparse, csv, json
from pathlib import Path
import cv2, numpy as np
from sklearn.ensemble import RandomForestClassifier
import scanner

ap = argparse.ArgumentParser()
ap.add_argument("--labels", default="labels.json")
ap.add_argument("--feedback", action="store_true")
ap.add_argument("--cv", action="store_true")
args = ap.parse_args()


def build():
    X, y, sheet = [], [], []
    cache = {}
    for item in json.loads(Path(args.labels).read_text()):
        if item["image"] not in cache:
            cache[item["image"]] = scanner.load_image(Path(item["image"]).read_bytes())
        res = scanner.scan_sheet(cache[item["image"]], item["expt"], item.get("n_students"), item.get("layout", "practical"))
        t = res.rectified
        paper = float(np.percentile(cv2.cvtColor(t, cv2.COLOR_BGR2GRAY), 70))
        for c in res.cells:
            n = c.row + 1
            if n in item.get("blank_rows", []) or n in item.get("skip_rows", []):
                continue
            x0, ya, x1, yb = c.box
            ix, iy = int(.06 * (x1 - x0)), int(.14 * (yb - ya))
            f, ink, *_ = scanner.cell_features(t[ya + iy:yb - iy, x0 + ix:x1 - ix], paper)
            if ink < 0.02:
                continue
            X.append(f); y.append(0 if n in item.get("ab_rows", []) else 1); sheet.append(item["image"])
    return np.array(X), np.array(y), np.array(sheet)


def fit(X, y):
    return RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=3, class_weight="balanced",
                                  random_state=0).fit(X, y)


def export(clf):
    trees = []
    for e in clf.estimators_:
        tr = e.tree_
        v = tr.value[:, 0, :]
        p = (v[:, 1] / np.maximum(v.sum(1), 1e-9)).tolist()
        trees.append({"left": tr.children_left.tolist(), "right": tr.children_right.tolist(),
                      "feature": tr.feature.tolist(), "threshold": [round(float(x), 6) for x in tr.threshold],
                      "p": [round(x, 4) for x in p]})
    return {"type": "forest", "trees": trees, "features": scanner.FEATURE_NAMES}


X, y, sheet = build()
if args.feedback and Path("feedback.csv").exists():
    fb = list(csv.DictReader(open("feedback.csv")))
    fb = [r for r in fb if all(k in r for k in scanner.FEATURE_NAMES)]     # skip rows saved with the old feature set
    X = np.vstack([X] + [[[float(r[k]) for k in scanner.FEATURE_NAMES]] for r in fb]) if fb else X
    y = np.concatenate([y, [1 if r["label"] == "P" else 0 for r in fb]])
    sheet = np.concatenate([sheet, ["feedback"] * len(fb)])

if args.cv:
    for held in sorted(set(sheet) - {"feedback"}):
        tr, te = sheet != held, sheet == held
        clf = fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        conf = np.where(pred == 1, p, 1 - p)
        wrong = pred != y[te]
        print(f"test on {held}: accuracy {1 - wrong.mean():.1%} ({int(wrong.sum())}/{len(wrong)} wrong), "
              f"{int((wrong & (conf >= .85)).sum())} confident (>=85%) mistakes, "
              f"{int((conf < .85).sum())} cells would be flagged for review")

clf = fit(X, y)
print(f"trained on {len(y)} cells ({int((y == 0).sum())} AB / {int((y == 1).sum())} signed); train accuracy {clf.score(X, y):.2f}")
Path("model.json").write_text(json.dumps(export(clf), separators=(",", ":")))
