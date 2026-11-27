"""Run the scanner on every labelled sample sheet (labels.json) and report cell accuracy:  python evaluate.py
Note: the shipped model was trained on these sheets, so this is optimistic; use  python train.py --cv  for the honest
train-on-the-other-sheets / test-on-this-one estimate."""
import collections, json, sys
sys.path.insert(0, ".")
import scanner

labels = json.load(open("labels.json"))
cache, per = {}, collections.defaultdict(lambda: [0, 0, 0, 0])      # image -> [cells, right, confident wrong, flagged]
for item in labels:
    img = cache.setdefault(item["image"], scanner.load_image(open(item["image"], "rb").read()))
    res = scanner.scan_sheet(img, item["expt"], item.get("n_students"), item.get("layout", "practical"))
    ab, blank, skip = set(item["ab_rows"]), set(item.get("blank_rows", [])), set(item.get("skip_rows", []))
    s = per[item["image"]]
    if res.n_rows_found != item["n_students"]:
        print(f"  !! {item['image']} column {item['expt']}: found {res.n_rows_found} rows, expected {item['n_students']}")
    for c in res.cells:
        n = c.row + 1
        if n in skip:
            continue
        truth_absent = n in ab or n in blank
        wrong = (c.status != "P") != truth_absent
        s[0] += 1; s[1] += not wrong; s[2] += wrong and c.confidence >= 0.85; s[3] += c.confidence < 0.85
tot = [0, 0, 0, 0]
for img, s in per.items():
    print(f"{img}: {s[1]}/{s[0]} cells right ({s[1] / s[0]:.1%}), {s[2]} confident mistakes, {s[3]} flagged for review")
    tot = [a + b for a, b in zip(tot, s)]
print(f"ALL: {tot[1]}/{tot[0]} = {tot[1] / tot[0]:.1%}; confident mistakes {tot[2]}; flagged {tot[3]}")
