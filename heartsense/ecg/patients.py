"""Results per patient, and 95% confidence intervals that resample patients rather than beats.

    python -m heartsense.ecg.patients

Beats from one person are not independent: a single patient can hold most of the beats of a
class. Resampling whole patients (2,000 times) gives intervals that reflect that. MIT-BIH
recordings 201 and 202 come from one person, and INCART's 75 recordings from 32 people, so
those are grouped before resampling.
"""
from __future__ import annotations

import json
import re

import numpy as np
from sklearn.metrics import confusion_matrix

from ..config import MODELS, REPORTS, ROOT, load_config
from .labels import CLASSES
from .model import load_model, predict_logits
from .wide import build, from_confusion

DRAWS = 2000
MEASURES = {
    "accuracy": lambda r: r["accuracy"], "macro_f1": lambda r: r["macro_f1"],
    "sensitivity": lambda r: r["flagging"]["sensitivity"], "specificity": lambda r: r["flagging"]["specificity"],
    "flag_precision": lambda r: r["flagging"]["precision"],
    **{f"{m}_{c}": (lambda r, m=m, c=c: r["per_class"][c][m]) for c in "SV" for m in ("recall", "precision")},
}


def person(database: str, record: str) -> str:
    if database == "mitbih":
        return "201" if record == "202" else record
    text = (ROOT / "data/raw/incartdb" / f"{record}.hea").read_text(errors="ignore")
    return "patient " + re.search(r"#\s*patient\s+(\d+)", text).group(1)


def main() -> None:
    cfg = load_config("ecg")
    model, _ = load_model(MODELS / "ecg_wide")
    rng = np.random.default_rng(42)
    out = {}
    for name in ("mitbih", "incart"):
        d = build("mitbih" if name == "mitbih" else "incartdb", cfg)
        keep = np.isin(d["record"], [str(r) for r in cfg["split"]["test_records"]]) if name == "mitbih" else slice(None)
        y, rec = d["y"][keep], d["record"][keep]
        pred = predict_logits(model, d["context"][keep], d["rhythm"][keep]).argmax(1)
        people = np.array([person(name, r) for r in rec])
        ids = np.unique(people)
        tables = np.stack([confusion_matrix(y[people == p], pred[people == p], labels=range(5)) for p in ids])
        whole = from_confusion(tables.sum(0))
        draws = {m: [] for m in MEASURES}
        for _ in range(DRAWS):
            r = from_confusion(tables[rng.integers(0, len(ids), len(ids))].sum(0))
            for m, f in MEASURES.items():
                draws[m].append(f(r))
        ci = {m: {"value": f(whole), "low": float(np.percentile(draws[m], 2.5)), "high": float(np.percentile(draws[m], 97.5))}
              for m, f in MEASURES.items()}
        each = []
        for p, t in zip(ids, tables):
            r = from_confusion(t)
            each.append({"person": p, "beats": int(t.sum()), "accuracy": r["accuracy"],
                         **{f"{c}_beats": int(t[i].sum()) for i, c in enumerate(CLASSES)},
                         "S_found": int(t[1, 1]), "V_found": int(t[2, 2]), "false_flags": int(t[0, 1:].sum())})
        out[name] = {"people": len(ids), "intervals": ci, "per_person": each}
        print(f"\n{name}: {len(ids)} people")
        for m, v in ci.items():
            print(f"  {m:18s} {v['value']:.3f}  ({v['low']:.3f} to {v['high']:.3f})")
        worst = sorted(each, key=lambda e: e["accuracy"])[:3]
        print("  lowest accuracy:", [(e["person"], round(e["accuracy"], 3), e["beats"]) for e in worst])
    (REPORTS / "ecg_patients.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
