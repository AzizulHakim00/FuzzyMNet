"""Validate public aggregate tables without using any licensed data."""
from pathlib import Path
import csv
import math
import statistics
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1] / "results" / "PAR_five_seed"
def rows(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def main():
    comparisons = rows("model_comparison.csv")
    summaries = rows("seed_summary.csv")
    ablations = rows("paired_ablation.csv")
    groups = defaultdict(list)
    identities = set()
    for r in comparisons:
        key = (r["backbone"], r["model"], int(r["seed"]))
        assert key not in identities, key
        identities.add(key)
        assert int(r["N"]) == 246
        for m in ["Accuracy", "UAR", "UF1", "MacroPrecision"]:
            assert 0 <= float(r[m]) <= 1, (key, m)
        groups[key[:2]].append(r)
    assert len(comparisons) == 70 and len(groups) == len(summaries) == 14
    assert len({(r["backbone"],r["model"]) for r in summaries}) == 14
    for s in summaries:
        g = groups[(s["backbone"], s["model"])]
        assert {int(r["seed"]) for r in g} == set(range(42,47))
        for m in ["Accuracy","UAR","UF1","MCC"]:
            v = [float(r[m]) for r in g]
            assert math.isclose(statistics.mean(v),float(s[m+"_mean"]),abs_tol=1e-10)
            assert math.isclose(statistics.stdev(v),float(s[m+"_std"]),abs_tol=1e-10)
    for a in ablations:
        seed = int(a["seed"])
        a1 = next(r for r in groups[(a["backbone"], a["model"])] if int(r["seed"]) == seed)
        a2 = next(r for r in groups[(a["reference_backbone"], a["reference"])] if int(r["seed"]) == seed)
        assert math.isclose(float(a1["UF1"])-float(a2["UF1"]),float(a["UF1_delta"]),abs_tol=1e-10)
        assert float(a["CI_low"]) <= float(a["CI_high"])
    assert len(ablations) == 80
    assert sum(int(r["N"]) for r in comparisons) == 17220
    print("PASS: 70 model-seed rows, 14 summaries, 80 paired comparisons; 17,220 prediction count.")
    print("Aggregate consistency only; no private predictions, model checkpoints or retraining verified.")

if __name__ == "__main__":
    main()
