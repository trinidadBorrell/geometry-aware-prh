"""exp-057: variation over candidate draws against the paper's intervals. python analyze.py"""

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
s = importlib.util.spec_from_file_location("i45", ROOT / "experiments/exp-045-intervals/intervals.py")
I45 = importlib.util.module_from_spec(s)
s.loader.exec_module(I45)
OUT = ROOT / "results/exp-057-candidate-draws"
z, zn = np.load(OUT / "draws.npz"), np.load(OUT / "null.npz")
raw, per, reps = z["raw"], z["per"].astype(np.float64), list(z["reps"])  # [D, k, rep, vision], [.., n]
D, n, llm = len(raw), per.shape[-1], [i for i, r in enumerate(reps) if r.startswith("llm")]
fams = [reps[i] for i in llm]  # one LLM per family
res = json.loads((ROOT / "results/exp-055-overlap-frontier/analysis.json").read_text())
old, cond = res["contrasts"], res["conditions"]
stored = [json.loads(x) for x in (ROOT / "results/exp-055-overlap-frontier/scores/coco_c1.jsonl").read_text().splitlines()]
stored = {(r["rep"].replace("/", "__"), r["vision"], r["k"]): r for r in stored if r["condition"] == "tau0"}
null = zn["null"].mean(0)
print("same first two draws in both files:", np.array_equal(raw[:2], zn["raw"]))
print("null, largest difference between two draws, per k:", np.abs(zn["null"][0] - zn["null"][1]).max((1, 2)).round(5))
for q, k in enumerate((10, 100)):
    b, score = (5 if k == 10 else 1), raw[:, q] - null[q]
    print(f"\n== k = {k}, the paper uses {b} draw(s)")
    dif = [score[:, i, j].mean() - (stored[r, v, k]["raw"] - stored[r, v, k]["null"]) for i, r in enumerate(reps) for j, v in enumerate(z["vision"]) if (r, v, k) in stored]
    print(f"LLM scores, mean of {D} draws minus exp-055's: {len(dif)} compared, largest {np.abs(dif).max():.4f}")
    print("mean over vision models: " + ", ".join(f"{r.split('__')[-1]} {score[:, i].mean():+.4f}" for i, r in enumerate(reps)))
    one = score.std(0, ddof=1)
    print(f"SD over draws of a score, one draw: median {np.median(one):.5f}, largest {one.max():.5f}; as used: largest {one.max() / b**0.5:.5f}")
    m = score.mean(2)
    c = m[:, llm].mean(1) - m[:, 0]  # LLMs minus word counts, one value per draw
    print(f"LLMs minus counts {c.mean():.4f}: SD one draw {c.std(ddof=1):.5f}, as used {c.std(ddof=1) / b**0.5:.5f}, range over draws {np.ptp(c):.5f}")
    item = per[:, q][:, llm].mean((1, 2)) - per[:, q, 0].mean(1)  # [D, n]
    within = item.var(0, ddof=1).mean()
    print(f"image SE with {b} draw(s) {np.sqrt(np.mean([item[s : s + b].mean(0).var(ddof=1) / n for s in range(0, D, b)])):.5f}; with {D} draws {item.mean(0).std(ddof=1) / n**0.5:.5f}; "
          f"draw SD predicted from single images, one draw {np.sqrt(within / n):.5f}")  # fmt: skip
    ivs = [I45.interval(m[s : s + b][:, llm].mean(0) - m[s : s + b, 0].mean(), fams, I45.image_se(item[s : s + b].mean(0)) if k == 10 else None) for s in range(0, D, b)]
    hw = np.array([(i["hi"] - i["lo"]) / 2 for i in ivs])
    print(f"interval recomputed from separate draws ({len(ivs)}): lower {min(i['lo'] for i in ivs):.4f}..{max(i['lo'] for i in ivs):.4f}, upper {min(i['hi'] for i in ivs):.4f}..{max(i['hi'] for i in ivs):.4f}, half-width {hw.min():.4f}..{hw.max():.4f}")
    se_img = float(np.mean([I45.image_se(x) for x in item]))
    t = 2.7764
    for name, e in old.items():
        s_, cnd, kk, g, base = name.split("|")
        if kk == str(k) and g == "mean4" and base == "counts" and not cnd.startswith(("free", "wikitext", "heldout", "none")):
            cover = cond[f"{s_}|{cnd}"]["counted"]
            f = (n / cover) ** 0.5
            draw = c.std(ddof=1) / b**0.5 * f
            add = np.hypot(e["se"], draw)
            full = np.hypot(e["se_family"], 1.5 * se_img * f)
            print(f"   {s_:12s}{cnd:8s} counted {cover:6d}: half-width {t * e['se']:.4f}, plus draws {t * add:.4f} (+{100 * (add / e['se'] - 1):.1f}%)" + (f", plus images and draws {t * full:.4f}; mean {e['mean']:.3f}" if k == 100 else ""))

print("\n== every k = 100 contrast with word counts and TF-IDF (four vision models): families only against families, images and draws")
item = per[:, 1][:, llm].mean((1, 2)) - per[:, 1, 0].mean(1)
se_img, worst = float(np.mean([I45.image_se(x) for x in item])), []
for name, e in old.items():
    s_, cnd, kk, g, base = name.split("|")
    if kk == "100" and g == "mean4" and base in ("counts", "tfidf"):
        f = (n / cond[f"{s_}|{cnd}"]["counted"]) ** 0.5
        h = t * np.hypot(e["se_family"], 1.5 * se_img * f)  # the single-draw image error contains the draw
        worst.append((h / (t * e["se"]), abs(e["mean"]) / h, name))
print(f"{len(worst)} contrasts; widest increase x{max(worst)[0]:.2f} ({max(worst)[2]}), median x{np.median([w[0] for w in worst]):.2f}; smallest |mean| / half-width {min(w[1] for w in worst):.1f}")
