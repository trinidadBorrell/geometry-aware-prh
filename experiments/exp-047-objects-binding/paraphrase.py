"""exp-047, the dataset's paraphrase P2 against the false caption N, every item. Rules: README ("Added 2026-12-16").

    uv run python experiments/exp-047-objects-binding/paraphrase.py --dir results/exp-047-objects-binding
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from analyze import BASE, CATS, I45, LLMS, VIS, Scores, ci, contrast, per_image, single

GROUPS = {**{c: {c} for c in CATS}, "attribute and relation": {"replace_att", "replace_rel"}, "both swaps": {"swap_att", "swap_obj"}, "attribute, relation, swaps": set(CATS) - {"replace_obj"}, "all": set(CATS)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dir", type=Path, required=True)
    d = p.parse_args().dir
    with gzip.open(d / "texts.json.gz", "rt", encoding="utf-8") as fh:
        items = json.load(fh)["items"]
    S = Scores(d / "scores/p2")
    image, cat = np.array([x["image"] for x in items]), np.array([x["cat"] for x in items])
    n, ok = image.max() + 1, ~np.array([x["identical"] or x["P2_identical"] for x in items])
    same = np.array([x["same_words"] for x in items])
    small = np.array([x["P2_changed"] <= x["n_changed"] + 1 for x in items])
    print("items", ok.sum(), "| largest change of a P1/N mean against the first run", max(m["off"] for m in S.m.values()))
    rows, t = {}, []

    def row(key, v, m, use):
        out = {}
        for g, rs in {"LLMs": LLMS, **BASE}.items():
            f = contrast if g == "LLMs" else single
            x = {c: per_image(np.stack([S.a(r, v, m, c) for r in rs]), image, use, n) for c in ("P1", "N", "P2")}
            out[g] = {"N-P2": f(x["N"] - x["P2"]), "P1-P2": f(x["P1"] - x["P2"]), "P1-N": f(x["P1"] - x["N"])}
        rows[key] = out
        t.append(f"| {key} | {out['LLMs']['N-P2']['images']} | {ci(out['LLMs']['P1-N'])} | {ci(out['LLMs']['P1-P2'])} | **{ci(out['LLMs']['N-P2'])}**, {out['LLMs']['N-P2']['n_pos']}/10 | "
                 + " | ".join(f"{ci(out[g]['N-P2'])}" for g in BASE) + " |")  # fmt: skip

    for v in VIS:
        for m in ("k10", "k100", "pair"):
            if v == "dinov2g" or m == "k10":
                for g, cs in GROUPS.items():
                    row(f"{v}, {m}, {g}", v, m, ok & np.isin(cat, list(cs)))
    for name, use in (("swaps, exactly the same words", same), ("paraphrase changes at most one word more than N", small)):
        row(f"dinov2g, k10, {name}", "dinov2g", "k10", ok & use)
    lead = {}  # exploratory: paraphrase loss, LLMs minus the median set of each baseline
    for g, cs in GROUPS.items():
        use = ok & np.isin(cat, list(cs))
        f = lambda rs, use=use: per_image(np.stack([S.a(r, "dinov2g", "k10", "P1") - S.a(r, "dinov2g", "k10", "P2") for r in rs]), image, use, n)  # noqa: E731
        x = f(LLMS)
        for b, rs in BASE.items():
            y = f(rs)
            lead[f"{g}, {b}"] = contrast(x - y[np.argsort(np.nanmean(y, 1))[len(rs) // 2]]) | {"baseline": single(y)}
    h = I45.holm({c: rows[f"dinov2g, k10, {c}"]["LLMs"]["N-P2"]["p"] for c in CATS})
    old = {f"{v}, {c}": contrast(np.stack([S.z[r][f"set/{v}/{c}/N"].astype(float) - S.z[r][f"set/{v}/{c}/P2"] for r in LLMS])) for v in VIS for c in CATS}
    (d / "paraphrase.json").write_text(json.dumps({"rows": rows, "holm": h, "older scoring": old, "paraphrase loss, LLMs - baseline": lead}, indent=1))
    head = ["# Paraphrase against false caption, every item", "", "N - P2 above 0: the true paraphrase aligns worse than the false caption.", "",
            "| set | images | LLMs P1-N | LLMs P1-P2 | LLMs N-P2 | " + " | ".join(f"{b} N-P2" for b in BASE) + " |", "|---|---:|" + "---|" * (3 + len(BASE))]  # fmt: skip
    t = [*head, *t, "", "Holm p (DINOv2, k = 10): " + ", ".join(f"{c} {x:.2g}" for c, x in h.items()), "", "Older scoring (all captions of a category replaced at once), N - P2:", "", *[f"- {k}: {ci(x)}, {x['n_pos']}/10" for k, x in old.items()]]
    t += ["", "Paraphrase loss P1 - P2 (exploratory):", "", *[f"- {k}: baseline {ci(x['baseline'])}, LLMs - baseline {ci(x)}, {x['n_pos']}/10" for k, x in lead.items()]]
    (d / "paraphrase.md").write_text("\n".join(t) + "\n", encoding="utf-8")
    print("\n".join(t))


if __name__ == "__main__":
    main()
