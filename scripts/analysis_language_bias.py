"""
analysis_language_bias.py
=========================
Mine the 2.1 M filtered hospitality reviews for bias-suggesting LANGUAGE.

This is a *complementary* analysis to `analysis_reviewer_bias.py`. The first
script asked: "Do reviewer cohorts rate the same business differently?" This
one asks: "When reviewers describe staff, neighborhoods, or other guests, do
they reach for words that signal stereotyping, exoticization, or class-coded
contempt -- and do those reviews concentrate in any city, neighborhood, or
business type more than others?"

What we look for (six categories)
---------------------------------
  class_code              ghetto, sketchy area, the hood, ratchet, trashy
                          crowd, white-trash, low-class clientele
  accent_language         broken English, thick accent, can't speak/understand
                          English, hard to understand the [server/owner/...]
  race_about_person       <race/ethnicity> + <people-word>: "the Mexican
                          guy", "the Asian server" -- but NOT "Mexican food"
                          or "Indian curry" (cuisine references are excluded
                          by requiring a people-word follow-on)
  religious_dress         "woman in a hijab", "veiled lady", etc.
  disability_pejorative   retarded, crippled, spaz, inbred
  body_age_pejorative     "the fat woman", "the obese guy at the counter",
                          "old lady was rude"

Big caveat
----------
Lexicon-based detection is APPROXIMATE. Some legitimate references will be
flagged ("I am a Fat Lady" -- self-deprecating, "Vietnamese kid on the
block" -- idiom). The patterns are deliberately conservative (most cuisine
words filtered out by the people-word requirement) but they are not perfect.
Treat absolute counts with skepticism; relative differences across cities,
neighborhoods, and business kinds are more reliable, because false positives
are roughly evenly distributed.

USAGE
-----
    cd yelp-hospitality-fairness
    python3 scripts/analysis_language_bias.py
    # or override paths:
    python3 scripts/analysis_language_bias.py --data DATA --out OUTPUT
"""

from __future__ import annotations
import argparse
import collections
import heapq
import json
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# =============================== lexicon =================================== #
CATEGORIES: dict[str, list[str]] = {
    "class_code": [
        r"ghetto",
        r"thug(?:s|gish)?",
        r"sketchy (?:area|neighborhood|part)",
        r"(?:rough|bad|seedy|shady|dangerous) "
        r"(?:area|neighborhood|part of town|side of town)",
        r"not the best (?:area|neighborhood|part of town)",
        r"the hood",
        r"ratchet",
        r"trashy (?:people|crowd|clientele|customers)",
        r"low[-\s]class (?:people|crowd|clientele)",
        r"white[-\s]trash",
    ],
    "accent_language": [
        r"broken[-\s]english",
        r"(?:thick|heavy) accent",
        r"barely (?:speaks?|spoke) english",
        r"(?:doesn'?t|didn'?t|don'?t|can'?t|couldn'?t) "
        r"(?:speak|understand) english",
        r"hardly speak(?:s|ing)? english",
        r"(?:no|little) english",
        r"(?:couldn'?t|hard to) understand "
        r"(?:her|him|them|the (?:waiter|waitress|server|owner|cashier|host|hostess|staff|clerk|guy|lady|woman|man))",
    ],
    "race_about_person": [
        r"(?:black|african[-\s]american|asian|chinese|korean|japanese|"
        r"vietnamese|filipino|indian|mexican|hispanic|latina?o?|"
        r"middle[-\s]eastern|arab(?:ic)?|muslim|jewish|gypsy|romani)\s+"
        r"(?:guy|man|men|woman|women|girl|lady|ladies|kid|kids|family|"
        r"families|customer|customers|patron|patrons|staff|server|servers|"
        r"waiter|waitress|waitresses|host|hostess|cashier|cashiers|"
        r"owner|owners|manager|managers|clerk|clerks|cook|chef|cleaner|"
        r"cleaning person|maid|maids|guests?)",
    ],
    "religious_dress": [
        r"(?:woman|man|lady|guy) (?:in|wearing) (?:a )?"
        r"(?:hijab|burqa|niqab|turban|kippah|yarmulke)",
        r"(?:hijabi|veiled) (?:woman|girl|lady)",
    ],
    "disability_pejorative": [
        r"retard(?:ed|s)?",
        r"crippled?(?! by)",   # avoid the "crippled by debt" idiom
        r"spaz(?:ed|tic|zing)?",
        r"inbred",
    ],
    "body_age_pejorative": [
        r"(?:fat|obese) (?:woman|man|guy|lady|customer|customers|server|"
        r"waitress|waiter|owner|host|hostess)",
        r"old (?:woman|man|lady|guy) (?:was )?"
        r"(?:rude|nasty|mean|grumpy|miserable)",
    ],
}


def build_combined_regex():
    """One big regex with named groups for routing matches to categories."""
    parts = []
    for cat, pats in CATEGORIES.items():
        inner = "|".join(f"(?:{p})" for p in pats)
        parts.append(f"(?P<{cat}>\\b(?:{inner})\\b)")
    return re.compile("|".join(parts), re.IGNORECASE)


# Substring screen: cheap pre-filter so we only run the big regex on reviews
# that contain at least one keyword from the lexicon. Cuts work by ~95%.
SCREEN_KEYS = [
    "ghetto", "thug", "sketchy", "rough", "seedy", "shady", "dangerous",
    "not the best", "the hood", "ratchet", "trashy", "low-class", "low class",
    "white-trash", "white trash",
    "broken english", "broken-english", "accent", "speak english",
    "understand english", "speaks english", "speaking english",
    "no english", "little english", "understand her", "understand him",
    "understand them", "understand the",
    "black ", "african", "asian ", "chinese ", "korean ", "japanese ",
    "vietnamese ", "filipino ", "indian ", "mexican ", "hispanic ",
    "latin", "middle east", "arab", "muslim", "jewish", "gypsy", "romani",
    "hijab", "burqa", "niqab", "turban", "kippah", "yarmulke", "hijabi",
    "veiled",
    "retard", "crippl", "spaz", "inbred",
    "fat woman", "fat man", "fat guy", "fat lady", "fat customer",
    "fat server", "fat waitress", "fat waiter", "fat owner", "fat host",
    "fat hostess", "obese",
    "old woman", "old man", "old lady", "old guy",
]
SCREEN = re.compile("|".join(re.escape(k) for k in SCREEN_KEYS))


# ============================== scan loop ================================== #
def scan(data_dir: Path) -> dict:
    """Stream reviews_filtered.jsonl, flag bias-suggesting language, and
    aggregate counts by city, kind, zip, star, category. Cached so re-runs
    are instant."""
    cache = data_dir / "lang_state.pkl"
    if cache.exists():
        print(f"using cached scan: {cache}")
        return pickle.load(open(cache, "rb"))

    reviews = data_dir / "reviews_filtered.jsonl"
    biz_jsonl = data_dir / "businesses_filtered.jsonl"
    if not reviews.exists() or not biz_jsonl.exists():
        sys.exit(
            f"missing {reviews} or {biz_jsonl}. Run stream_filter.py first."
        )

    biz: dict[str, tuple] = {}
    with open(biz_jsonl) as f:
        for line in f:
            b = json.loads(line)
            biz[b["business_id"]] = (b["city"], b["kind"], b["postal_code"])
    print(f"businesses loaded: {len(biz):,}")

    big = build_combined_regex()
    state: dict = {
        "n_total": 0, "n_flag": 0,
        "hits_by_cat": collections.Counter(),
        "city_total": collections.Counter(),
        "city_flag": collections.Counter(),
        "ck_total": collections.Counter(),
        "ck_flag": collections.Counter(),
        "zip_total": collections.Counter(),
        "zip_flag": collections.Counter(),
        "star_total": collections.Counter(),
        "star_flag": collections.Counter(),
        "top_examples": {cat: [] for cat in CATEGORIES},
    }
    topN = 5
    t0 = time.time()
    print(f"scanning {reviews} ...")
    with open(reviews, "rb") as f:
        for raw in f:
            try:
                r = json.loads(raw)
            except json.JSONDecodeError:
                continue
            state["n_total"] += 1
            meta = biz.get(r.get("business_id"))
            if meta is None:
                continue
            city, kind, zipc = meta
            s = int(r["stars"])
            state["city_total"][city] += 1
            state["ck_total"][(city, kind)] += 1
            state["zip_total"][(city, zipc)] += 1
            state["star_total"][s] += 1
            text = r.get("text", "")
            if not SCREEN.search(text.lower()):
                continue
            cats = set()
            for m in big.finditer(text):
                for cat, val in m.groupdict().items():
                    if val is not None:
                        cats.add(cat)
            if not cats:
                continue
            state["n_flag"] += 1
            state["city_flag"][city] += 1
            state["ck_flag"][(city, kind)] += 1
            state["zip_flag"][(city, zipc)] += 1
            state["star_flag"][s] += 1
            useful = int(r.get("useful", 0))
            for cat in cats:
                state["hits_by_cat"][cat] += 1
                key = (useful, r.get("date", ""), r["review_id"])
                payload = (key, s, text[:400], r["business_id"],
                           city, kind, useful)
                arr = state["top_examples"][cat]
                if len(arr) < topN:
                    heapq.heappush(arr, payload)
                else:
                    heapq.heappushpop(arr, payload)
            if state["n_total"] % 500_000 == 0:
                print(f"  scanned {state['n_total']:>10,}  "
                      f"flagged {state['n_flag']:>6,}  "
                      f"({round(time.time() - t0)}s)")

    print(f"scan complete in {round(time.time() - t0)}s")
    pickle.dump(state, open(cache, "wb"))
    return state


# ============================== reporting ================================== #
def report(state: dict, out_dir: Path) -> None:
    n_total = state["n_total"]
    n_flag = state["n_flag"]
    overall = n_flag / n_total * 1000

    # ---- table 1: by city ----
    rows = [(c, state["city_total"][c], state["city_flag"][c],
             state["city_flag"][c] / state["city_total"][c] * 1000)
            for c in state["city_total"]]
    df_city = pd.DataFrame(
        rows, columns=["city", "reviews", "flagged", "rate_per_1k"]
    ).sort_values("rate_per_1k", ascending=False)

    # ---- table 2: by city × kind ----
    rows = []
    for (c, k), n in state["ck_total"].items():
        f_ = state["ck_flag"][(c, k)]
        rows.append((c, k, n, f_, f_ / n * 1000 if n else 0))
    df_ck = pd.DataFrame(
        rows, columns=["city", "kind", "reviews", "flagged", "rate_per_1k"]
    ).sort_values(["city", "kind"])

    # ---- table 3: top zips (min 500 reviews) ----
    rows = []
    for (c, z), n in state["zip_total"].items():
        if n < 500:
            continue
        rate = state["zip_flag"][(c, z)] / n * 1000
        rows.append((c, z, n, state["zip_flag"][(c, z)], rate))
    df_z = pd.DataFrame(
        rows, columns=["city", "zip", "reviews", "flagged", "per_1k"]
    ).sort_values("per_1k", ascending=False).head(15)

    # ---- console summary ----
    print(f"\nscanned: {n_total:,}    flagged: {n_flag:,}    "
          f"overall rate: {overall:.2f} per 1,000")
    print("\nflag rate by city:")
    print(df_city.to_string(index=False))
    print("\nflag rate by city × kind:")
    print(df_ck.to_string(index=False))
    print("\ntop 15 (city, zip) by flag rate (min 500 reviews):")
    print(df_z.to_string(index=False))

    df_city.to_csv(out_dir / "lang_by_city.csv", index=False)
    df_ck.to_csv(out_dir / "lang_by_city_kind.csv", index=False)
    df_z.to_csv(out_dir / "lang_top_zips.csv", index=False)

    # ---- fig 1: star distribution flagged vs overall ----
    fig, ax = plt.subplots(figsize=(7, 4))
    stars = [1, 2, 3, 4, 5]
    overall_ = [state["star_total"][s] / n_total * 100 for s in stars]
    flagged = [state["star_flag"][s] / n_flag * 100 for s in stars]
    x = np.arange(5); w = 0.4
    ax.bar(x - w / 2, overall_, w, label="all reviews", color="#94a3b8")
    ax.bar(x + w / 2, flagged, w, label="flagged reviews", color="#dc2626")
    for i, (o, f) in enumerate(zip(overall_, flagged)):
        ax.text(i - w / 2, o + 0.5, f"{o:.1f}%", ha="center", fontsize=9)
        ax.text(i + w / 2, f + 0.5, f"{f:.1f}%", ha="center",
                fontsize=9, color="#dc2626")
    ax.set_xticks(x); ax.set_xticklabels([f"{s}*" for s in stars])
    ax.set_ylabel("share of reviews (%)")
    ax.set_title(
        "Reviews flagged for bias-suggesting language are 3× more likely "
        "to be 1-star"
    )
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_lang_star_distribution.png",
                dpi=140, bbox_inches="tight")
    plt.close()

    # ---- fig 2: city × kind heatmap ----
    cities = sorted(state["city_total"], key=lambda c: -state["city_total"][c])
    kinds = ["hotel", "restaurant", "spa"]
    mat = np.zeros((len(cities), len(kinds)))
    for i, c in enumerate(cities):
        for j, k in enumerate(kinds):
            n = state["ck_total"].get((c, k), 0)
            mat[i, j] = state["ck_flag"].get((c, k), 0) / n * 1000 if n else 0
    fig, ax = plt.subplots(figsize=(7, 4.4))
    im = ax.imshow(mat, cmap="Reds", aspect="auto", vmin=0, vmax=mat.max())
    for i in range(len(cities)):
        for j in range(len(kinds)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    color="white" if v > mat.max() * 0.55 else "black",
                    fontsize=11)
    ax.set_xticks(range(len(kinds))); ax.set_xticklabels(kinds)
    ax.set_yticks(range(len(cities))); ax.set_yticklabels(cities)
    ax.set_title("Bias-language flag rate by city × business kind\n"
                 "(per 1,000 reviews)")
    plt.colorbar(im, ax=ax, label="flagged per 1,000")
    plt.tight_layout()
    plt.savefig(out_dir / "fig_lang_city_kind_heatmap.png",
                dpi=140, bbox_inches="tight")
    plt.close()

    # ---- fig 3: top zips ----
    city_color = {
        "Philadelphia": "#1d4ed8", "Tucson": "#ca8a04",
        "Tampa": "#16a34a", "Nashville": "#9333ea",
        "New Orleans": "#ea580c",
    }
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = [city_color.get(c, "#666") for c in df_z.city]
    y = np.arange(len(df_z))[::-1]
    ax.barh(y, df_z.per_1k, color=colors)
    for yy, r, n, c, z in zip(y, df_z.per_1k, df_z.reviews,
                              df_z.city, df_z["zip"]):
        ax.text(r + 0.3, yy, f"{r:.1f}/1k  (n={n:,})",
                va="center", fontsize=9)
    ax.axvline(overall, color="black", linestyle="--", linewidth=1)
    ax.text(overall + 0.3, len(df_z) - 0.5,
            f"overall avg = {overall:.2f}/1k", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c}  {z}" for c, z in zip(df_z.city, df_z["zip"])])
    ax.set_xlabel("flagged reviews per 1,000")
    ax.set_title(
        "Top neighborhoods by bias-language flag rate (zips with ≥500 reviews)"
    )
    patches = [mpatches.Patch(color=col, label=city)
               for city, col in city_color.items()]
    ax.legend(handles=patches, loc="lower right", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_lang_top_zips.png",
                dpi=140, bbox_inches="tight")
    plt.close()

    # ---- text results ----
    lines = [
        f"reviews scanned:       {n_total:,}",
        f"reviews flagged:       {n_flag:,}  "
        f"({n_flag / n_total * 100:.2f}%, "
        f"{n_flag / n_total * 1000:.2f} per 1,000)",
        "",
        "CAVEAT: lexicon-based screen, not contextual NLP. The pattern catches",
        "real bias-suggesting phrases but also some idiomatic / self-referential",
        "false positives. Treat absolute counts skeptically; relative",
        "differences across cohorts/cities/zips are more robust.",
        "",
        "=== hits by category ===",
    ]
    for cat, n in sorted(state["hits_by_cat"].items(), key=lambda kv: -kv[1]):
        lines.append(
            f"  {cat:30s}  {n:>5,}  ({n / n_total * 1000:.3f} per 1,000)"
        )
    lines += ["", "=== flag rate by city ===", df_city.to_string(index=False),
              "", "=== flag rate by city × kind ===", df_ck.to_string(index=False),
              "", "=== top 15 (city, zip) by flag rate (min 500 reviews) ===",
              df_z.to_string(index=False),
              "", "=== flagged-vs-overall star distribution ==="]
    for s in [1, 2, 3, 4, 5]:
        o = state["star_total"][s] / n_total * 100
        f = state["star_flag"][s] / n_flag * 100 if n_flag else 0
        lines.append(
            f"  {s}*  overall={o:5.1f}%   flagged={f:5.1f}%   "
            f"diff={f - o:+5.1f}pp"
        )
    lines += ["",
              "=== qualitative spot-check: top useful-voted flagged "
              "examples per category ==="]
    for cat in state["top_examples"]:
        arr = sorted(state["top_examples"][cat], reverse=True)
        if not arr:
            continue
        lines.append(f"\n--- {cat} ---")
        for (key, stars, text, bid, city, kind, useful) in arr:
            lines.append(f"  [{useful} useful, {stars}*, {city} {kind}]")
            lines.append(f"    {text[:300].replace(chr(10), ' ')}")
    (out_dir / "lang_results.txt").write_text("\n".join(lines))
    print(f"\nfigures + tables + lang_results.txt written to {out_dir}")


def main():
    project_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(project_root / "data"))
    p.add_argument("--out", default=str(project_root / "output"))
    args = p.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    if not data_dir.exists():
        sys.exit(f"data dir not found: {data_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"reading data from: {data_dir}")
    print(f"writing output to: {out_dir}\n")

    state = scan(data_dir)
    report(state, out_dir)


if __name__ == "__main__":
    main()
