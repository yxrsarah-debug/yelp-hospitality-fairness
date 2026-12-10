"""
analysis_reviewer_bias.py
=========================
Reviewer-bias / rating-disparity analysis on the filtered Yelp hospitality
dataset (output of `stream_filter.py`).

What we look for
----------------
This script doesn't ask "are stars high or low" -- the prompt says NOT to
analyze for five-star ratings. Instead it asks: do certain reviewer cohorts
SYSTEMATICALLY rate the same business differently? And does Yelp's community
amplify some voices more than others? Five distinct angles:

  1. Cohort means.    Group reviewers into elite / prolific-non-elite /
                      casual / rookie. Compare their average stars.
                      A naive cross-sectional comparison.

  2. Within-business gap.    For each business reviewed by BOTH elite and
                             rookie users, compute the elite-minus-rookie
                             gap. This controls for the obvious confounder
                             that elite users may pick different places.
                             This is the headline finding.

  3. Account-age effect.    Bin reviewers by how long they've been on Yelp
                            at the time they wrote each review. New accounts
                            may rate harsher (suspicious of astroturf, or
                            simply less calibrated).

  4. Useful-vote amplification.    Which star ratings get the most "useful"
                                   community upvotes? If 1-star reviews are
                                   amplified more than 5-star ones, the
                                   ranking algorithm has a structural
                                   negativity bias that hurts businesses
                                   asymmetrically.

  5. Review-volume concentration.    What share of reviews go to the top
                                     10 % of businesses? Severe concentration
                                     means small/new businesses are
                                     statistically invisible -- a fairness
                                     concern even before any bias in tone.

Two figures get saved:
  fig_elite_premium_heatmap.png        -- main chart
  fig_useful_vote_amplification.png    -- supporting chart

Plus a results.txt with all the tables.

USAGE
-----
    # If you keep the default project layout (scripts/, data/, output/ side
    # by side) you can just run with no arguments from the project root:
    python3 scripts/analysis_reviewer_bias.py

    # Or override paths explicitly:
    python3 scripts/analysis_reviewer_bias.py \
        --data /path/to/data \
        --out  /path/to/output

`--data` should contain the .jsonl files produced by `stream_filter.py`.
"""

from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================ flat-frame builder ============================ #
def build_flat_frame(data_dir: Path) -> pd.DataFrame:
    """Join reviews + business + user metadata into one dataframe.

    Cached as `<data_dir>/reviews_flat.pkl` so the second run is fast.
    """
    cache = data_dir / "reviews_flat.pkl"
    if cache.exists():
        print(f"using cached frame: {cache}")
        return pd.read_pickle(cache)

    print("building flat frame from .jsonl files...")
    t0 = time.time()

    biz: dict[str, tuple] = {}
    with open(data_dir / "businesses_filtered.jsonl") as f:
        for line in f:
            b = json.loads(line)
            biz[b["business_id"]] = (
                b["city"], b["kind"], b["postal_code"],
                b.get("stars"), b.get("is_open"),
                (b.get("price")),
            )

    users: dict[str, tuple] = {}
    with open(data_dir / "users_filtered.jsonl") as f:
        for line in f:
            u = json.loads(line)
            elite_str = u.get("elite") or ""
            elite_years = (
                0 if not elite_str.strip()
                else len([x for x in elite_str.split(",") if x.strip()])
            )
            try:
                ys_year = int(u.get("yelping_since", "")[:4])
            except ValueError:
                ys_year = None
            friends = u.get("friends", "") or ""
            n_friends = (
                0 if (not friends) or friends.strip() == "None"
                else friends.count(",") + 1
            )
            users[u["user_id"]] = (
                u.get("review_count", 0), elite_years, ys_year,
                u.get("useful", 0), u.get("average_stars", 0.0),
                u.get("fans", 0), n_friends,
            )

    rows = []
    with open(data_dir / "reviews_filtered.jsonl") as f:
        for line in f:
            r = json.loads(line)
            b = biz.get(r["business_id"])
            u = users.get(r["user_id"])
            if b is None or u is None:
                continue
            city, kind, zipc, biz_stars, is_open, price = b
            urc, elite_years, ys_year, _, u_avg, u_fans, u_friends = u
            rows.append((
                r["user_id"], r["business_id"],
                int(r["stars"]), int(r.get("useful", 0)),
                int(r.get("funny", 0)), int(r.get("cool", 0)),
                r["date"][:10], len(r.get("text", "")),
                city, kind, zipc, biz_stars, price,
                urc, elite_years, ys_year, u_avg, u_fans, u_friends,
            ))

    df = pd.DataFrame(rows, columns=[
        "user_id", "business_id",
        "stars", "useful", "funny", "cool", "date", "text_len",
        "city", "kind", "zip", "biz_stars", "biz_price",
        "u_review_count", "u_elite_years", "u_yelping_since_year",
        "u_avg_stars", "u_fans", "u_friends",
    ])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["review_year"] = df["date"].dt.year.astype("Int16")
    df["account_age_at_review"] = (
        df["review_year"].astype("Int32")
        - df["u_yelping_since_year"].fillna(0).astype("Int32")
    )
    for c in [
        "stars", "useful", "funny", "cool", "text_len",
        "u_review_count", "u_elite_years", "u_yelping_since_year",
        "u_fans", "u_friends",
    ]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int32")
    df["biz_stars"] = df["biz_stars"].astype("float32")
    df["u_avg_stars"] = df["u_avg_stars"].astype("float32")
    for c in ["city", "kind", "zip", "biz_price"]:
        df[c] = df[c].astype("category")

    df.to_pickle(cache)
    print(f"  built and cached in {round(time.time() - t0)}s; "
          f"shape = {df.shape}")
    return df


# ============================== analyses =================================== #
def assign_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Tag each review with its reviewer cohort.

    elite              : user has been Yelp Elite at least one year
    prolific_non_elite : never Elite but >=50 lifetime reviews
    casual             : never Elite, 5-49 lifetime reviews
    rookie             : never Elite, <=4 lifetime reviews
    """
    out = df.copy()
    out["cohort"] = pd.Series(pd.NA, dtype="string")
    out.loc[out.u_elite_years >= 1, "cohort"] = "elite"
    out.loc[(out.u_elite_years == 0) & (out.u_review_count >= 50),
            "cohort"] = "prolific_non_elite"
    out.loc[(out.u_elite_years == 0) &
            (out.u_review_count.between(5, 49)), "cohort"] = "casual"
    out.loc[(out.u_elite_years == 0) & (out.u_review_count <= 4),
            "cohort"] = "rookie"
    return out


def cohort_means(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("cohort", observed=True).agg(
        n=("stars", "size"),
        mean_stars=("stars", "mean"),
        pct_1star=("stars", lambda s: (s == 1).mean() * 100),
        pct_5star=("stars", lambda s: (s == 5).mean() * 100),
        median_useful=("useful", "median"),
        mean_useful=("useful", "mean"),
    ).round(3)


def within_business_gap(df: pd.DataFrame) -> pd.DataFrame:
    """For each business reviewed by both elite and rookie users, compute the
    star gap (elite mean - rookie mean). This is the cleanest fairness
    measurement because it controls for which businesses each cohort frequents.
    """
    sub = df[df.cohort.isin(["elite", "rookie"])]
    g = (sub.groupby(["business_id", "cohort"])["stars"].mean()
              .unstack().dropna(subset=["elite", "rookie"]))
    g["gap"] = g["elite"].astype(float) - g["rookie"].astype(float)
    biz_meta = (df.drop_duplicates("business_id")
                  .set_index("business_id")[["city", "kind"]])
    return g.join(biz_meta).reset_index()


def account_age_effect(df: pd.DataFrame) -> pd.DataFrame:
    bins = [-1, 0, 1, 3, 7, 15, 40]
    labels = ["<1yr", "1yr", "2-3yr", "4-7yr", "8-15yr", "15+yr"]
    df = df.copy()
    df["age_bin"] = pd.cut(
        df.account_age_at_review.astype("Int32"),
        bins=bins, labels=labels,
    )
    return df.groupby("age_bin", observed=True)["stars"].agg(
        ["size", "mean"]
    ).round(3)


def useful_vote_amplification(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("stars", observed=True).agg(
        n=("stars", "size"),
        mean_useful=("useful", "mean"),
        pct_with_useful=("useful", lambda s: (s > 0).mean() * 100),
        median_useful=("useful", "median"),
    ).round(3)


def review_concentration(df: pd.DataFrame) -> tuple[float, float, int]:
    counts = df.groupby("business_id").size().sort_values(ascending=False)
    n = len(counts)
    top10 = counts.head(int(n * 0.10)).sum() / counts.sum() * 100
    bot50 = counts.tail(int(n * 0.50)).sum() / counts.sum() * 100
    return top10, bot50, n


# ============================== figures ==================================== #
def fig_elite_premium_heatmap(gap_df: pd.DataFrame, out_path: Path) -> None:
    pivot = (gap_df.groupby(["city", "kind"], observed=True)["gap"].mean()
                  .unstack().astype(float))
    pivot = pivot[["hotel", "restaurant", "spa"]]
    # order cities by city-level mean rookie rating descending = puts harshest
    # (and biggest gap) cities on top -- a rough but intuitive ordering
    pivot = pivot.sort_values("hotel", ascending=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center",
                    color="white" if abs(v) > 0.55 else "black", fontsize=11)
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, fontsize=11)
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index, fontsize=11)
    ax.set_title(
        'Within-business "Elite premium":\n'
        "mean (Elite stars − rookie stars) on the SAME business",
        fontsize=12,
    )
    plt.colorbar(im, ax=ax, label="star rating gap")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close()


def fig_useful_vote_amplification(amp: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    xs = amp.index.astype(int).tolist()
    vals = amp.mean_useful.astype(float).tolist()
    ax.bar(xs, vals,
           color=["#b91c1c", "#dc2626", "#a3a3a3", "#2563eb", "#1e40af"])
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=10)
    ax.set_xticks(xs)
    ax.set_xlabel("star rating")
    ax.set_ylabel('avg "useful" votes per review')
    ax.set_title("Negative reviews are amplified more than positive ones")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close()


# ================================ main ===================================== #
def main():
    # Default to <project_root>/data and <project_root>/output, where the
    # project root is the parent of this script's folder. So running
    #     python3 scripts/analysis_reviewer_bias.py
    # from the project root just works with no arguments.
    project_root = Path(__file__).resolve().parent.parent
    default_data = project_root / "data"
    default_out  = project_root / "output"

    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(default_data),
                   help=f"Path to data/ from stream_filter.py "
                        f"(default: {default_data})")
    p.add_argument("--out", default=str(default_out),
                   help=f"Where to write figures and results.txt "
                        f"(default: {default_out})")
    args = p.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    if not data_dir.exists():
        raise SystemExit(
            f"data folder not found: {data_dir}\n"
            f"pass --data /path/to/your/data, or run from the project root."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"reading data from: {data_dir}")
    print(f"writing output to: {out_dir}")
    print()

    df = build_flat_frame(data_dir)
    df = assign_cohort(df)

    lines: list[str] = []
    def w(s=""):
        print(s)
        lines.append(s)

    w(f"reviews:   {len(df):,}")
    w(f"businesses: {df.business_id.nunique():,}")
    w(f"users:      {df.user_id.nunique():,}")
    w("")

    w("=== 1. Cohort means (raw, not controlled for business choice) ===")
    cm = cohort_means(df)
    w(cm.to_string())
    w("")

    w("=== 2. Within-business Elite vs rookie gap (controlled) ===")
    gap_df = within_business_gap(df)
    n_biz = len(gap_df)
    overall = gap_df["gap"]
    w(f"businesses with reviews from BOTH cohorts: {n_biz:,}")
    w(f"mean gap (elite − rookie):   {overall.mean():+.3f} stars")
    w(f"median gap:                  {overall.median():+.3f}")
    w(f"businesses where elite rated higher: "
      f"{(overall > 0).mean() * 100:.1f}%")
    w(f"businesses where rookie rated higher: "
      f"{(overall < 0).mean() * 100:.1f}%")
    w("")
    w("by city × kind:")
    by_ck = (gap_df.groupby(["city", "kind"], observed=True)["gap"]
                  .agg(["count", "mean", "median"]).round(3))
    w(by_ck.to_string())
    w("")

    w("=== 3. Account-age effect (mean stars by reviewer tenure) ===")
    age = account_age_effect(df)
    w(age.to_string())
    w("")

    w("=== 4. Useful-vote amplification by star rating ===")
    amp = useful_vote_amplification(df)
    w(amp.to_string())
    ratio = (amp.loc[1, "mean_useful"] / amp.loc[5, "mean_useful"]) - 1
    w(f"\n1-star reviews receive ~{ratio * 100:.0f}% more useful votes "
      f"per review than 5-star reviews.")
    w("")

    w("=== 5. Review-volume concentration ===")
    top10, bot50, n_biz_total = review_concentration(df)
    w(f"top 10 % of businesses ({int(n_biz_total*0.10):,}) collect "
      f"{top10:.1f} % of all hospitality reviews")
    w(f"bottom 50 % collect only {bot50:.1f} %")
    w("")

    # save figures + text
    fig_elite_premium_heatmap(gap_df, out_dir / "fig_elite_premium_heatmap.png")
    fig_useful_vote_amplification(amp, out_dir / "fig_useful_vote_amplification.png")
    (out_dir / "reviewer_bias_results.txt").write_text("\n".join(lines))
    print(f"\nfigures + results written to {out_dir}")


if __name__ == "__main__":
    main()
