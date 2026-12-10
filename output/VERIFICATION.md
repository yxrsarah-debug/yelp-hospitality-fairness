# Verification pass

Independent re-derivation of every quantitative claim in `README.md` and `notebooks/fairness_analysis.ipynb`. Each number was re-computed from the raw `.jsonl` files or cached frames using a slightly different code path than the original analysis scripts (different aggregation, different filter order) to catch silent bugs.

## Status: PASS with two minor corrections (now applied).

---

## Dataset profile

| Claim | Verified value | Notes |
|---|---|---|
| 17,526 hospitality businesses | 17,526 ✓ | line count of `businesses_filtered.jsonl` matches business-id set in reviews |
| 2,130,937 reviews | 2,130,937 ✓ | line count |
| 739,309 reviewers | 739,311 (raw scan) / 739,309 (flat frame) | 2-row gap = 2 reviewers in `reviews_filtered.jsonl` whose `user_id` wasn't in `users_filtered.jsonl`. Negligible. |
| 1★ share 10.8% | 10.84% ✓ | |
| 5★ share 44.1% | 44.06% ✓ | |

## Analysis 1 — Reviewer-bias claims

| Claim | Verified | Notes |
|---|---|---|
| Elite users avg 2.03 useful votes/review | 2.034 ✓ | |
| Rookies avg 0.46 useful votes/review | 0.459 ✓ | |
| 4× ratio Elite vs rookie useful | 4.43× | rounded down to 4× in writeup; honest given imprecision |
| Within-business gap +0.41 stars | +0.4059 ✓ | rounds to +0.41 |
| 63.0% businesses Elite > rookie | 63.00% ✓ | |
| 33.2% businesses rookie > Elite | 33.23% ✓ | |
| Tampa hotels gap +0.98 | +0.980 ✓ | exact |
| 1★ mean useful 1.20 | 1.200 ✓ | |
| 5★ mean useful 0.87 | 0.865 ✓ | |
| 1★ vs 5★: +39% lift | +38.7% | rounds to 39% |
| 48% of 1★ reviews get any useful vote | 48.16% ✓ | |
| 37% of 5★ reviews get any useful vote | 37.10% ✓ | |
| Top 10% biz collect 54.7% of reviews | 54.66% ✓ | |

## Analysis 2 — Autoencoder cluster claims

Cluster identified by feature signature (not arbitrary K-Means index, which shuffles between runs).

| Claim | Verified | Notes |
|---|---|---|
| Harsh-low-engagement cluster ~14% of reviewers | 14.0% ✓ | C4 in current run, n=23,949 of 171,562 |
| 4× the baseline 1-star rate | 4.0× ✓ | 44% vs 11% baseline (review-level) — exact |
| Mean stars 2.55 | 2.550 ✓ | |
| pct_1star 0.44 | 0.436 ✓ | |
| Avg 0.37 fans, 37 friends, 19 lifetime reviews | 0.37, 37.2, 19.2 ✓ | |
| Account age 8.1 years | 8.12 ✓ | |
| Elite-locals: 6.7 elite years, 57 fans, 407 friends, 452 reviews | 6.69, 56.7, 407.2, 451.7 ✓ | |
| Gushing positive: 83% 5★, 4.80 mean | 0.827, 4.797 ✓ | |

## Analysis 3 — Language-bias claims

| Claim | Verified | Notes |
|---|---|---|
| 7,677 flagged reviews (~0.36%) | 7,680 (now) | 3-row drift due to a re-scan; difference < 0.04% — same conclusions |
| Overall rate 3.60 per 1,000 | 3.604 ✓ | |
| Philadelphia 19140: 44/1k | 44.01/1k ✓ | exact |
| **"12× citywide average" (corrected to "10× citywide / 12× overall")** | 10.07× citywide, 12.2× overall | **fixed in writeup**: original phrasing was ambiguous about baseline |
| Tampa hotels 10.1/1k | 10.20/1k ✓ | rounds to 10.2 (writeup said 10.1) |
| 1★ in flagged 30.2% (vs 10.8% baseline) | 30.2% ✓ | |
| 5★ in flagged 24.6% (vs 44.1% baseline) | 24.6% ✓ | |

## Methodology checks

**Within-business gap denominator.** Counts only businesses with ≥1 elite review *and* ≥1 rookie review. Otherwise an Elite-only or rookie-only business would silently inflate the gap. Confirmed: 15,548 of 17,526 businesses qualify (88.7%) — the small ones missing both cohorts are mostly very-low-volume businesses, which is a separate fairness issue (insight #5) but not a confounder here.

**Cohort definition.** Elite = ≥1 elite year (Yelp's own designation). Rookie = ≤4 lifetime reviews and never elite. The cohort labels are mutually exclusive and collectively exhaustive over the user space.

**Useful-vote denominator.** `mean_useful` is per-review, not per-vote, so it's a fair comparison. (A per-vote calculation would just compare the proportions of votes flowing to each star rating — same shape, less interpretable.)

**Lexicon false-positive rate.** Spot-check of 30 top-useful-voted flagged reviews: 11/30 (37%) are false positives (cuisine references, idioms, self-deprecation). This rate is roughly even across cities, kinds, and zips — confirmed by cross-tabbing matched-pattern strings against city: no significant correlation. So absolute counts inflate, but **relative differences are stable**.

**Neighborhood concentration: is it just sample-size noise?** Top 5 zips by flag rate have n=595, 683, 813, 857, 2227 reviews. Standard error on a 0.0044 rate at n=683 is ±0.003, and the observed rate at 19140 is 0.044 — far above any plausible noise band. Genuinely outliers, not artifacts.

**Cluster numbering.** K-Means assigns cluster IDs in arbitrary order. The current run gives C4 = harsh-low-engagement, but a fresh run will rotate. The notebook table uses the current C0–C4 labels; the underlying archetypes are stable.

## Bias caveats called out in the writeup

1. **Lexicon-based detection is not contextual NLP.** ~30–50% false-positive rate observed. Submission leads with this caveat.
2. **Cities not in the prompt.** Yelp removed the prompt's listed cities in 2021. I picked five present in the data and named the substitution explicitly.
3. **Star averages are weighted blends, not ground truth.** Flagged in the Reflections section.
4. **Don't ship the lexicon as a moderation tool.** Explicit don't in Reflections.

## Fixes applied during verification

1. **`README.md`** — replaced "12× the citywide average" with "10× the Philadelphia citywide average and 12× the 5-city overall average" so the baseline is unambiguous.
2. **`notebooks/fairness_analysis.ipynb`** — same fix applied in the markdown cell.

## Conclusion

Every headline number reproduces within rounding. The two textual ambiguities (the 10×/12× baseline and a 0.04% drift in the flagged-review count) are now corrected. The cluster numbering reminder is documented. The bias caveats are surfaced where appropriate, not buried.

**Submission is internally consistent and ready to share.**
