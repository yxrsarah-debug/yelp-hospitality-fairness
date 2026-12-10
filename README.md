# Who gets heard on Yelp? A fairness audit of 2.1M hospitality reviews

**Xirui (Sarah) Yu · April 2026**

An end-to-end data analysis of the public [Yelp Open Dataset](https://www.yelp.com/dataset): how reviewer cohorts, the "useful" vote, and neighborhood-level language shape the ratings of restaurants, hotels and spas in five US cities.

**Dataset after filtering:** 2,130,937 reviews · 739,309 reviewers · 17,526 businesses · 5 cities (Philadelphia, Tucson, Tampa, Nashville, New Orleans).

Every number below was re-derived through a second, independent code path. See [`output/VERIFICATION.md`](output/VERIFICATION.md).

![Elite premium heatmap](output/fig_elite_premium_heatmap.png)

---

## Approach

| Step | What I did | Code |
|---|---|---|
| 1. Data engineering | Stream-read the 4.1 GB compressed archive (5.3 GB review file) line by line without extracting it, keeping the ~5% of reviews tied to the chosen hospitality businesses. | [`scripts/stream_filter.py`](scripts/stream_filter.py) |
| 2. Supervised cohort analysis | Compared Elite reviewers with rookies (≤4 lifetime reviews) *on the same business*, which rules out "Elite users pick better places" as a confounder. Measured how the "useful" vote amplifies some ratings over others. | [`scripts/analysis_reviewer_bias.py`](scripts/analysis_reviewer_bias.py) |
| 3. Unsupervised segmentation | Built 21 reviewer-level features for 171,562 reviewers, compressed them with a 21→12→2→12→21 autoencoder (PyTorch, PCA fallback), and clustered the embedding with K-Means (k=5). | [`scripts/analysis_autoencoder_clusters.py`](scripts/analysis_autoencoder_clusters.py) |
| 4. Text mining | A six-category regex lexicon screen for bias-suggesting language (class-coded terms, race + person word, accent/language, religious dress, disability and body/age pejoratives), cut by city, business type and zip code. | [`scripts/analysis_language_bias.py`](scripts/analysis_language_bias.py) |

The full narrative, with charts, is in [`notebooks/fairness_analysis.ipynb`](notebooks/fairness_analysis.ipynb).

---

## Key findings

**1. Elite reviewers rate the same business +0.41 stars higher than rookies.** 63% of businesses follow this pattern; only 33% go the other way. The gap is largest for hotels (+0.56 to +0.98 stars, with Tampa hotels the highest) and smallest for spas.

**2. The "useful" vote has a negativity bias.** 1-star reviews get 39% more useful votes than 5-star reviews (1.20 vs 0.87 per review), and 48% of 1-star reviews get any useful vote vs 37% of 5-star reviews. Because the platform surfaces "most useful" reviews first, complaints are over-represented at the top of the page.

![Useful-vote amplification](output/fig_useful_vote_amplification.png)

**3. Clustering finds a hidden "harsh, low-engagement" segment the cohort split misses.** 14% of reviewers (cluster C4, n=23,949) give 1-star ratings 4× more often than baseline (44% vs 11%), yet have almost no social capital: 0.37 fans, 37 friends, never Elite, accounts about 8 years old. A simple Elite-vs-rookie split would have folded them into "rookie" and missed them.

![Autoencoder cluster profile](output/fig_ae_cluster_profile.png)

**4. Bias-suggesting language is concentrated in lower-income neighborhoods.** 0.36% of reviews (7,680) match the lexicon. Philadelphia zip 19140 reaches 44 flagged reviews per 1,000, 10× the Philadelphia average and 12× the five-city average. The next-highest zips are also lower-income, majority-minority neighborhoods in Philadelphia, New Orleans and Nashville.

![Top zips](output/fig_lang_top_zips.png)

**5. Hotels are flagged 2–3× more often than restaurants and spas in every city** (e.g. Tampa hotels 10.2 per 1,000, Nashville 8.0), plausibly because of more language friction in tourist–staff interactions.

---

## What this means for anyone building on review data

- **Star averages are not ground truth.** They depend on who shows up, who gets upvoted and how the neighborhood is described, which can penalize businesses in lower-income areas.
- **Don't train "is this place sketchy?" classifiers on raw review text.** They will learn the geographic bias above.
- **A lexicon screen is an exploration tool, not a moderation tool.** A spot-check found a 30–50% false-positive rate (idioms, self-deprecation, cuisine references). Because false positives are spread evenly, *relative* differences across cities, zips and business types hold up; absolute counts don't.

**Next steps I'd take:** replace the lexicon with a contextual classifier fine-tuned on a labeled sample; fit a hierarchical model to separate reviewer, business and neighborhood effects on ratings; extend to more cities.

---

## Reproduce

```bash
pip install -r requirements.txt

# 1. Download the Yelp Open Dataset (yelp_dataset.tar) from https://www.yelp.com/dataset
python3 scripts/stream_filter.py --tar /path/to/yelp_dataset.tar --out data

# 2. Run the three analyses (outputs go to output/)
python3 scripts/analysis_reviewer_bias.py
python3 scripts/analysis_autoencoder_clusters.py
python3 scripts/analysis_language_bias.py
```

The raw data and review text are not included in this repo, as required by the Yelp dataset terms. `output/` holds only aggregate tables and figures.

**Stack:** Python, pandas, NumPy, PyTorch, scikit-learn, matplotlib, Jupyter.
