"""
stream_filter.py
================
Stream-extract the Yelp Open Dataset down to a manageable size for fairness analysis.

What this script does, in plain English:
  1. Opens `yelp_dataset.tar` (which is actually a gzipped tar — that's a Yelp quirk).
  2. Reads the BUSINESS file (~113 MB uncompressed) and keeps only restaurants,
     hotels, and spas in your chosen cities. Writes the filtered list to disk.
  3. STREAMS the REVIEW file (~5.3 GB uncompressed) line by line — never extracts
     it whole — and keeps only the reviews tied to those businesses. Writes them
     to a much smaller `reviews_filtered.jsonl` (~hundreds of MB).
  4. STREAMS the USER file and keeps only users who wrote at least one of those
     reviews. Saved as `users_filtered.jsonl`.

Run it once and you'll have a tidy ~few-hundred-MB dataset to do the analysis on.

USAGE
-----
    python3 stream_filter.py \
        --tar  "/path/to/Yelp JSON/yelp_dataset.tar" \
        --out  "/path/to/output/data" \
        --cities "Philadelphia,Tucson,Tampa,Nashville,New Orleans"

If you don't pass --cities the script defaults to the five above.

WHY STREAM?
-----------
The review file is 5.3 GB. Loading it into memory or extracting it to disk
wastes time and space. Reading it as a stream means we only ever hold one
review in memory at a time, and we throw away the ~95 % we don't care about
without ever storing them. The whole job runs in 5–15 minutes on a laptop.
"""

from __future__ import annotations
import argparse
import json
import os
import pickle
import sys
import tarfile
import time
from pathlib import Path


# ------------------------------ classification ------------------------------ #
# A Yelp business has a comma-separated `categories` string. We classify it as
# one of {restaurant, hotel, spa} based on which category tags it carries.
# Order matters: a hotel that also tags itself "Restaurants" should be a hotel.

def classify(categories: str) -> str | None:
    if not categories:
        return None
    cats = {c.strip() for c in categories.split(",")}
    if cats & {"Hotels", "Resorts", "Bed & Breakfast"}:
        return "hotel"
    if cats & {"Day Spas", "Spas"}:
        return "spa"
    if "Restaurants" in cats:
        return "restaurant"
    return None


# ---------------------------- helper: line stream --------------------------- #
def stream_lines(fileobj, chunk_size=4 * 1024 * 1024):
    """Yield decoded JSON lines from a binary file object, one at a time.

    We read in 4 MB chunks instead of letting Python buffer line-by-line because
    the tarfile stream pays a per-call overhead.
    """
    buf = b""
    while True:
        chunk = fileobj.read(chunk_size)
        if not chunk:
            break
        buf += chunk
        # split on newlines but keep the trailing partial line
        lines = buf.split(b"\n")
        buf = lines[-1]
        for line in lines[:-1]:
            if line:
                yield line
    if buf:
        yield buf


# --------------------------------- main ------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tar", required=True, help="Path to yelp_dataset.tar")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument(
        "--cities",
        default="Philadelphia,Tucson,Tampa,Nashville,New Orleans",
        help="Comma-separated city names (case sensitive, match Yelp's spelling)",
    )
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target_cities = {c.strip() for c in args.cities.split(",")}
    print(f"target cities: {sorted(target_cities)}")

    # --- pass 1: businesses --------------------------------------------------
    biz_meta: dict[str, dict] = {}
    t0 = time.time()
    with tarfile.open(args.tar, "r:gz") as tf:
        for m in tf:
            if m.name != "yelp_academic_dataset_business.json":
                continue
            f = tf.extractfile(m)
            for line in stream_lines(f):
                b = json.loads(line)
                if b.get("city") not in target_cities:
                    continue
                kind = classify(b.get("categories") or "")
                if kind is None:
                    continue
                biz_meta[b["business_id"]] = {
                    "name": b.get("name"),
                    "city": b.get("city"),
                    "state": b.get("state"),
                    "postal_code": b.get("postal_code"),
                    "lat": b.get("latitude"),
                    "lon": b.get("longitude"),
                    "stars": b.get("stars"),
                    "review_count": b.get("review_count"),
                    "is_open": b.get("is_open"),
                    "kind": kind,
                    "categories": b.get("categories") or "",
                    "price": (b.get("attributes") or {}).get(
                        "RestaurantsPriceRange2"
                    ),
                }
            break  # we only need the business member from this pass
    print(f"  -> kept {len(biz_meta):,} hospitality businesses "
          f"in {round(time.time()-t0, 1)}s")

    # save business metadata as both JSONL and a pickled set of IDs (for speed)
    with open(out / "businesses_filtered.jsonl", "w") as f:
        for bid, m in biz_meta.items():
            f.write(json.dumps({"business_id": bid, **m}) + "\n")
    biz_ids = set(biz_meta.keys())
    with open(out / "business_ids.pkl", "wb") as f:
        pickle.dump(biz_ids, f)

    # --- pass 2: reviews -----------------------------------------------------
    # The whole point of streaming. We never decompress the 5.3 GB review file
    # to disk -- we read it as a stream from inside the tar.gz.
    rev_path = out / "reviews_filtered.jsonl"
    user_ids: set[str] = set()
    n_total = n_kept = 0
    t0 = time.time()
    with tarfile.open(args.tar, "r:gz") as tf, open(rev_path, "w") as outrev:
        for m in tf:
            if m.name != "yelp_academic_dataset_review.json":
                continue
            f = tf.extractfile(m)
            for line in stream_lines(f):
                n_total += 1
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("business_id") in biz_ids:
                    outrev.write(json.dumps(r) + "\n")
                    user_ids.add(r["user_id"])
                    n_kept += 1
                if n_total % 500_000 == 0:
                    print(
                        f"  scanned {n_total:>10,}  kept {n_kept:>9,}  "
                        f"users {len(user_ids):>8,}  "
                        f"elapsed {round(time.time()-t0)}s"
                    )
            break
    print(f"  -> total reviews scanned: {n_total:,}")
    print(f"  -> hospitality reviews kept: {n_kept:,}")
    print(f"  -> unique reviewers: {len(user_ids):,}")
    print(f"  -> took {round(time.time()-t0)}s")

    with open(out / "user_ids.pkl", "wb") as f:
        pickle.dump(user_ids, f)

    # --- pass 3: users -------------------------------------------------------
    usr_path = out / "users_filtered.jsonl"
    n_total = n_kept = 0
    t0 = time.time()
    with tarfile.open(args.tar, "r:gz") as tf, open(usr_path, "w") as outusr:
        for m in tf:
            if m.name != "yelp_academic_dataset_user.json":
                continue
            f = tf.extractfile(m)
            for line in stream_lines(f):
                n_total += 1
                try:
                    u = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if u.get("user_id") in user_ids:
                    outusr.write(json.dumps(u) + "\n")
                    n_kept += 1
                if n_total % 500_000 == 0:
                    print(
                        f"  scanned {n_total:>10,}  kept {n_kept:>9,}  "
                        f"elapsed {round(time.time()-t0)}s"
                    )
            break
    print(f"  -> kept {n_kept:,} users in {round(time.time()-t0)}s")
    print("done.")


if __name__ == "__main__":
    main()
