#!/usr/bin/env python3
"""Fetch public-domain (CC0) Indian / Odisha / Kalighat painting images from The Met Collection API.

Hard rules enforced:
- Only keeps objects where `isPublicDomain` is strictly True.
- Rate-limited to <= 10 requests/second with exponential backoff retries.
- Records object ID, title, date, source URL, image URL, and CC0 licence in `data/SOURCES.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import requests

SEARCH_URL = "https://collectionapi.metmuseum.org/public/collection/v1.1/search"
OBJECT_URL = "https://collectionapi.metmuseum.org/public/collection/v1/objects/{object_id}"

DEFAULT_QUERIES = [
    "Pattachitra",
    "Odisha",
    "Puri",
    "Jagannath",
    "Kalighat",
    "Indian painting",
]

# Preferred queries get higher per-query caps because they are specifically Odisha/Bengal folk motifs.
SPECIFIC_QUERIES = {"Pattachitra", "Odisha", "Puri", "Jagannath", "Kalighat"}


class RateLimitedSession:
    """HTTP session enforcing <= max_rps requests per second with exponential backoff."""

    def __init__(self, max_rps: float = 8.0, max_retries: int = 4) -> None:
        self.min_interval = 1.0 / max_rps
        self.max_retries = max_retries
        self._last_req = 0.0
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "PattachitraNCA/0.1 (CC0 research dataset builder; respectful <=8 rps)",
                "Accept": "application/json",
            }
        )

    def get(self, url: str, params: dict[str, Any] | None = None, timeout: float = 30.0) -> requests.Response:
        for attempt in range(self.max_retries):
            elapsed = time.monotonic() - self._last_req
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_req = time.monotonic()
            try:
                resp = self.session.get(url, params=params, timeout=timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    wait = (2**attempt) * 1.0
                    print(f"  [retry {attempt + 1}/{self.max_retries}] HTTP {resp.status_code} for {url}, sleeping {wait:.1f}s")
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp
            except requests.RequestException as exc:
                if attempt == self.max_retries - 1:
                    raise
                wait = (2**attempt) * 1.0
                print(f"  [retry {attempt + 1}/{self.max_retries}] {exc}, sleeping {wait:.1f}s")
                time.sleep(wait)
        raise RuntimeError(f"Failed to GET {url} after {self.max_retries} retries")


def search_met(client: RateLimitedSession, query: str, max_ids: int = 120) -> list[int]:
    """Query Met API v1.1 Elastic-backed paginated search."""
    ids: list[int] = []
    offset = 0
    page_size = min(100, max_ids)
    while len(ids) < max_ids:
        resp = client.get(
            SEARCH_URL,
            params={"hasImages": "true", "q": query, "offset": offset, "limit": page_size},
        )
        data = resp.json()
        batch = data.get("objectIDs") or []
        if not batch:
            break
        ids.extend(batch)
        total = data.get("total") or 0
        offset += len(batch)
        if offset >= total:
            break
    return ids[:max_ids]


def fetch_object(client: RateLimitedSession, object_id: int) -> dict[str, Any] | None:
    try:
        resp = client.get(OBJECT_URL.format(object_id=object_id))
        return resp.json()
    except Exception as exc:
        print(f"  [warn] Skipping object {object_id}: {exc}")
        return None


def download_image(client: RateLimitedSession, image_url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 1024:
        return True
    try:
        resp = client.get(image_url, timeout=60.0)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(resp.content)
        return True
    except Exception as exc:
        print(f"  [warn] Failed to download {image_url}: {exc}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch CC0 artworks from The Met Collection API.")
    parser.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES)
    parser.add_argument("--max-per-query", type=int, default=20, help="Max public-domain images to keep per broad query")
    parser.add_argument("--max-specific", type=int, default=40, help="Max public-domain images to keep per specific query")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--sources-csv", type=Path, default=Path("data/SOURCES.csv"))
    parser.add_argument("--max-rps", type=float, default=8.0, help="Requests per second (must be <= 10)")
    args = parser.parse_args()

    if args.max_rps > 10.0:
        raise ValueError("max_rps must be <= 10.0 per Met API policy")

    client = RateLimitedSession(max_rps=args.max_rps)
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.sources_csv.parent.mkdir(parents=True, exist_ok=True)

    seen_ids: set[int] = set()
    rows: list[dict[str, Any]] = []

    for query in args.queries:
        cap = args.max_specific if query in SPECIFIC_QUERIES else args.max_per_query
        print(f"\nQuery: {query!r} (cap={cap})")
        obj_ids = search_met(client, query)
        print(f"  Found {len(obj_ids)} candidate IDs")

        kept_for_query = 0
        inspected = 0
        # Inspect up to 4x cap to find enough isPublicDomain==True painting/illustration objects
        max_inspect = min(len(obj_ids), cap * 4)

        for oid in obj_ids[:max_inspect]:
            if kept_for_query >= cap:
                break
            if oid in seen_ids:
                continue
            seen_ids.add(oid)
            inspected += 1

            meta = fetch_object(client, oid)
            if not meta:
                continue

            # Hard rule: ONLY keep objects where isPublicDomain is strictly True
            if meta.get("isPublicDomain") is not True:
                continue

            image_url = (meta.get("primaryImage") or "").strip()
            if not image_url:
                continue

            # Prefer paintings / drawings / folios / textiles over 3D stone sculptures when broad query
            obj_name = (meta.get("objectName") or "").lower()
            classification = (meta.get("classification") or "").lower()
            if query == "Indian painting" and not any(
                k in (obj_name + " " + classification)
                for k in ("painting", "folio", "drawing", "watercolor", "illustrated", "manuscript")
            ):
                continue

            ext = Path(image_url.split("?")[0]).suffix.lower() or ".jpg"
            if ext not in (".jpg", ".jpeg", ".png", ".webp"):
                ext = ".jpg"
            local_file = args.raw_dir / f"met_{oid}{ext}"

            if not download_image(client, image_url, local_file):
                continue

            rows.append(
                {
                    "object_id": oid,
                    "query": query,
                    "title": (meta.get("title") or "").replace("\n", " ").strip(),
                    "artist": (meta.get("artistDisplayName") or "").replace("\n", " ").strip(),
                    "date": (meta.get("objectDate") or "").replace("\n", " ").strip(),
                    "medium": (meta.get("medium") or "").replace("\n", " ").strip(),
                    "classification": (meta.get("classification") or "").strip(),
                    "culture": (meta.get("culture") or "").strip(),
                    "object_url": (meta.get("objectURL") or f"https://www.metmuseum.org/art/collection/search/{oid}").strip(),
                    "image_url": image_url,
                    "license": "CC0 1.0 Public Domain (The Met Open Access)",
                    "is_public_domain": True,
                    "local_file": local_file.as_posix(),
                    "target_name": "",
                }
            )
            kept_for_query += 1
            print(f"  [{kept_for_query}/{cap}] Saved met_{oid}: {rows[-1]['title'][:65]}")

        print(f"  Kept {kept_for_query} CC0 images (inspected {inspected})")

    # Write full raw metadata JSON for inspection alongside SOURCES.csv
    fieldnames = [
        "object_id",
        "query",
        "title",
        "artist",
        "date",
        "medium",
        "classification",
        "culture",
        "object_url",
        "image_url",
        "license",
        "is_public_domain",
        "local_file",
        "target_name",
    ]
    with args.sources_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_path = args.raw_dir / "met_fetch_summary.json"
    summary_path.write_text(json.dumps({"total_kept": len(rows), "queries": args.queries}, indent=2), encoding="utf-8")
    print(f"\nDone! Saved {len(rows)} CC0 artworks to {args.raw_dir} and wrote {args.sources_csv}")


if __name__ == "__main__":
    main()
