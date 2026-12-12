"""
Natural-Language Time-Travel Query Parser & Hybrid SQLite + FAISS Filter
for DeepSearch AI.
"""

from __future__ import annotations

import calendar
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, List, Optional, Tuple

from dateparser.search import search_dates
import faiss
import numpy as np


@dataclass
class ParsedTimeTravelQuery:
    raw_query: str
    visual_query: str
    date_range: Optional[Tuple[float, float]]  # (start_epoch, end_epoch)
    matched_phrase: Optional[str] = None


@dataclass
class TimeTravelResult:
    faiss_id: int
    file_path: str
    created_at: float
    similarity: float


def _day_bounds(dt: datetime) -> Tuple[float, float]:
    start = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    end = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
    return start.timestamp(), end.timestamp()


def _clean_visual_query(raw: str, matched_phrase: str) -> str:
    """Remove the matched temporal phrase and dangling prepositions cleanly."""
    pattern = re.compile(
        rf"(?:\b(?:from|in|on|during|at|for|since|over|the)\b\s+)*{re.escape(matched_phrase)}",
        flags=re.IGNORECASE,
    )
    cleaned = pattern.sub(" ", raw, count=1)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.-?!")
    return cleaned


def parse_time_travel_query(
    query: str,
    now: Optional[datetime] = None,
) -> ParsedTimeTravelQuery:
    """
    Extract a temporal window (start_epoch, end_epoch) from a natural-language
    query and strip the time phrase to isolate the visual/semantic query.
    """
    ref = now or datetime.now()
    q = query.strip()
    if not q:
        return ParsedTimeTravelQuery(raw_query=query, visual_query="", date_range=None)

    rules: List[Tuple[str, Callable[[re.Match[str]], Tuple[float, float]]]] = [
        (r"\btoday\b", lambda _m: _day_bounds(ref)),
        (r"\byesterday\b", lambda _m: _day_bounds(ref - timedelta(days=1))),
        (
            r"\bthis week\b",
            lambda _m: (
                (ref - timedelta(days=ref.weekday())).replace(hour=0, minute=0, second=0, microsecond=0).timestamp(),
                ref.timestamp(),
            ),
        ),
        (
            r"\blast week\b",
            lambda _m: (
                (ref - timedelta(days=ref.weekday() + 7)).replace(hour=0, minute=0, second=0, microsecond=0).timestamp(),
                (ref - timedelta(days=ref.weekday() + 1)).replace(hour=23, minute=59, second=59, microsecond=999999).timestamp(),
            ),
        ),
        (
            r"\bthis month\b",
            lambda _m: (
                ref.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp(),
                ref.timestamp(),
            ),
        ),
        (
            r"\blast month\b",
            lambda _m: (
                (ref.replace(day=1) - timedelta(days=1)).replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp(),
                (ref.replace(day=1) - timedelta(days=1)).replace(hour=23, minute=59, second=59, microsecond=999999).timestamp(),
            ),
        ),
        (
            r"\b(?:past|last)\s+(\d+)\s+days?\b",
            lambda m: (
                (ref - timedelta(days=int(m.group(1)))).replace(hour=0, minute=0, second=0, microsecond=0).timestamp(),
                ref.timestamp(),
            ),
        ),
    ]

    for regex, resolver in rules:
        match = re.search(regex, q, flags=re.IGNORECASE)
        if match:
            phrase = match.group(0)
            bounds = resolver(match)
            visual = _clean_visual_query(q, phrase)
            return ParsedTimeTravelQuery(
                raw_query=query,
                visual_query=visual,
                date_range=bounds,
                matched_phrase=phrase,
            )

    month_names = "|".join(m for m in calendar.month_name[1:] if m)
    month_year_re = rf"\b({month_names})\s+(\d{{4}})\b"
    my_match = re.search(month_year_re, q, flags=re.IGNORECASE)
    if my_match:
        month_str, year_str = my_match.group(1), my_match.group(2)
        month_num = list(calendar.month_name).index(month_str.capitalize())
        year_num = int(year_str)
        last_day = calendar.monthrange(year_num, month_num)[1]
        start_dt = datetime(year_num, month_num, 1, 0, 0, 0)
        end_dt = datetime(year_num, month_num, last_day, 23, 59, 59, 999999)
        phrase = my_match.group(0)
        return ParsedTimeTravelQuery(
            raw_query=query,
            visual_query=_clean_visual_query(q, phrase),
            date_range=(start_dt.timestamp(), end_dt.timestamp()),
            matched_phrase=phrase,
        )

    found = search_dates(
        q,
        languages=["en"],
        settings={
            "RELATIVE_BASE": ref,
            "PREFER_DATES_FROM": "past",
        },
    )
    if found:
        phrase, parsed_dt = found[0]
        if len(phrase.strip()) >= 3:
            visual = _clean_visual_query(q, phrase)
            return ParsedTimeTravelQuery(
                raw_query=query,
                visual_query=visual,
                date_range=_day_bounds(parsed_dt),
                matched_phrase=phrase,
            )

    return ParsedTimeTravelQuery(raw_query=query, visual_query=q, date_range=None)


def time_travel_search(
    query: str,
    conn: sqlite3.Connection,
    faiss_index: faiss.Index,
    encode_text_fn: Callable[[str], np.ndarray],
    top_k: int = 12,
    oversample_factor: int = 10,
    now: Optional[datetime] = None,
) -> Tuple[List[TimeTravelResult], Optional[str]]:
    """
    Execute a hybrid SQLite + FAISS time-travel search.

    Expected SQLite schema:
        CREATE TABLE IF NOT EXISTS images (
            faiss_id INTEGER PRIMARY KEY,
            file_path TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_images_created_at ON images(created_at);
    """
    parsed = parse_time_travel_query(query, now=now)
    cursor = conn.cursor()

    if parsed.date_range is not None and not parsed.visual_query:
        start_ts, end_ts = parsed.date_range
        rows = cursor.execute(
            """
            SELECT faiss_id, file_path, created_at
            FROM images
            WHERE created_at BETWEEN ? AND ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (start_ts, end_ts, top_k),
        ).fetchall()
        if not rows:
            return [], f"No photos found for '{parsed.matched_phrase}'. Try widening the date range."
        return [
            TimeTravelResult(faiss_id=r[0], file_path=r[1], created_at=r[2], similarity=1.0)
            for r in rows
        ], None

    query_vec = encode_text_fn(parsed.visual_query or parsed.raw_query).astype("float32")
    if query_vec.ndim == 1:
        query_vec = query_vec.reshape(1, -1)

    if parsed.date_range is None:
        distances, indices = faiss_index.search(query_vec, top_k)
        valid_ids = [int(i) for i in indices[0] if i != -1]
        if not valid_ids:
            return [], "No matching photos found."
        placeholders = ",".join("?" for _ in valid_ids)
        meta = {
            row[0]: (row[1], row[2])
            for row in cursor.execute(
                f"SELECT faiss_id, file_path, created_at FROM images WHERE faiss_id IN ({placeholders})",
                valid_ids,
            ).fetchall()
        }
        results = [
            TimeTravelResult(faiss_id=idx, file_path=meta[idx][0], created_at=meta[idx][1], similarity=float(dist))
            for dist, idx in zip(distances[0], indices[0])
            if idx != -1 and idx in meta
        ]
        return results, None

    start_ts, end_ts = parsed.date_range
    candidate_rows = cursor.execute(
        "SELECT faiss_id, file_path, created_at FROM images WHERE created_at BETWEEN ? AND ?",
        (start_ts, end_ts),
    ).fetchall()

    if not candidate_rows:
        return (
            [],
            f"No photos found for '{parsed.matched_phrase}'. Try searching '{parsed.visual_query}' without the date filter.",
        )

    candidate_map = {row[0]: (row[1], row[2]) for row in candidate_rows}
    candidate_ids = np.array(list(candidate_map.keys()), dtype="int64")

    results: List[TimeTravelResult] = []
    try:
        selector = faiss.IDSelectorBatch(candidate_ids)
        params = faiss.SearchParameters(sel=selector)
        distances, indices = faiss_index.search(query_vec, top_k, params=params)
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and int(idx) in candidate_map:
                path, ts = candidate_map[int(idx)]
                results.append(TimeTravelResult(int(idx), path, ts, float(dist)))
    except Exception:
        fetch_k = min(faiss_index.ntotal, max(top_k * oversample_factor, 100))
        distances, indices = faiss_index.search(query_vec, fetch_k)
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and int(idx) in candidate_map:
                path, ts = candidate_map[int(idx)]
                results.append(TimeTravelResult(int(idx), path, ts, float(dist)))
                if len(results) >= top_k:
                    break

    if not results:
        return (
            [],
            f"Found {len(candidate_rows)} photos from '{parsed.matched_phrase}', "
            f"but none matched '{parsed.visual_query}' closely.",
        )
    return results, None


if __name__ == "__main__":
    fixed_now = datetime(2026, 12, 12, 13, 0, 0)

    p1 = parse_time_travel_query("receipts from last Tuesday", now=fixed_now)
    assert p1.visual_query == "receipts", p1
    assert p1.date_range is not None

    p2 = parse_time_travel_query("beach photos from May 2025", now=fixed_now)
    assert p2.visual_query == "beach photos", p2
    assert datetime.fromtimestamp(p2.date_range[0]).month == 5
    assert datetime.fromtimestamp(p2.date_range[0]).year == 2025

    p3 = parse_time_travel_query("screenshots from yesterday", now=fixed_now)
    assert p3.visual_query == "screenshots", p3
    assert datetime.fromtimestamp(p3.date_range[0]).day == 11

    p4 = parse_time_travel_query("golden retriever playing in park", now=fixed_now)
    assert p4.visual_query == "golden retriever playing in park"
    assert p4.date_range is None

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE images (faiss_id INTEGER PRIMARY KEY, file_path TEXT, created_at REAL)")
    conn.execute("CREATE INDEX idx_images_created_at ON images(created_at)")
    conn.executemany(
        "INSERT INTO images VALUES (?, ?, ?)",
        [
            (0, "/photos/receipt_tue.jpg", datetime(2026, 12, 8, 10, 0).timestamp()),
            (1, "/photos/beach_may25.jpg", datetime(2025, 5, 18, 14, 0).timestamp()),
        ],
    )

    dim = 4
    idx = faiss.IndexIDMap(faiss.IndexFlatIP(dim))
    vecs = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype="float32")
    idx.add_with_ids(vecs, np.array([0, 1], dtype="int64"))

    res, msg = time_travel_search(
        "beach photos from May 2025",
        conn=conn,
        faiss_index=idx,
        encode_text_fn=lambda _q: np.array([[0, 1, 0, 0]], dtype="float32"),
        now=fixed_now,
    )
    assert msg is None and len(res) == 1 and res[0].file_path == "/photos/beach_may25.jpg"
    print("All time-travel query tests passed!")
