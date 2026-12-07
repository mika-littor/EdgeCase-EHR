"""Build and query the frozen SNOMED CT and ICD-10-CM lexical index."""

from __future__ import annotations

import csv
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Iterable, Iterator

SCHEMA_VERSION = "2"
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
ICD_LINE_RE = re.compile(r"^([A-Za-z0-9]+)\s+(.+?)\s*$")
VALID_ICD_CODE_RE = re.compile(r"^[A-Z][0-9A-Z]{2}(?:\.[0-9A-Z]{1,4})?$")
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "the",
        "of",
        "with",
        "to",
        "for",
        "in",
        "on",
        "at",
        "by",
        "or",
        "as",
        "from",
        "into",
    }
)
UNCONDITIONAL_RULES = frozenset({"TRUE", "OTHERWISE TRUE"})


# ---------------------------------------------------------------------------
# Database build
# ---------------------------------------------------------------------------


def _connect(path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        uri = path.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
    else:
        connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _chunks(items: Iterable[tuple], size: int = 20_000) -> Iterator[list[tuple]]:
    batch: list[tuple] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript("""
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        ) WITHOUT ROWID;

        CREATE TABLE concepts (
            concept_id TEXT PRIMARY KEY,
            preferred_term TEXT NOT NULL
        ) WITHOUT ROWID;

        CREATE TABLE icd_terms (
            code TEXT PRIMARY KEY,
            term TEXT NOT NULL
        ) WITHOUT ROWID;

        CREATE TABLE map_rules (
            id TEXT PRIMARY KEY,
            concept_id TEXT NOT NULL REFERENCES concepts(concept_id),
            map_group INTEGER NOT NULL,
            priority INTEGER NOT NULL,
            map_rule TEXT NOT NULL,
            map_target TEXT NOT NULL,
            map_target_name TEXT NOT NULL,
            is_unconditional INTEGER NOT NULL CHECK(is_unconditional IN (0, 1))
        ) WITHOUT ROWID;

        CREATE TABLE search_terms (
            id INTEGER PRIMARY KEY,
            source TEXT NOT NULL CHECK(source IN ('snomed', 'icd')),
            concept_id TEXT REFERENCES concepts(concept_id),
            code TEXT,
            preferred_term TEXT NOT NULL,
            term TEXT NOT NULL,
            CHECK(
                (source = 'snomed' AND concept_id IS NOT NULL AND code IS NULL)
                OR (source = 'icd' AND concept_id IS NULL AND code IS NOT NULL)
            )
        );
        """)


def _create_search_indexes(connection: sqlite3.Connection) -> None:
    connection.executescript("""
        CREATE INDEX map_rules_concept
            ON map_rules(concept_id, is_unconditional DESC, map_group, priority);

        CREATE VIRTUAL TABLE search_terms_fts USING fts5(
            term,
            content='search_terms',
            content_rowid='id',
            tokenize='unicode61 remove_diacritics 2'
        );
        INSERT INTO search_terms_fts(search_terms_fts) VALUES ('rebuild');
        """)


def _normalize_icd_code(raw_code: str) -> str:
    code = raw_code.strip().upper().replace(".", "")
    return code if len(code) <= 3 else f"{code[:3]}.{code[3:]}"


def _parse_icd_line(line: str) -> tuple[str, str] | None:
    match = ICD_LINE_RE.match(line)
    if not match:
        return None
    raw_code, term = match.groups()
    term = term.strip()
    if not term:
        return None
    return _normalize_icd_code(raw_code), term


def _require_files(*paths: Path) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing source file(s):\n" + "\n".join(missing))


def build_index(
    database: Path,
    descriptions_file: Path,
    map_file: Path,
    icd_codes_file: Path,
    *,
    force: bool = False,
) -> dict[str, int | float]:
    """Atomically build the standalone simplified search database."""
    _require_files(descriptions_file, map_file, icd_codes_file)
    if database.exists() and not force:
        raise FileExistsError(
            f"Database already exists: {database}. Use --force to replace it."
        )

    database.parent.mkdir(parents=True, exist_ok=True)
    building = database.with_name(database.name + ".building")
    if building.exists():
        building.unlink()

    csv.field_size_limit(min(sys.maxsize, 2_147_483_647))
    started = time.monotonic()
    counts: dict[str, int | float] = {
        "concepts": 0,
        "descriptions": 0,
        "icd_terms": 0,
        "search_terms": 0,
        "map_rules": 0,
    }
    connection = _connect(building)

    try:
        connection.executescript(
            "PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA temp_store=MEMORY;"
        )
        _create_schema(connection)
        # This build-only table deduplicates SNOMED terms without persisting a
        # second copy of every description in the finished database.
        connection.execute("""
            CREATE TEMP TABLE build_descriptions (
                concept_id TEXT NOT NULL,
                term TEXT NOT NULL,
                PRIMARY KEY (concept_id, term)
            ) WITHOUT ROWID
            """)

        preferred_terms: dict[str, str] = {}
        rule_rows: list[tuple] = []
        with map_file.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                target = row.get("mapTarget", "").strip().upper()
                if row.get("active") != "1" or not target or target == "NC":
                    continue
                target = _normalize_icd_code(target)
                # A target such as T79.A29? requires missing encounter information.
                # It is not a valid billable candidate without patient context.
                if not VALID_ICD_CODE_RE.fullmatch(target):
                    continue
                concept_id = row["referencedComponentId"]
                preferred_terms.setdefault(
                    concept_id, row["referencedComponentName"].strip()
                )
                map_rule = row.get("mapRule", "").strip()
                rule_rows.append(
                    (
                        row["id"],
                        concept_id,
                        int(row["mapGroup"]),
                        int(row["mapPriority"]),
                        map_rule,
                        target,
                        row.get("mapTargetName", "").strip(),
                        int(map_rule.upper() in UNCONDITIONAL_RULES),
                    )
                )

        connection.executemany(
            "INSERT INTO concepts(concept_id, preferred_term) VALUES (?, ?)",
            preferred_terms.items(),
        )
        connection.executemany(
            """
            INSERT INTO map_rules(
                id, concept_id, map_group, priority, map_rule, map_target,
                map_target_name, is_unconditional
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rule_rows,
        )
        counts["concepts"] = len(preferred_terms)
        counts["map_rules"] = len(rule_rows)

        mapped_ids = set(preferred_terms)
        with descriptions_file.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")

            def description_rows() -> Iterator[tuple]:
                for row in reader:
                    term = row.get("term", "").strip()
                    if (
                        row.get("active") == "1"
                        and row.get("conceptId") in mapped_ids
                        and term
                    ):
                        yield row["conceptId"], term

            for batch in _chunks(description_rows()):
                before = connection.total_changes
                connection.executemany(
                    "INSERT OR IGNORE INTO build_descriptions(concept_id, term) VALUES (?, ?)",
                    batch,
                )
                counts["descriptions"] += connection.total_changes - before

        with icd_codes_file.open("r", encoding="utf-8-sig", newline="") as handle:

            def icd_rows() -> Iterator[tuple]:
                for raw_line in handle:
                    parsed = _parse_icd_line(raw_line)
                    if parsed:
                        yield parsed

            for batch in _chunks(icd_rows()):
                before = connection.total_changes
                connection.executemany(
                    "INSERT OR IGNORE INTO icd_terms(code, term) VALUES (?, ?)",
                    batch,
                )
                counts["icd_terms"] += connection.total_changes - before

        connection.execute("""
            INSERT INTO search_terms(source, concept_id, code, preferred_term, term)
            SELECT 'snomed', d.concept_id, NULL, c.preferred_term, d.term
            FROM build_descriptions AS d
            JOIN concepts AS c ON c.concept_id = d.concept_id
            """)
        connection.execute("""
            INSERT INTO search_terms(source, concept_id, code, preferred_term, term)
            SELECT 'icd', NULL, code, term, term FROM icd_terms
            """)
        counts["search_terms"] = connection.execute(
            "SELECT COUNT(*) FROM search_terms"
        ).fetchone()[0]

        connection.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            (("schema_version", SCHEMA_VERSION),),
        )
        _create_search_indexes(connection)
        connection.commit()
        connection.execute("ANALYZE")
        connection.execute("PRAGMA optimize")
        connection.close()
        os.replace(building, database)
    except BaseException:
        connection.close()
        if building.exists():
            building.unlink()
        raise

    counts["seconds"] = round(time.monotonic() - started, 2)
    return counts


# ---------------------------------------------------------------------------
# Text search and SNOMED-to-ICD expansion
# ---------------------------------------------------------------------------


def _query_tokens(text: str) -> list[str]:
    tokens = WORD_RE.findall(text.casefold())
    content_tokens = [token for token in tokens if token not in STOPWORDS]
    return content_tokens or tokens


def _fts_query(text: str, operator: str) -> str:
    tokens = _query_tokens(text)
    if not tokens:
        raise ValueError("Query must contain at least one letter or number")
    quoted = [f'"{token.replace(chr(34), chr(34) * 2)}"*' for token in tokens]
    return f" {operator} ".join(quoted)


def _match_sort_key(
    query_tokens: set[str], normalized_query: str, matched_term: str, bm25_score: float
) -> tuple:
    term_tokens = WORD_RE.findall(matched_term.casefold())
    normalized_term = " ".join(term_tokens)
    exact_penalty = int(normalized_term != normalized_query)
    covered = sum(
        1
        for query_token in query_tokens
        if any(term_token.startswith(query_token) for term_token in term_tokens)
    )
    return exact_penalty, -covered, float(bm25_score), len(normalized_term)


def _validate_database(connection: sqlite3.Connection) -> None:
    row = connection.execute(
        "SELECT value FROM metadata WHERE key = 'schema_version'"
    ).fetchone()
    if row is None or row["value"] != SCHEMA_VERSION:
        raise ValueError("Database is absent or outdated; run the build command first")


def _fetch_text_matches(
    connection: sqlite3.Connection, query: str, limit: int
) -> list[dict[str, object]]:
    query_tokens = set(_query_tokens(query))
    normalized_query = " ".join(WORD_RE.findall(query.casefold()))
    pool_size = max(500, limit * 100)

    def fetch(operator: str) -> list[sqlite3.Row]:
        return connection.execute(
            """
            SELECT
                t.source,
                t.concept_id,
                t.code,
                t.preferred_term,
                t.term AS matched_term,
                bm25(search_terms_fts) AS text_score
            FROM search_terms_fts
            JOIN search_terms AS t ON t.id = search_terms_fts.rowid
            WHERE search_terms_fts MATCH ?
            ORDER BY text_score
            LIMIT ?
            """,
            (_fts_query(query, operator), pool_size),
        ).fetchall()

    fetched: list[tuple[sqlite3.Row, str, int]] = [
        (row, "all_tokens", 0) for row in fetch("AND")
    ]
    if len(query_tokens) > 1:
        fetched.extend((row, "any_token", 1) for row in fetch("OR"))

    matches: list[dict[str, object]] = []
    seen: set[tuple[object, ...]] = set()
    for row, match_mode, mode_penalty in fetched:
        identity = (row["source"], row["concept_id"], row["code"], row["matched_term"])
        if identity in seen:
            continue
        seen.add(identity)
        score = float(row["text_score"])
        matches.append(
            {
                "source": row["source"],
                "concept_id": row["concept_id"],
                "code": row["code"],
                "preferred_term": row["preferred_term"],
                "matched_term": row["matched_term"],
                "text_score": round(score, 6),
                "match_mode": match_mode,
                "_sort_key": (
                    mode_penalty,
                    *_match_sort_key(
                        query_tokens, normalized_query, row["matched_term"], score
                    ),
                ),
            }
        )
    return matches


def _mapped_codes(connection: sqlite3.Connection, concept_id: str) -> list[sqlite3.Row]:
    """Return suitable map targets without evaluating patient-dependent predicates.

    Selection is performed independently for each map group. Within a group,
    unconditional and OTHERWISE mappings are preferred. Conditional mappings are
    returned only when that group has no unconditional mapping, and are marked as
    conditional in the search result.
    """
    rows = connection.execute(
        """
        SELECT DISTINCT
            r.map_target,
            COALESCE(i.term, NULLIF(r.map_target_name, ''), r.map_target) AS icd_description,
            r.is_unconditional,
            r.map_group,
            r.priority,
            r.map_rule
        FROM map_rules AS r
        LEFT JOIN icd_terms AS i ON i.code = r.map_target
        WHERE r.concept_id = ?
        ORDER BY r.is_unconditional DESC, r.map_group, r.priority, r.map_target
        """,
        (concept_id,),
    ).fetchall()
    by_group: dict[int, list[sqlite3.Row]] = {}
    for row in rows:
        by_group.setdefault(int(row["map_group"]), []).append(row)

    selected: list[sqlite3.Row] = []
    for group_rows in by_group.values():
        unconditional = [row for row in group_rows if row["is_unconditional"]]
        selected.extend(unconditional if unconditional else group_rows)
    return selected


def _provenance_identity(item: dict[str, object]) -> tuple[object, ...]:
    """Identify one distinct route by which an ICD candidate was produced."""
    return item.get("source"), item.get("concept_id"), item.get("map_group")


def _merge_provenance(
    preferred: dict[str, object], additional: dict[str, object]
) -> None:
    """Merge audit paths while retaining one best path per source/concept/group."""
    merged: dict[tuple[object, ...], dict[str, object]] = {}
    for item in [*preferred["provenance"], *additional["provenance"]]:
        merged.setdefault(_provenance_identity(item), item)
    preferred["provenance"] = list(merged.values())


def search_candidates(
    database: Path, query: str, limit: int = 10
) -> list[dict[str, object]]:
    """Return ranked, unique ICD-10-CM candidates for a free-text phrase."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    connection = _connect(database, readonly=True)
    try:
        _validate_database(connection)
        candidates: list[dict[str, object]] = []

        for match in _fetch_text_matches(connection, query, limit):
            if match["source"] == "icd":
                candidate = dict(match)
                candidate["icd_description"] = match["preferred_term"]
                candidate["mapping_is_conditional"] = False
                candidate["map_group"] = None
                candidate["map_priority"] = None
                candidate["provenance"] = [
                    {
                        "source": "icd",
                        "concept_id": None,
                        "map_group": None,
                        "matched_term": match["matched_term"],
                    }
                ]
                candidate["_candidate_key"] = (*match["_sort_key"], 0)
                candidates.append(candidate)
                continue

            concept_id = str(match["concept_id"])
            for mapped in _mapped_codes(connection, concept_id):
                candidate = dict(match)
                candidate["code"] = mapped["map_target"]
                candidate["icd_description"] = mapped["icd_description"]
                candidate["mapping_is_conditional"] = not bool(
                    mapped["is_unconditional"]
                )
                candidate["map_rule"] = mapped["map_rule"]
                candidate["map_group"] = int(mapped["map_group"])
                candidate["map_priority"] = int(mapped["priority"])
                candidate["provenance"] = [
                    {
                        "source": "snomed",
                        "concept_id": concept_id,
                        "preferred_term": match["preferred_term"],
                        "matched_term": match["matched_term"],
                        "map_group": int(mapped["map_group"]),
                        "map_priority": int(mapped["priority"]),
                        "map_rule": mapped["map_rule"],
                        "mapping_is_conditional": not bool(mapped["is_unconditional"]),
                    }
                ]
                conditional_penalty = int(not bool(mapped["is_unconditional"]))
                candidate["_candidate_key"] = (*match["_sort_key"], conditional_penalty)
                candidates.append(candidate)

        best_by_code: dict[str, dict[str, object]] = {}
        for candidate in candidates:
            code = str(candidate["code"])
            previous = best_by_code.get(code)
            if previous is None:
                best_by_code[code] = candidate
            elif candidate["_candidate_key"] < previous["_candidate_key"]:
                _merge_provenance(candidate, previous)
                best_by_code[code] = candidate
            else:
                _merge_provenance(previous, candidate)

        ranked = sorted(best_by_code.values(), key=lambda item: item["_candidate_key"])[
            :limit
        ]
        for rank, candidate in enumerate(ranked, start=1):
            candidate.pop("_sort_key", None)
            candidate.pop("_candidate_key", None)
            candidate.pop("text_score", None)
            candidate.pop("match_mode", None)
            candidate["rank"] = rank
        return ranked
    finally:
        connection.close()


# ---------------------------------------------------------------------------
# Main execution router
# ---------------------------------------------------------------------------
