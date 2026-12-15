"""Database catalog: descriptions, embeddings and clusters of every database and table (one-time exercise).

Used by the generator to (1) pick the tables of a session's interleaved threads so that they are related
(similar entities, overlapping columns: realistic for one analyst, and harder for memory because similar
threads invite stale filters), and (2) inject business context (what the database is, what each table
holds, who the analyst is) into the prompts.

    python -m locosql.catalog build                      # offline: TF-IDF over table/column names
    python -m locosql.catalog describe --model openai:gpt-5.4-mini [--yes]   # LLM descriptions (paid, ~$0.5)
    python -m locosql.catalog embed --model openai:text-embedding-3-small    # embeddings of the descriptions
    python -m locosql.catalog show [--db world_1]

``build`` / ``embed`` write ``data/catalog/catalog.json`` (committed, small): per database its source,
domain, description, persona, cluster, table descriptions and the table-to-table similarity matrix.
Embedding vectors are cached under ``.cache/catalog`` (not committed).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from .db import DB_ROOTS, REPO_ROOT, Database, db_source, list_databases

CATALOG = REPO_ROOT / "data" / "catalog" / "catalog.json"
CACHE = REPO_ROOT / ".cache" / "catalog"


# --------------------------------------------------------------------------------------
# LLM descriptions (structured output)
# --------------------------------------------------------------------------------------
class TableDescription(BaseModel):
    name: str = Field(description="Table name exactly as in the schema.")
    description: str = Field(description="One sentence: what one row is and what the table is used for, in business "
                                         "terms.")


class DatabaseDescription(BaseModel):
    domain: str = Field(description="2-4 word business domain, e.g. 'hospital operations', 'music retail'.")
    description: str = Field(description="Two sentences: what organisation would have this data and what it "
                                         "records.")
    persona: str = Field(description="Who would explore this data and why, one sentence, e.g. 'An operations "
                                     "analyst at a regional hospital reviewing staffing and room usage.'")
    tables: list[TableDescription] = Field(description="One entry per table of the schema.")


DESCRIBE_PROMPT = """Describe this SQLite database for a catalog used to write realistic analyst conversations.
Infer the business setting from table names, columns and example values. Be concrete and brief.

{schema}"""


def _schema_brief(db: Database, values: int = 3) -> str:
    return db.schema_prompt(values_per_column=values)


# --------------------------------------------------------------------------------------
# Text and vectors
# --------------------------------------------------------------------------------------
def _split_ident(s: str) -> list[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    return [w for w in re.split(r"[^A-Za-z0-9]+", s.lower()) if w and not w.isdigit()]


def table_text(db: Database, table: str, desc: str = "") -> str:
    tb = db.tables[table]
    cols = " ".join(w for c in tb.columns for w in _split_ident(c.name))
    return f"{' '.join(_split_ident(table))} {desc} {cols}"


def _tfidf(docs: list[str]) -> np.ndarray:
    toks = [_split_ident(d) for d in docs]
    df = Counter(w for t in toks for w in set(t))
    vocab = {w: i for i, w in enumerate(sorted(df))}
    n = len(docs)
    m = np.zeros((n, len(vocab)), dtype=np.float32)
    for i, t in enumerate(toks):
        for w, c in Counter(t).items():
            m[i, vocab[w]] = (1 + math.log(c)) * math.log((1 + n) / (1 + df[w]))
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def _embed_openai(texts: list[str], model: str, base_url: str | None = None) -> np.ndarray:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=os.getenv("OPENAI_API_KEY"))
    out = []
    for i in range(0, len(texts), 256):
        r = client.embeddings.create(model=model, input=texts[i:i + 256])
        out += [d.embedding for d in r.data]
    m = np.asarray(out, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def embed(texts: list[str], spec: str) -> np.ndarray:
    """``tfidf`` (offline) or ``openai:<embedding-model>``; cached on disk by content."""
    import hashlib

    if spec == "tfidf":
        return _tfidf(texts)
    key = hashlib.sha256(json.dumps([spec, texts]).encode()).hexdigest()[:24]
    path = CACHE / f"{key}.npy"
    if path.exists():
        return np.load(path)
    provider, _, model = spec.partition(":")
    if provider != "openai":
        raise SystemExit("embeddings: use 'tfidf' or 'openai:<model>'")
    m = _embed_openai(texts, model)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, m)
    return m


def cluster(vectors: np.ndarray, threshold: float = 0.6) -> list[int]:
    """Average-linkage clustering on cosine distance; clusters merge below ``threshold``."""
    from scipy.cluster.hierarchy import fcluster, linkage

    if len(vectors) < 2:
        return [1] * len(vectors)
    z = linkage(vectors, method="average", metric="cosine")
    return [int(c) for c in fcluster(z, t=threshold, criterion="distance")]


# --------------------------------------------------------------------------------------
# Catalog file
# --------------------------------------------------------------------------------------
def all_databases() -> list[tuple[str, Path]]:
    seen, out = set(), []
    for root in DB_ROOTS:
        if Path(root).exists():
            for d in list_databases(root):
                if d not in seen:
                    seen.add(d)
                    out.append((d, Path(root)))
    return out


def load_catalog() -> dict:
    return json.loads(CATALOG.read_text()) if CATALOG.exists() else {}


def build(embedder: str = "tfidf", threshold: float = 0.6) -> dict:
    """(Re)compute vectors, clusters and table similarities; keeps any LLM descriptions already present.
    All tables of all databases are embedded together (one corpus), so TF-IDF weights are global."""
    cat = load_catalog()
    dbs = all_databases()
    texts, owner, db_texts, entries = [], [], [], {}
    for d, root in dbs:
        db = Database(d, root)
        e = cat.get(d, {})
        tdesc = e.get("table_descriptions", {})
        tables = sorted(db.tables)
        t_texts = [table_text(db, t, tdesc.get(t, "")) for t in tables]
        texts += t_texts
        owner += [d] * len(tables)
        entries[d] = {"source": db_source(root), "domain": e.get("domain", ""), "description": e.get("description", ""),
                      "persona": e.get("persona", ""), "table_descriptions": tdesc, "tables": tables}
        db_texts.append(f"{' '.join(_split_ident(d))} {e.get('domain', '')} {e.get('description', '')} "
                        + " ".join(t_texts))
    vec = embed(texts, embedder)
    owner_arr = np.asarray(owner)
    for d in entries:
        v = vec[owner_arr == d]
        entries[d]["table_similarity"] = (v @ v.T).round(3).tolist()
    labels = cluster(embed(db_texts, embedder), threshold)
    for (d, _), c in zip(dbs, labels):
        entries[d]["cluster"] = c
    out = {"_meta": {"embedder": embedder, "threshold": threshold}, **entries}
    CATALOG.parent.mkdir(parents=True, exist_ok=True)
    CATALOG.write_text(json.dumps(out, indent=0, ensure_ascii=False))
    table_similarity.cache_clear()
    entry.cache_clear()
    return out


@lru_cache(maxsize=None)
def entry(db_id: str) -> dict:
    return load_catalog().get(db_id, {})


@lru_cache(maxsize=None)
def table_similarity(db_id: str) -> dict[tuple[str, str], float]:
    """{(table_a, table_b): cosine similarity} for one database (empty if no catalog)."""
    e = entry(db_id)
    if not e:
        return {}
    t, m = e["tables"], e["table_similarity"]
    return {(a, b): m[i][j] for i, a in enumerate(t) for j, b in enumerate(t)}


def context_block(db_id: str, tables: list[str]) -> str:
    """Business context for prompts: what the database is, who the analyst is, what each table holds."""
    e = entry(db_id)
    if not e or not e.get("description"):
        return ""
    lines = [f"Domain: {e['domain']}. {e['description']}", f"The analyst: {e['persona']}"]
    lines += [f"- {t}: {e['table_descriptions'][t]}" for t in tables if t in e.get("table_descriptions", {})]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
def describe(model: str, yes: bool, only: list[str] | None = None) -> None:
    from .generator.budget import price_for
    from .llm import USAGE, get_llm
    from .render import count_tokens

    cat = load_catalog()
    todo = [(d, r) for d, r in all_databases() if (not only or d in only) and not cat.get(d, {}).get("description")]
    prompts = {d: DESCRIBE_PROMPT.format(schema=_schema_brief(Database(d, r))) for d, r in todo}
    tin = sum(count_tokens(p) for p in prompts.values())
    tout = 60 * sum(len(Database(d, r).tables) for d, r in todo) + 120 * len(todo)
    price = price_for(model)
    usd = f"~${price.cost(tin, tout):.2f}" if price else "(no price known)"
    print(f"{len(todo)} databases to describe with {model}: ~{tin / 1e3:.0f}k in / {tout / 1e3:.0f}k out tokens {usd}")
    if not yes:
        print("dry run: add --yes to call the API")
        return
    llm = get_llm(model)
    for d, _ in todo:
        r = llm.generate(prompts[d], schema=DatabaseDescription, temperature=0.2, cache_tag="catalog").parsed
        e = cat.setdefault(d, {})
        e.update(domain=r.domain, description=r.description, persona=r.persona,
                 table_descriptions={t.name: t.description for t in r.tables})
        CATALOG.parent.mkdir(parents=True, exist_ok=True)
        CATALOG.write_text(json.dumps(cat, indent=0, ensure_ascii=False))
        print(f"  {d}: {r.domain}", file=sys.stderr)
    print(json.dumps(USAGE.summary(), indent=1))
    print("now run `python -m locosql.catalog build` (or `embed`) to recompute clusters with the descriptions")


def show(db_id: str | None) -> None:
    cat = load_catalog()
    if db_id:
        e = cat[db_id]
        print(json.dumps({k: v for k, v in e.items() if k != "table_similarity"}, indent=1))
        t, m = e["tables"], np.asarray(e["table_similarity"])
        for i, a in enumerate(t):
            near = sorted(((m[i, j], b) for j, b in enumerate(t) if j != i), reverse=True)[:3]
            print(f"  {a:<28} ~ " + ", ".join(f"{b} ({s:.2f})" for s, b in near))
        return
    clusters: dict[int, list[str]] = {}
    for d, e in cat.items():
        if not d.startswith("_"):
            clusters.setdefault(e["cluster"], []).append(d)
    for c, ds in sorted(clusters.items(), key=lambda x: -len(x[1])):
        print(f"cluster {c:>3} ({len(ds)}): {', '.join(sorted(ds))}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--threshold", type=float, default=0.6)
    e = sub.add_parser("embed")
    e.add_argument("--model", default="openai:text-embedding-3-small")
    e.add_argument("--threshold", type=float, default=0.5)
    d = sub.add_parser("describe")
    d.add_argument("--model", default="openai:gpt-5.4-mini")
    d.add_argument("--yes", action="store_true")
    d.add_argument("--dbs", nargs="*", default=None)
    s = sub.add_parser("show")
    s.add_argument("--db", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build("tfidf", a.threshold)
        show(None)
    elif a.cmd == "embed":
        build(a.model, a.threshold)
        show(None)
    elif a.cmd == "describe":
        describe(a.model, a.yes, a.dbs)
    else:
        show(a.db)


if __name__ == "__main__":
    main()
