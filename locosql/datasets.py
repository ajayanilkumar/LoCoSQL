"""Loaders that map LoCoSQL and comparison datasets to one dialogue format.

Every loader returns ``list[Dialogue]``: one user utterance per turn, with the gold SQL for that turn
or ``None`` when the turn has no SQL (chitchat, clarification answers, unanswerable questions, ...).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .db import REPO_ROOT

EXT = REPO_ROOT / "data" / "external"
LOCO = REPO_ROOT / "data" / "locosql"


@dataclass
class Dialogue:
    id: str
    source: str
    db_id: str | None
    utterances: list[str]
    sqls: list[str | None]
    meta: dict = field(default_factory=dict)
    turn_meta: list[dict] = field(default_factory=list)  # per-turn labels when the dataset has them

    def __len__(self) -> int:
        return len(self.utterances)


def _jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------------------------------
def load_locosql(path: Path | str, source: str = "LoCoSQL") -> list[Dialogue]:
    out = []
    for c in _jsonl(Path(path)):
        turns = c["turns"]
        out.append(Dialogue(
            id=c["conversation_id"], source=source, db_id=c["db_id"],
            utterances=[t["user_query"] for t in turns],
            sqls=[None if t.get("is_chitchat") or not t.get("sql_query") else t["sql_query"] for t in turns],
            meta={k: c[k] for k in ("split", "generator", "plan", "db_source", "db_domain", "stats") if k in c},
            turn_meta=turns))
    return out


def load_cosql(split: str = "dev", full_dialogs: bool = False) -> list[Dialogue]:
    """``full_dialogs=False``: the official SQL-grounded state-tracking split (user turns that have SQL).
    ``full_dialogs=True``: every user turn of the WoZ dialogues (train+dev), SQL attached when the wizard
    answered it with SQL; other user turns (clarification answers, thanks) get ``None``."""
    if not full_dialogs:
        data = json.load(open(EXT / "cosql" / "sql_state_tracking" / f"cosql_{split}.json"))
        return [Dialogue(id=f"cosql_{split}_{i}", source="CoSQL", db_id=x["database_id"],
                         utterances=[u["utterance"] for u in x["interaction"]],
                         sqls=[u["query"] for u in x["interaction"]]) for i, x in enumerate(data)]
    data = json.load(open(EXT / "cosql" / "cosql_all_info_dialogs.json"))
    out = []
    for did, d in data.items():
        utts, sqls = [], []
        for t in d["turns"]:
            if t.get("isUser"):
                utts.append(t["text"])
                sqls.append(None)
            elif t.get("isSql") and utts and sqls[-1] is None:
                sqls[-1] = t.get("rawSql")
        if utts:
            out.append(Dialogue(id=f"cosql_full_{did}", source="CoSQL (full dialogs)", db_id=d["db_id"],
                                utterances=utts, sqls=sqls))
    return out


def load_sparc(split: str = "dev") -> list[Dialogue]:
    data = json.load(open(EXT / "sparc" / f"{split}.json"))
    return [Dialogue(id=f"sparc_{split}_{i}", source="SParC", db_id=x["db_id"],
                     utterances=x["interaction_utterance"], sqls=x["interaction_query"])
            for i, x in enumerate(data)]


def load_mmsql(split: str = "test") -> list[Dialogue]:
    data = json.load(open(EXT / "mmsql" / f"MMSQL_{split}.json"))
    out = []
    for x in data:
        utts, sqls, types = [], [], []
        turns = x["turns"]
        for i, t in enumerate(turns):
            if not t.get("isuser"):
                continue
            nxt = turns[i + 1] if i + 1 < len(turns) and not turns[i + 1].get("isuser") else {}
            q = (nxt.get("query") or "").strip()
            is_sql = t.get("type") == "answerable" and q.upper().startswith(("SELECT", "WITH"))
            utts.append(t["text"])
            sqls.append(q if is_sql else None)
            types.append(t.get("type"))
        out.append(Dialogue(id=f"mmsql_{split}_{x['id']}", source="MMSQL", db_id=x["db_name"], utterances=utts,
                            sqls=sqls, turn_meta=[{"type": t} for t in types]))
    return out


def load_lost_in_conversation() -> list[Dialogue]:
    """Sharded Spider instructions (Laban et al.): each shard is one user turn; SQL only for the full task."""
    data = json.load(open(EXT / "lost_in_conversation" / "data" / "sharded_instructions_600.json"))
    out = []
    for x in data:
        if x.get("task") != "database":
            continue
        shards = [s["shard"] if isinstance(s, dict) else s for s in x.get("shards", [])]
        out.append(Dialogue(id=x["task_id"], source="Lost-in-Conv. (SQL)", db_id=x.get("db_id"),
                            utterances=shards, sqls=[None] * (len(shards) - 1) + [x["reference_sql"]],
                            meta={"sharded": True}))
    return out


def load_bird_interact() -> list[Dialogue]:
    """BIRD-Interact-lite tasks: an ambiguous initial query + one follow-up (gold SQL is withheld)."""
    out = []
    for x in _jsonl(EXT / "bird_interact" / "bird_interact_lite.jsonl"):
        utts = [x.get("amb_user_query") or x["query"]]
        if x.get("follow_up"):
            utts.append(x["follow_up"]["query"])
        amb = x.get("user_query_ambiguity") or {}
        out.append(Dialogue(id=x["instance_id"], source="BIRD-Interact (lite)", db_id=x["selected_database"],
                            utterances=utts, sqls=[None] * len(utts),
                            meta={"n_ambiguities": len(amb.get("critical_ambiguity", [])) +
                                  len(amb.get("non_critical_ambiguity", [])), "dynamic": True}))
    return out


def load_locomo() -> list[Dialogue]:
    data = json.load(open(EXT / "locomo" / "data" / "locomo10.json"))
    out = []
    for i, x in enumerate(data):
        conv = x["conversation"]
        sessions = sorted((k for k in conv if k.startswith("session_") and not k.endswith("date_time")),
                          key=lambda k: int(k.split("_")[1]))
        utts = [t["text"] for s in sessions for t in conv[s]]
        out.append(Dialogue(id=f"locomo_{i}", source="LoCoMo", db_id=None, utterances=utts,
                            sqls=[None] * len(utts), meta={"sessions": len(sessions)}))
    return out


REGISTRY: dict[str, Callable[[], list[Dialogue]]] = {
    "locosql_v0": lambda: load_locosql(LOCO / "v0" / "LoCoSQL.jsonl", "LoCoSQL v0"),
    "locosql_v1": lambda: load_locosql(LOCO / "v1" / "locosql_v1.jsonl", "LoCoSQL v1"),
    "sparc_dev": lambda: load_sparc("dev"),
    "cosql_dev": lambda: load_cosql("dev"),
    "cosql_full": lambda: load_cosql(full_dialogs=True),
    "mmsql_test": lambda: load_mmsql("test"),
    "lic_sql": load_lost_in_conversation,
    "bird_interact_lite": load_bird_interact,
    "locomo": load_locomo,
}


def load(name: str) -> list[Dialogue]:
    """A registered dataset name, or the path of any generated LoCoSQL ``.jsonl`` file."""
    if name not in REGISTRY and name.endswith(".jsonl") and Path(name).exists():
        return load_locosql(name, f"LoCoSQL ({Path(name).stem})")
    if name not in REGISTRY:
        raise KeyError(f"unknown dataset {name}; choose from {sorted(REGISTRY)} or pass a .jsonl path")
    return REGISTRY[name]()
