"""One text format for conversations with tool outputs, shared by the generator, the dataset statistics and
the evaluation harness, plus token counting.

A SQL turn renders as::

    [12] USER: which of those are in Asia?
         SQL: SELECT ...
         RESULT (37 rows): Name | Population
           1. Mumbai (Bombay) | 10500000
           ...
           ... (17 more rows)
"""

from __future__ import annotations

from typing import Any

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("o200k_base")

    def count_tokens(text: str) -> int:
        return len(_ENC.encode(text, disallowed_special=())) if text else 0
except Exception:  # noqa: BLE001 - tiktoken is optional
    def count_tokens(text: str) -> int:
        return len(text) // 4 if text else 0


def render_result(columns: list[str], rows: list[list[Any]], num_rows: int, max_rows: int | None = None,
                  max_cell: int = 60, indent: str = "      ") -> str:
    shown = rows if max_rows is None else rows[:max_rows]

    def cell(v: Any) -> str:
        s = "NULL" if v is None else " ".join(str(v).split()).replace("|", "/")
        return s if len(s) <= max_cell else s[:max_cell - 3] + "..."

    lines = [f"RESULT ({num_rows} row{'s' if num_rows != 1 else ''}): " + " | ".join(columns)]
    lines += [f"{indent}{i + 1}. " + " | ".join(cell(v) for v in r) for i, r in enumerate(shown)]
    if num_rows > len(shown):
        lines.append(f"{indent}... ({num_rows - len(shown)} more rows)")
    return "\n".join(lines)


def render_turn(index: int, utterance: str, sql: str | None, result: dict | None = None,
                max_rows: int | None = None, label: str = "") -> str:
    """``result``: {columns, rows, num_rows} (the dataset's ``turn.result``) or None."""
    out = [f"[{index}]{(' ' + label) if label else ''} USER: {utterance}"]
    if sql:
        out.append(f"    SQL: {sql}")
    if result:
        out.append("    " + render_result(result["columns"], result["rows"], result["num_rows"], max_rows))
    return "\n".join(out)


def render_conversation(turns: list[dict], upto: int | None = None, with_results: bool = True,
                        max_rows: int | None = None) -> str:
    """Dataset turns (``user_query``, ``sql_query``, ``result``) before index ``upto``."""
    sel = turns if upto is None else turns[:upto]
    return "\n".join(render_turn(t["turn_index"], t["user_query"], t.get("sql_query"),
                                 t.get("result") if with_results else None, max_rows) for t in sel)
