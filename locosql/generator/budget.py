"""Spending guard: converts billed tokens to USD and stops generation before a cap is crossed."""

from __future__ import annotations

import threading
from dataclasses import dataclass

# USD per 1M tokens (input, output), standard tier, as listed on 2026-12-15. Prices change: check your
# provider's pricing page and override them in the run config (budget.price_per_mtok).
PRICES: dict[str, tuple[float, float]] = {
    "openai:gpt-5.5": (5.00, 30.00),
    "openai:gpt-5.4": (2.50, 15.00),
    "openai:gpt-5.4-mini": (0.75, 4.50),
    "openai:gpt-5.4-nano": (0.20, 1.25),
}


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Price:
    input: float
    output: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input + output_tokens * self.output) / 1e6


def price_for(model: str, override: dict | None = None) -> Price | None:
    if override:
        return Price(float(override["input"]), float(override["output"]))
    p = PRICES.get(model)
    return Price(*p) if p else None


class Budget:
    """Thread-safe running total. ``check()`` raises once the cap is reached; ``reserve(x)`` says whether a new
    conversation expected to cost ``x`` still fits."""

    def __init__(self, max_usd: float | None, price: Price | None):
        if max_usd is not None and price is None:
            raise ValueError("A spending cap needs a price: set budget.price_per_mtok in the config.")
        self.max_usd = max_usd
        self.price = price
        self.spent = 0.0
        self._lock = threading.Lock()

    def charge(self, input_tokens: int, output_tokens: int) -> float:
        c = self.price.cost(input_tokens, output_tokens) if self.price else 0.0
        with self._lock:
            self.spent += c
        return c

    def check(self) -> None:
        if self.max_usd is not None and self.spent >= self.max_usd:
            raise BudgetExceeded(f"spent ${self.spent:.2f} of ${self.max_usd:.2f}")

    def fits(self, expected_usd: float) -> bool:
        return self.max_usd is None or self.spent + expected_usd <= self.max_usd
