"""Command timeout defaults and the active AWL task's time budget."""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass
class CommandTimeoutBudget:
    default_timeout: int | None
    max_time: int | None
    started_at: float = field(default_factory=time.monotonic)
    excluded_seconds: float = 0.0

    def remaining(self) -> float | None:
        if self.max_time is None:
            return None
        return max(0.0, self.max_time - (time.monotonic() - self.started_at - self.excluded_seconds))

    def exclude_elapsed(self, seconds: float) -> None:
        self.excluded_seconds += seconds


_ACTIVE_BUDGET: ContextVar[CommandTimeoutBudget | None] = ContextVar("command_timeout_budget", default=None)


def current_command_timeout_budget() -> CommandTimeoutBudget | None:
    return _ACTIVE_BUDGET.get()


@contextmanager
def command_timeout_budget(default_timeout: int | None, max_time: int | None) -> Iterator[CommandTimeoutBudget]:
    budget = CommandTimeoutBudget(default_timeout, max_time)
    token = _ACTIVE_BUDGET.set(budget)
    try:
        yield budget
    finally:
        _ACTIVE_BUDGET.reset(token)
