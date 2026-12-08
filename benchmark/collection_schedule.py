"""Bounded collection burst and a shared, durable local request budget."""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


def interval_at(policy: dict, now: datetime) -> int:
    until = datetime.fromisoformat(policy["fast_until_utc"])
    if until.tzinfo is None or now.tzinfo is None:
        raise ValueError("Schedule timestamps must include timezone")
    cadence = int(policy["fast_interval_min"] if now < until else policy["steady_interval_min"])
    if cadence < 15 or 60 % cadence:
        raise ValueError("Collection cadence must divide 60 and be at least 15 minutes")
    return cadence


def collection_due(policy: dict, now: datetime, health: dict | None) -> bool:
    if policy.get("effective_start_utc") and now < datetime.fromisoformat(policy["effective_start_utc"]):
        return False
    cadence = interval_at(policy, now)
    now = now.astimezone(timezone.utc)
    if now.minute % cadence:
        return False
    slot = now.replace(second=0, microsecond=0)
    if health and health.get("timestamp_utc"):
        previous = datetime.fromisoformat(health["timestamp_utc"]).astimezone(timezone.utc)
        previous = previous.replace(minute=(previous.minute // cadence) * cadence, second=0, microsecond=0)
        if previous >= slot:
            return False
    return True


class RequestBudget:
    """Count attempts before sending, including retries, across collector outputs.

    This is a local cap, not an account billing API: other applications sharing
    the TomTom account are outside this counter. Legacy estimates are seeded
    conservatively from preserved raw responses and a separate reserve is kept.
    """
    def __init__(self, path: Path, cap: int, raw_dirs: list[Path]):
        if not 0 < cap <= 18000:
            raise ValueError("Local monthly cap must be 1..18000 until account allowance is verified")
        self.path, self.cap, self.raw_dirs = path, cap, raw_dirs

    def consume(self, now: datetime | None = None) -> None:
        now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        month, prefix = now.strftime("%Y-%m"), now.strftime("%Y%m")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with Path(str(self.path)+".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = json.loads(self.path.read_text()) if self.path.exists() else {"months": {}}
            if month not in state["months"]:
                # The old pre-Nov30 collector had no retries. Reserve up to
                # three attempts per Nov30/newer response before ledger setup.
                seeded = 0
                for directory in self.raw_dirs:
                    for file in directory.glob(prefix+"*.json"):
                        seeded += 3 if file.name[:8] >= "20261130" else 1
                state["months"][month] = {"attempts": seeded, "bootstrap_estimate": seeded}
            record = state["months"][month]
            if record["attempts"] >= self.cap:
                raise BudgetExceeded(f"Local monthly API cap reached ({self.cap}); collection paused until next UTC month")
            record["attempts"] += 1
            record["last_attempt_utc"] = now.isoformat()
            state["local_cap"] = self.cap
            temp = Path(str(self.path)+".tmp")
            temp.write_text(json.dumps(state, indent=2)+"\n")
            temp.replace(self.path)
