"""What each stage cost: every finished or failed cloud/pod job is a line in data/logs/costs.jsonl
({t, project, stage, step, target, job}), written by the runner. Comfy Cloud prices come from its billing events
(`GET /api/billing/events`: credits_used per job id), cached in data/logs/cloud_billing.json; events land a few seconds
after the job, so a job without one yet counts as `pending`. RunPod jobs are logged but not priced yet (a session's cost
will be split evenly over what it rendered). Local runs are free and not logged.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: config.py
import config  # noqa: E402

LEDGER = config.LOGS_DIR / "costs.jsonl"
BILLING = config.LOGS_DIR / "cloud_billing.json"
CREDITS_PER_USD = 211  # Comfy Cloud top-up rate
SYNC_EVERY = 30  # seconds between billing-event fetches while some job has no price yet
UNBILLED_AFTER = 86400  # a job with no billing event after a day wasn't charged (e.g. it failed before running)
PRICED = ("cloud",)


def record(project: str, stage, step: str, target: str, job: str | None) -> None:
    """Log one job that ran on a paid target (the runner calls this for each finished or failed stage)."""
    if target not in ("cloud", "runpod"):
        return
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps({"t": round(time.time()), "project": project, "stage": str(stage), "step": step, "target": target,
                            "job": job}) + "\n")


def _entries(project: str = None) -> list:
    try:
        lines = LEDGER.read_text().splitlines()
    except OSError:
        return []
    rows = [json.loads(x) for x in lines if x.strip()]
    return [r for r in rows if project is None or r["project"] == project]


def _billing() -> dict:
    try:
        return json.loads(BILLING.read_text())
    except (OSError, ValueError):
        return {"credits": {}, "synced": 0}


def _sync(b: dict, wanted: set) -> None:
    """Page through the billing events (newest first) until every wanted job id is priced or the pages reach events older
    than the oldest wanted job."""
    from targets.cloud import get  # noqa: PLC0415 -- only when a price is missing
    oldest = min(t for _, t in wanted) - 3600
    page = 1
    while True:
        d = get(f"/api/billing/events?limit=100&page={page}")
        for e in d.get("events", []):
            p = e.get("params", {})
            if e.get("event_type") == "cloud_workflow_executed" and p.get("job_id"):
                b["credits"][p["job_id"]] = p.get("credits_used", 0)
        last = d.get("events", [])[-1:] or [{}]
        done = all(j in b["credits"] for j, _ in wanted)
        too_old = last[0].get("createdAt", "9") < time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(oldest))
        if done or too_old or page >= d.get("totalPages", 1):
            break
        page += 1
    b["synced"] = time.time()
    BILLING.write_text(json.dumps(b))


def _prices(rows: list) -> dict:
    b = _billing()
    recent = time.time() - UNBILLED_AFTER
    wanted = {(r["job"], r["t"]) for r in rows if r["target"] == "cloud" and r.get("job") and r["job"] not in b["credits"] and r["t"] > recent}
    if wanted and time.time() - b.get("synced", 0) > SYNC_EVERY:
        try:
            _sync(b, wanted)
        except Exception as e:  # noqa: BLE001 -- offline / API change: show what is known
            print(f"costs: billing sync failed: {e}", file=sys.stderr)
    return b["credits"]


def summary(project: str) -> dict:
    """{"usd": total, "pending": jobs without a price yet, "stages": {id: {"usd", "steps": {step: usd}, "jobs", "pending"}}}."""
    rows = [r for r in _entries(project) if r["target"] in PRICED]
    credits = _prices(rows)
    out = {"usd": 0.0, "pending": 0, "stages": {}}
    for r in rows:
        s = out["stages"].setdefault(r["stage"], {"usd": 0.0, "steps": {}, "jobs": 0, "pending": 0})
        s["jobs"] += 1
        c = credits.get(r.get("job"), 0 if r["t"] < time.time() - UNBILLED_AFTER else None)
        if c is None:
            s["pending"] += 1
            out["pending"] += 1
            continue
        usd = c / CREDITS_PER_USD
        s["usd"] += usd
        s["steps"][r["step"]] = s["steps"].get(r["step"], 0) + usd
        out["usd"] += usd
    return out
