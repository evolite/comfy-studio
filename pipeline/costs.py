"""What each stage cost: every finished or failed cloud/pod job is a line in data/logs/costs.jsonl
({t, project, stage, step, target, job}), written by the runner. Comfy Cloud prices come from its billing events
(`GET /api/billing/events`: credits_used per job id), cached in data/logs/cloud_billing.json; events land a few seconds
after the job, so a job without one yet counts as `pending`. A RunPod pod session (runpod_pod's start records: rented at `t`,
last seen up at `seen`, `cost_per_hr`) costs its whole uptime -- boot and idle tail included, as RunPod bills it -- split
evenly over every pod job logged in it, across projects; while the pod may still be up its jobs count as `pending` (the
share shrinks as more clips land). Local runs are free and not logged.
The ledger is append-only and lives outside the project folders, so re-rolls, cleanups and removed stages keep counting:
a project's total is everything it ever ran. A price is frozen in data/logs/cost_final.json once it is final, so it
survives the sources moving on (runpod_pod keeps only its last 50 start records).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: config.py
import config  # noqa: E402

LEDGER = config.LOGS_DIR / "costs.jsonl"
BILLING = config.LOGS_DIR / "cloud_billing.json"
FINAL = config.LOGS_DIR / "cost_final.json"  # {"t|project|stage|job": usd} once a price can no longer change
CREDITS_PER_USD = 211  # Comfy Cloud top-up rate
SYNC_EVERY = 30  # seconds between billing-event fetches while some job has no price yet
UNBILLED_AFTER = 86400  # a job with no billing event after a day wasn't charged (e.g. it failed before running)
PAID = ("cloud", "runpod")
POD_STARTS = config.LOGS_DIR / "runpod_starts.json"  # = runpod_pod.STARTS
POD_GRACE = 600  # a pod job may land a little after status() last saw the pod up
POD_LIVE = 900  # the newest session seen this recently may still be running


def record(project: str, stage, step: str, target: str, job: str | None) -> None:
    """Log one job that ran on a paid target (the runner calls this for each finished or failed stage)."""
    if target not in PAID:
        return
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps({"t": round(time.time()), "project": project, "stage": str(stage), "step": step, "target": target,
                            "job": job}) + "\n")
    if target == "runpod":
        freeze()  # every finished pod session's shares, while its start record is still there


def freeze() -> None:
    """Freeze the price of every pod job whose session is over (all projects)."""
    final = _final()
    before = len(final)
    _pod_shares(final)
    if len(final) > before:
        FINAL.write_text(json.dumps(final))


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


def _final() -> dict:
    try:
        return json.loads(FINAL.read_text())
    except (OSError, ValueError):
        return {}


def _pod_shares(final: dict) -> dict:
    """{key: (usd, live)} for every logged pod job: its session's cost / the session's job count. Shares of sessions that
    are over go into `final` for every project at once, before the start record can drop out."""
    try:
        sessions = [r for r in json.loads(POD_STARTS.read_text()) if r.get("cost_per_hr") and r.get("seen")]
    except (OSError, ValueError):
        return {}
    rows = [r for r in _entries() if r["target"] == "runpod"]
    shares = {}
    for i, ses in enumerate(sessions):
        end = min(ses["seen"] + POD_GRACE, sessions[i + 1]["t"]) if i + 1 < len(sessions) else ses["seen"] + POD_GRACE
        jobs = [r for r in rows if ses["t"] <= r["t"] <= end]
        live = i == len(sessions) - 1 and time.time() - ses["seen"] < POD_LIVE
        for r in jobs:
            shares[_key(r)] = ((ses["seen"] - ses["t"]) * ses["cost_per_hr"] / 3600 / len(jobs), live)
            if not live:
                final.setdefault(_key(r), shares[_key(r)][0])
    return shares


def _key(r: dict) -> str:
    return f"{r['t']}|{r['project']}|{r['stage']}|{r.get('job')}"


def _usd(r: dict, prices: dict, shares: dict, final: dict):
    """A job's price in dollars (frozen once final), or None while it isn't known yet."""
    k = _key(r)
    if k in final:
        return final[k]
    if r["target"] == "runpod":
        usd, live = shares.get(k, (0, True))  # no session record (yet): not final
        return None if live else usd
    c = prices.get(r.get("job"), 0 if r["t"] < time.time() - UNBILLED_AFTER else None)
    if c is not None:
        final[k] = c / CREDITS_PER_USD
    return None if c is None else c / CREDITS_PER_USD


def summary(project: str) -> dict:
    """{"usd": total, "pending": jobs without a final price yet, "stages": {id: {"usd", "steps": {step: usd}, "jobs", "pending"}}}.
    A pending pod job's running share is already in `usd`."""
    rows = [r for r in _entries(project) if r["target"] in PAID]
    final = _final()
    before = len(final)
    prices = _prices([r for r in rows if _key(r) not in final])
    shares = _pod_shares(final) if any(r["target"] == "runpod" for r in rows) else {}
    out = {"usd": 0.0, "pending": 0, "stages": {}}
    for r in rows:
        s = out["stages"].setdefault(r["stage"], {"usd": 0.0, "steps": {}, "jobs": 0, "pending": 0})
        s["jobs"] += 1
        usd = _usd(r, prices, shares, final)
        if usd is None:
            s["pending"] += 1
            out["pending"] += 1
            usd = shares.get(_key(r), (0,))[0]  # a live pod's running share
        s["usd"] += usd
        s["steps"][r["step"]] = s["steps"].get(r["step"], 0) + usd
        out["usd"] += usd
    if len(final) > before:
        FINAL.write_text(json.dumps(final))
    return out
