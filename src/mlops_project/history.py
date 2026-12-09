"""What the pipeline has been doing, read from the Prefect server (HW3 R7).

`uv run python src/main.py history` prints flow runs and task runs by state,
the task runs that needed more than one attempt, the scheduled runs, and the
deployments with their schedules.
"""

from __future__ import annotations

from collections import Counter

FLOW_NAME = "telco-churn-training"
PAGE = 200


def _paged(read, **kwargs) -> list:
    rows, offset = [], 0
    while True:
        page = read(limit=PAGE, offset=offset, **kwargs)
        rows.extend(page)
        if len(page) < PAGE:
            return rows
        offset += PAGE


def collect_history(flow_name: str = FLOW_NAME) -> dict:
    from prefect.client.orchestration import get_client
    from prefect.client.schemas.filters import FlowFilter, FlowFilterName

    flow_filter = FlowFilter(name=FlowFilterName(any_=[flow_name]))
    with get_client(sync_client=True) as client:
        flow_runs = _paged(client.read_flow_runs, flow_filter=flow_filter)
        task_runs = _paged(client.read_task_runs, flow_filter=flow_filter)
        deployments = client.read_deployments(flow_filter=flow_filter)
        names = {d.id: d.name for d in deployments}

    def when(run):
        return run.start_time.isoformat(timespec="seconds") if run.start_time else "-"

    return {
        "flow_runs": Counter(r.state_name for r in flow_runs),
        "task_runs": Counter(t.state_name for t in task_runs),
        "tasks_by_name": Counter((t.task_key.split("-")[0] if t.task_key else t.name,
                                  t.state_name) for t in task_runs),
        "retried": sorted(
            [(t.name, t.run_count, t.state_name, when(t)) for t in task_runs if t.run_count > 1],
            key=lambda row: row[3]),
        "scheduled": sorted(
            [(r.name, r.state_name, when(r), names.get(r.deployment_id, "?"))
             for r in flow_runs if r.deployment_id and r.auto_scheduled and r.start_time],
            key=lambda row: row[2]),
        "pending": sum(1 for r in flow_runs if r.deployment_id and not r.start_time),
        "deployments": [
            (d.name, [(s.schedule.cron if hasattr(s.schedule, "cron") else str(s.schedule),
                       getattr(s.schedule, "timezone", None), s.active) for s in d.schedules],
             d.parameters, d.paused)
            for d in deployments],
    }


def format_history(history: dict) -> str:
    lines = [f"flow `{FLOW_NAME}`"]
    total = sum(history["flow_runs"].values())
    lines.append(f"flow runs: {total}  " + ", ".join(
        f"{state} {n}" for state, n in history["flow_runs"].most_common()))
    total = sum(history["task_runs"].values())
    lines.append(f"task runs: {total}  " + ", ".join(
        f"{state} {n}" for state, n in history["task_runs"].most_common()))
    lines.append("task runs by task and state:")
    for (name, state), n in sorted(history["tasks_by_name"].items()):
        lines.append(f"  {name:<24} {state:<10} {n}")
    lines.append("task runs that needed more than one attempt:")
    for name, attempts, state, start in history["retried"] or [("(none)", "", "", "")]:
        lines.append(f"  {name:<28} attempts={attempts} {state} started {start}")
    lines.append(f"scheduled flow runs started by a deployment's schedule "
                 f"({history['pending']} more planned, not started):")
    for name, state, start, deployment in history["scheduled"] or [("(none)", "", "", "")]:
        lines.append(f"  {name:<28} {state:<10} started {start}  deployment {deployment}")
    lines.append("deployments:")
    for name, schedules, parameters, paused in history["deployments"] or [("(none)", [], {}, None)]:
        lines.append(f"  {FLOW_NAME}/{name}  paused={paused}  parameters={parameters}")
        for cron, tz, active in schedules:
            lines.append(f"    schedule: cron '{cron}' {tz} active={active}")
    return "\n".join(lines)
