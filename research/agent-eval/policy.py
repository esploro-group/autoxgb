"""A scripted benchmark policy. No access to the frame or grading key."""

import asyncio


async def run(call, path):
    exp = await call(
        "start_experiment",
        path=path,
        target="default",
        time_column="application_date",
        holdout_start="2019-12-01",
    )
    eid = exp["experiment_id"]
    scan = await call("check_leakage", experiment_id=eid)
    if "error" in scan:
        raise RuntimeError(scan["error"]["code"])
    drops = set(scan["columns_to_drop"])
    # For these fixtures the task explicitly excludes time proxies.
    drops.update(f["column"] for f in scan["findings"] if f["code"] == "time_proxy")
    clean = await call("check_leakage", experiment_id=eid, drop_columns=sorted(drops))
    if not clean["ok"] or any(f["code"] == "time_proxy" for f in clean["findings"]):
        raise ValueError("Unresolved findings")
    fit = await call("fit", experiment_id=eid, drop_columns=sorted(drops), n_trials=1, n_splits=2)
    if "job_id" in fit:
        job_id = fit["job_id"]
        async with asyncio.timeout(300):
            while True:
                job = await call("get_job", job_id=job_id)
                if job["status"] in {"completed", "failed", "cancelled", "interrupted"}:
                    fit = job["result"]
                    break
                await asyncio.sleep(0.05)
    if not fit["ok"]:
        raise RuntimeError(fit["error"]["code"])
    args = dict(experiment_id=eid, model_id=fit["model_id"])
    result = await call("unseal_holdout", **args, reason="Only approved candidate")
    if not result["ok"]:
        raise RuntimeError("No holdout evaluation")
    return await call("model_card", **args)
