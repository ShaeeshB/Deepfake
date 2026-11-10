"""HTTP API with a job queue (the FastAPI + queue part of the original plan).

  deepfake serve --host 0.0.0.0 --port 8000

  GET  /v1/health                     model / queue status
  POST /v1/jobs   (multipart: file, policy=scripted|run_all|llm, llm_report=true|false, calibration=NAME)
                                      -> 202 {"id": ..., "status": "queued"}
  GET  /v1/jobs/{id}                  -> {"status": queued|running|done|error, "result": report, "error": ...}
  GET  /v1/jobs                       recent jobs (id, status, filename)

Videos are analysed one at a time by a single worker thread (one GPU; models are loaded once per policy and reused).
Uploaded files live in a temporary directory and are deleted after analysis. Jobs are kept in memory (a restart drops them);
at most MAX_JOBS are retained. The verdict is always the calibrated fusion output; see README §2.
"""
import queue, tempfile, threading, time, uuid
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

MAX_JOBS = 500
MAX_BYTES = 500 * 1024 * 1024
POLICIES = ("scripted", "run_all", "llm")


def default_analyzer():
    """policy, llm_report, calibration, path -> report dict, with one agent per policy cached across jobs."""
    from deepfake.cli import analyze, build
    agents = {}

    def run(path, policy, llm_report, calibration):
        if policy not in agents: agents[policy] = build(policy, False)
        rep, _ = analyze(path, policy, False, out=tempfile.mkdtemp(prefix="deepfake_api_"), use_llm_report=llm_report,
                         calibration=calibration, agent=agents[policy])
        return rep
    return run


def create_app(analyzer=None):
    app = FastAPI(title="deepfake", version="1.0.0", description="Agentic detector of fully AI-generated video")
    jobs, q, lock = OrderedDict(), queue.Queue(), threading.Lock()
    state = {"analyzer": analyzer, "processed": 0}

    def worker():
        while True:
            jid = q.get()
            with lock: job = jobs.get(jid)
            if job is None: continue
            job["status"], job["started"] = "running", time.time()
            try:
                if state["analyzer"] is None: state["analyzer"] = default_analyzer()
                job["result"] = state["analyzer"](job["path"], job["policy"], job["llm_report"], job["calibration"]); job["status"] = "done"
            except Exception as e:                                      # report the failure on the job, keep the worker alive
                job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
            finally:
                job["finished"] = time.time(); state["processed"] += 1
                Path(job.pop("path")).unlink(missing_ok=True)

    threading.Thread(target=worker, daemon=True, name="deepfake-worker").start()

    @app.get("/v1/health")
    def health():
        return {"status": "ok", "model_present": Path("models/system2.joblib").exists(), "queued": q.qsize(), "processed": state["processed"]}

    @app.post("/v1/jobs", status_code=202)
    async def submit(file: UploadFile = File(...), policy: str = Form("scripted"), llm_report: bool = Form(False), calibration: str | None = Form(None)):
        if policy not in POLICIES: raise HTTPException(422, f"policy must be one of {POLICIES}")
        data = await file.read()
        if not data: raise HTTPException(422, "empty file")
        if len(data) > MAX_BYTES: raise HTTPException(413, f"file larger than {MAX_BYTES // 2**20} MB")
        jid = uuid.uuid4().hex[:12]
        tmp = Path(tempfile.mkdtemp(prefix="deepfake_up_")) / (Path(file.filename or "video").name or "video")
        tmp.write_bytes(data)
        with lock:
            jobs[jid] = dict(id=jid, status="queued", filename=file.filename, policy=policy, llm_report=llm_report, calibration=calibration,
                             path=str(tmp), submitted=time.time(), result=None, error=None)
            while len(jobs) > MAX_JOBS: jobs.popitem(last=False)
        q.put(jid)
        return {"id": jid, "status": "queued"}

    @app.get("/v1/jobs/{jid}")
    def get_job(jid: str):
        with lock: job = jobs.get(jid)
        if job is None: raise HTTPException(404, "unknown job id")
        return {k: v for k, v in job.items() if k != "path"}

    @app.get("/v1/jobs")
    def list_jobs(limit: int = 50):
        with lock: items = list(jobs.values())[-limit:]
        return [{k: j[k] for k in ("id", "status", "filename", "policy", "submitted")} for j in reversed(items)]

    return app
