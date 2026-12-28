"""File queue shared by the driver and the GPU workers (atomic renames on the shared /work file system)."""
import os, json, glob, time

ROOT = os.environ.get("Y6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.environ.get("Y6_RESULTS", os.path.join(ROOT, "results"))
QD = os.path.join(RESULTS, "queue")
for d in ("todo", "running", "done", "failed"):
    os.makedirs(os.path.join(QD, d), exist_ok=True)
EST = {"mono": 600.0, "dimer": 3600.0}          # first-guess seconds per job before any job has finished


def add(job):
    """Queue a job unless it is queued, running or already finished. job: name, kind, atoms, nstates, priority, meta."""
    name = job["name"]
    if os.path.exists(os.path.join(RESULTS, "raw", job["kind"], name + ".npz")): return False
    for d in ("todo", "running", "done"):
        if glob.glob(os.path.join(QD, d, name + ".json*")): return False
    tmp = os.path.join(QD, "todo", f".{name}.tmp")
    json.dump(job, open(tmp, "w")); os.replace(tmp, os.path.join(QD, "todo", name + ".json"))
    return True


def pending():
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(QD, "todo", "*.json")))


def requeue_stale():
    """Between rounds no worker runs, so anything left in running/ was cut off: put it back."""
    n = 0
    for p in glob.glob(os.path.join(QD, "running", "*.json.*")):
        name = os.path.basename(p).split(".json.")[0]
        os.replace(p, os.path.join(QD, "todo", name + ".json")); n += 1
    return n


def claim(me, max_seconds=1e9, longest=None):
    todo = sorted(glob.glob(os.path.join(QD, "todo", "*.json")), key=lambda p: (json.load(open(p)).get("priority", 9), p))
    for p in todo:
        job = json.load(open(p))
        est = (longest or {}).get(job["kind"]) or EST[job["kind"]]
        need = 1.15 * est
        if need > max_seconds: continue
        dst = os.path.join(QD, "running", os.path.basename(p) + "." + me)
        try:
            os.rename(p, dst)
        except OSError:
            continue                                  # another worker took it first
        job["_claimed"] = time.time(); return job
    return None


def finish(job, me, info):
    src = os.path.join(QD, "running", job["name"] + ".json." + me)
    job.update(result=info, finished=time.time(), worker=me)
    json.dump(job if "atoms" not in job else {k: v for k, v in job.items() if k != "atoms"},
              open(os.path.join(QD, "done", job["name"] + ".json"), "w"))
    if os.path.exists(src): os.remove(src)


def fail(job, me, tb):
    src = os.path.join(QD, "running", job["name"] + ".json." + me)
    n = job.get("attempts", 0) + 1; job["attempts"] = n; job["last_error"] = tb[-4000:]
    dst = os.path.join(QD, "todo" if n < 2 else "failed", job["name"] + ".json")
    json.dump(job, open(dst, "w"))
    if os.path.exists(src): os.remove(src)
