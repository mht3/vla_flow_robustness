import json


def start_run(out, **params):
    """Create `out` and record the run parameters; refuse to resume a run made with different ones."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run.json"
    params = {k: str(v) for k, v in params.items()}
    if path.exists() and json.loads(path.read_text()) != params:
        raise SystemExit(f"{out} was made with {path.read_text()}; use a new --out or delete it")
    path.write_text(json.dumps(params, indent=1))
