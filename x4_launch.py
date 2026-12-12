"""X4 wall-time guard for validation generation. No new test data or training."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

LIMIT = 7200
# Keep later independent blocks executable if an earlier process stalls.
RESERVE = {'B': 5400, 'A': 1800, 'D': 0}
DEFAULT = Path(__file__).resolve().parents[1] / 'x4-20261213' / 'val'


def store(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    tmp.replace(path)


def supervise(folder):
    folder.mkdir(exist_ok=True, parents=True)
    receipt = folder / "supervisor.json"
    with receipt.open('x', encoding='utf8') as f:
        json.dump({"status": "starting"}, f)
    began = time.monotonic()
    cutoff = time.time() + LIMIT
    record = dict(status="running", gpu_wall_limit_seconds=LIMIT,
                  generator_pid_parent=os.getpid(), blocks=[],
                  started=datetime.now().astimezone().isoformat(),
                  cwd=str(Path.cwd()), argv=[sys.executable, *sys.argv],
                  code_commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip())
    store(receipt, record)
    for phase in "BAD":
        stop = cutoff - RESERVE[phase]
        args = [sys.executable, "-u", "-m", "x4_generate", phase, "--output", str(folder),
                "--deadline-epoch", str(stop)]
        start = time.monotonic()
        row = dict(block=phase, started=datetime.now().astimezone().isoformat(),
                   argv=args, status="running", reserved_for_later=RESERVE[phase], remaining_seconds=LIMIT-RESERVE[phase]-(start-began))
        record['blocks'].append(row)
        proc = None
        try:
            if row['remaining_seconds'] <= 0:
                raise TimeoutError("X4 GPU budget exhausted")
            with (folder / (phase + ".log")).open("xb") as log:
                proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, 'PYTHONUTF8': '1', 'TOKENIZERS_PARALLELISM': 'false'})
                row['pid'] = proc.pid
                store(receipt, record)
                code = proc.wait(timeout=max(0, LIMIT-RESERVE[phase]-(time.monotonic()-began)))
            row.update(exit_code=code, status={0:'complete',2:'timeout'}.get(code,'blocked'))
            result = json.loads((folder / phase / 'generation.json').read_text(encoding='utf8'))
            if code == 0 and (result['status'] != 'complete' or result['block'] != phase):
                raise ValueError("missing completion record")
            if code != 0:
                row['reason'] = result.get("stopped_reason")
        except (Exception, KeyboardInterrupt) as exc:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            deadline = isinstance(exc, (subprocess.TimeoutExpired, TimeoutError))
            row.update(status="timeout" if deadline else "blocked", reason=repr(exc))
            if isinstance(exc, KeyboardInterrupt):
                record["status"] = "interrupted"
                raise
        finally:
            row['wall_seconds'] = time.monotonic() - start
            record['wall_seconds'] = time.monotonic() - began
            store(receipt, record)
            print(phase, row['status'], row['wall_seconds'], flush=True)
    all_ok = all(row["status"] == "complete" for row in record["blocks"])
    record["status"] = "complete" if all_ok else "blocked"
    store(receipt, record)
    return 0 if all_ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    raise SystemExit(supervise(parser.parse_args().output.resolve()))
