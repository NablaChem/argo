"""How good are argo's time estimates? Runs argo on inputs and compares, for every step of the
plan (inner steps summed over their repetitions), the estimated with the measured wall time.

Usage: python tools/estimates.py [--memory 2GB,500MB] [--cores 1,4] [--argo target/release/argo] input...

Each input runs once per memory budget (ARGO_MEMORY; "full" for the machine's default) and core
count (ARGO_CORES), one at a time. Prints one line per step: edge, estimated and measured seconds and
their ratio, then per edge the geometric mean and spread of measured/estimated over all runs.
Scratch output goes to a temporary directory.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import defaultdict


def steps(plan, prefix=""):
    """(edge path, estimated s, measured s, runs) for every step, inner plans included."""
    for s in plan["steps"]:
        path = prefix + s["edge"]
        for sub in s["sub"]:
            reps = sub["repetitions"]
            for inner in steps(sub["plan"], path + "/"):
                name, est, wall, runs = inner
                yield name, est * reps, wall, runs
        yield path, s["estimated_time_s"], s.get("wall_s", float("nan")), s.get("runs", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", default="full")
    ap.add_argument("--cores", default="1")
    ap.add_argument("--argo", default=os.path.join(os.path.dirname(__file__), "..", "target", "release", "argo"))
    ap.add_argument("inputs", nargs="+")
    a = ap.parse_args()
    ratios = defaultdict(list)
    with tempfile.TemporaryDirectory() as tmp:
        for inp in a.inputs:
            for mem in a.memory.split(","):
                for cores in a.cores.split(","):
                    env = dict(os.environ, ARGO_CORES=cores)
                    if mem != "full":
                        env["ARGO_MEMORY"] = mem
                    out = os.path.join(tmp, "r.json")
                    p = subprocess.run([a.argo, "run", inp, out], env=env, capture_output=True, text=True)
                    r = json.load(open(out))
                    tag = f"{os.path.basename(inp)} mem={mem} cores={cores}"
                    if not r.get("success"):
                        print(f"{tag}: FAILED {r.get('error')}")
                        continue
                    plan = r["plan"]
                    print(f"{tag}: estimated {plan['estimated_time_s']:.2f} s, measured {r['wall_s']:.2f} s, "
                          f"peak estimate {plan['estimated_memory_bytes'] / 1e9:.2f} GB")
                    for name, est, wall, runs in steps(plan):
                        ratio = wall / est if est > 0 else float("nan")
                        if wall >= 0.01:
                            ratios[name.split("/")[-1]].append(ratio)
                        print(f"    {name:<34} est {est:9.3f}  wall {wall:9.3f}  ×{runs:<3} ratio {ratio:6.2f}")
    print("\nmeasured/estimated per edge (steps over 10 ms): geometric mean, min, max, count")
    for name, rs in sorted(ratios.items()):
        rs = [r for r in rs if r > 0 and math.isfinite(r)]
        if rs:
            g = math.exp(sum(map(math.log, rs)) / len(rs))
            print(f"    {name:<24} {g:6.2f} {min(rs):6.2f} {max(rs):6.2f}  {len(rs)}")


if __name__ == "__main__":
    sys.exit(main())
