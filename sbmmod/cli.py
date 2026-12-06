"""Command line: sbmmod fetch|analyze|plan|apply|verify|run."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import pipeline
from .fetch.github import fetch


def _jd(o):
    return json.dumps(o, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def main(argv=None):
    p = argparse.ArgumentParser(prog="sbmmod")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("repo"); f.add_argument("dest"); f.add_argument("--ref")
    for name in ("analyze", "run"):
        a = sub.add_parser(name)
        a.add_argument("root"); a.add_argument("--out", default="sbmmod_out")
        a.add_argument("--kmin", type=int, default=2); a.add_argument("--kmax", type=int, default=6)
        a.add_argument("--criterion", default="icl", choices=["icl", "bic"])
        a.add_argument("--restarts", type=int, default=5); a.add_argument("--seed", type=int, default=0)
        a.add_argument("--libclang", action="store_true")
        a.add_argument("--exe", default="app")
    args = p.parse_args(argv)
    if args.cmd == "fetch":
        print(_jd(fetch(args.repo, args.dest, args.ref)))
        return 0
    os.makedirs(args.out, exist_ok=True)
    res = pipeline.analyze(args.root, args.kmin, args.kmax, args.criterion, args.restarts,
                           args.seed, args.libclang)
    with open(os.path.join(args.out, "analysis.json"), "w") as fh:
        fh.write(_jd(pipeline.summarize(res)))
    pl = pipeline.plan(res)
    with open(os.path.join(args.out, "plan.json"), "w") as fh:
        fh.write(_jd(pl))
    print(f"hubs={[h['component'] for h in res['hubs']]}")
    print(f"K={res['K']}  speedup_bound={res['dag']['speedup_bound']:.2f}  "
          f"shared_candidates={sum(c['shared_candidate'] for c in pl['components'])}")
    if args.cmd == "run":
        gen_dir = os.path.join(args.out, "modular")
        pipeline.apply(res, args.root, gen_dir, args.exe)
        rep = pipeline.verify(args.root, gen_dir, args.exe)
        with open(os.path.join(args.out, "verify.json"), "w") as fh:
            fh.write(_jd(rep))
        print("equivalence:", rep.get("equivalence"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
