#!/usr/bin/env python3
"""compare.py [--cycles] results/<a> results/<b> ...: time per operation side by side, with bit-identity.

Every column is one library run; '=' after a time means its result bits equal the first column's.
--cycles compares core cycles instead of seconds: they do not depend on the clock."""
import json, sys, os, glob
cycles = "--cycles" in sys.argv
if cycles: sys.argv.remove("--cycles")
runs = []
for arg in sys.argv[1:]:
    d, _, lib = arg.partition(":")
    rows = []
    for f in sorted(glob.glob(os.path.join(d, f"*_{lib or '*'}.jsonl"))):
        rows += [json.loads(l) for l in open(f) if l.startswith("{")]
    libs = [lib] if lib else sorted({r["lib"] for r in rows}, key=["old", "upstream", "fork"].index)
    for l in libs: runs.append((f"{l}" if len(sys.argv) == 2 else f"{os.path.basename(d.rstrip('/'))}:{l}", [r for r in rows if r["lib"] == l]))
def table(title, key, ns, sel):
    maps = [{key(r): r for r in rows if sel(r)} for _, rows in runs]
    keys = [k for k in maps[0]]
    if not keys: return
    print(title); print("  " + "".ljust(30) + "".join(n.rjust(18) for n, _ in runs) + "   speedup")
    for k in keys:
        cells, first = [], maps[0][k]
        for m in maps:
            r = m.get(k)
            cells.append("-".rjust(18) if r is None or ns not in r or ns not in first else (f"{r[ns]:.3g}" + ("=" if r["digest"] == first["digest"] else "!")).rjust(18))
        last = maps[-1].get(k)
        print("  " + " ".join(map(str, k)).ljust(30) + "".join(cells) + (f"  {first[ns]/last[ns]:7.1f}x" if last and first.get(ns) and last.get(ns) else ""))
    print()
for p in ("lorenz", "robertson"):
    table(f"{p}: {'cycles' if cycles else 'ns'} per step", lambda r: (r["type"],), "cycles_step" if cycles else "ns_step", lambda r, p=p: r["project"] == p)
for dist in ("near1", "wide"):
    table(f"micro {dist}: {'cycles' if cycles else 'ns'} per operation", lambda r: (r["type"], r["op"]), "cycles" if cycles else "ns", lambda r, d=dist: r["project"] == "micro" and r["dist"] == d)
