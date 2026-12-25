#!/usr/bin/env python3
"""Print benchmark JSON lines as aligned tables: show.py file... [--cols a,b,c]"""
import json, sys
files = [a for a in sys.argv[1:] if not a.startswith("--")]
cols = next((a[7:].split(",") for a in sys.argv[1:] if a.startswith("--cols=")), None)
rows = [json.loads(l) for f in files for l in open(f) if l.startswith("{")]
groups = {}
for r in rows:
    groups.setdefault((r.get("project"), tuple(r.keys())), []).append(r)
def fmt(v):
    if v is None: return "nan"
    if isinstance(v, float): return f"{v:.4g}"
    return str(v)
for (_, keys), rs in groups.items():
    ks = [k for k in (cols or keys) if k in keys]
    w = {k: max(len(k), *(len(fmt(r[k])) for r in rs)) for k in ks}
    print("  ".join(k.rjust(w[k]) for k in ks))
    for r in rs: print("  ".join(fmt(r[k]).rjust(w[k]) for k in ks))
    print()
