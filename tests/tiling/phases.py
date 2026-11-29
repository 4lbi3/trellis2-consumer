"""Table of stage and phase GPU peaks from generate.py reports: python tests/tiling/phases.py OUTDIR"""
import json, sys
from pathlib import Path

rows = []
for rep in sorted(Path(sys.argv[1]).glob("*/report.json")):
    r = json.loads(rep.read_text())
    st = {s["stage"]: s for s in r["stages"]}
    ph = {}
    for p in r.get("phases", []):
        ph.setdefault(p["phase"], []).append(p)
    def peak(d, k, f="peak_alloc_gib"):
        v = d.get(k)
        if v is None:
            return "-"
        v = v if isinstance(v, list) else [v]
        return f"{max(x[f] for x in v):.2f}/{max(x['peak_reserved_gib'] for x in v):.2f}"
    tiles = r.get("decode_tiles", {}).get("decoders", [])
    rows.append([rep.parent.name, f"{r['total_seconds']:.0f}", peak(st, "generate"), peak(ph, "decode_shape"),
                 peak(ph, "decode_tex"), peak(ph, "remesh"), peak(st, "export_glb"),
                 f"{max((s['max_rss_gib'] for s in r['stages']), default=0):.2f}",
                 str(tiles[0]["tiles"]) if tiles else "-"])
hdr = ["run", "total s", "generate", "decode shape", "decode tex", "remesh", "export", "max RSS", "tiles"]
print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
for row in rows:
    print("| " + " | ".join(row) + " |")
print("\n(GPU peaks: allocated/reserved GiB, PyTorch allocator)")
