"""Stage 1+2 search over electrostatic knobs for kink spin/valley filtering.

Fixed: n_chains=150 (two 200 checks), Delta0=0.1 eV, lambda_sv=0.5 meV,
lambda_R=0.1 meV, lambda_int=0.042 meV.  Each configuration is evaluated
at K and K' only (2 k-points, e_max=0.15 eV, batch=8).

Outputs (in this directory):
  search_results.json / search_results.csv
  search_summary.txt
"""
import json
import pathlib
import time

import numpy as np

import common as C

HERE = pathlib.Path(__file__).resolve().parent


def config_list():
    cfgs = []
    B = C.base_config

    # A. edge isolation: V_edge x edge_width
    for Ve in (0.0, 0.2, 0.4, 0.8):
        for ew in (1.0, 2.0):
            cfgs.append(B(V_edge=Ve, edge_width=ew))

    # B. gate amplitude
    for Vg in (25.0, 100.0):
        cfgs.append(B(V_gate=Vg))

    # C. common-mode step dV x application mode
    for dV in (25.0, 50.0, 100.0):
        cfgs.append(B(dV=dV, mode="sym"))
    for dV in (25.0, 50.0, 100.0):
        cfgs.append(B(dV=dV, mode="top"))

    # D. uniform in-plane field
    for F in (10.0, 25.0, 50.0):
        cfgs.append(B(F=F))

    # E. wall width
    for w in (1.0, 2.0):
        cfgs.append(B(w=w))

    # F. width checks at 200 chains
    cfgs.append(B(n_chains=200))
    cfgs.append(B(n_chains=200, dV=50.0, mode="sym"))

    # G. pairwise / three-way combinations of the strongest knobs
    cfgs += [
        B(V_gate=100.0, dV=50.0, mode="sym"),
        B(V_gate=100.0, dV=50.0, mode="top"),
        B(V_gate=25.0, dV=50.0, mode="sym"),
        B(F=25.0, dV=50.0, mode="sym"),
        B(F=25.0, dV=50.0, mode="top"),
        B(F=50.0, dV=50.0, mode="sym"),
        B(F=25.0, V_gate=100.0),
        B(V_edge=0.8, dV=50.0, mode="sym"),
        B(V_edge=0.8, dV=50.0, mode="top"),
        B(w=2.0, dV=50.0, mode="sym"),
        B(w=2.0, dV=50.0, mode="top"),
        B(w=2.0, F=25.0),
        B(V_gate=100.0, F=25.0, dV=50.0, mode="sym"),
        B(V_gate=100.0, F=25.0, dV=50.0, mode="top"),
        B(V_gate=100.0, dV=100.0, mode="top"),
        B(F=50.0, dV=100.0, mode="sym"),
        B(w=2.0, V_edge=0.8, dV=50.0, mode="top"),
        B(w=2.0, V_gate=100.0, dV=50.0, mode="sym"),
        B(V_edge=0.2, dV=50.0, mode="top"),
        B(V_edge=0.8, F=25.0),
        # extreme corners of the allowed ranges
        B(V_gate=100.0, dV=100.0, mode="top", V_edge=0.8),
        B(V_gate=100.0, dV=100.0, mode="sym", V_edge=0.8),
        B(V_gate=100.0, dV=100.0, mode="top", w=2.0),
        B(V_gate=100.0, dV=100.0, mode="top", F=50.0),
        B(V_gate=100.0, dV=100.0, mode="sym", F=50.0, V_edge=0.8),
        B(V_gate=100.0, dV=100.0, mode="top", F=10.0),
        B(V_gate=100.0, dV=100.0, mode="top", F=25.0),
        B(V_gate=100.0, dV=25.0, mode="top"),
        B(V_gate=100.0, dV=100.0, mode="sym", n_chains=200),
        B(V_gate=100.0, dV=100.0, mode="top", edge_width=2.0),
        B(F=50.0, w=2.0),
        B(V_gate=100.0, dV=100.0, mode="top", w=2.0, F=25.0),
    ]
    # de-duplicate on config_id
    seen, out = set(), []
    for c in cfgs:
        cid = C.config_id(c)
        if cid not in seen:
            seen.add(cid)
            out.append(c)
    return out


def main():
    t0 = time.time()
    cfgs = config_list()
    print(f"{len(cfgs)} configurations")
    rows = []
    for i, cfg in enumerate(cfgs):
        row = C.metrics_for(cfg)
        rows.append(row)
        print(
            f"[{i+1:2d}/{len(cfgs)}] {row['config_id']:<72s} "
            f"score={row['score']:.3f} ds={row['ds_K']:.3f} "
            f"Pk={row['Pkink_K']:.3f} Pe={row['Pedge_K']:.3f} "
            f"({time.time()-t0:.0f} s)"
        )

    import optim_common as oc
    oc.save_rows(rows, HERE / "search_results.json")

    # summary text
    def rank(key, reverse=True):
        rr = [r for r in rows if np.isfinite(r.get(key, np.nan))]
        return sorted(rr, key=lambda r: r[key], reverse=reverse)

    lines = []
    lines.append(f"{len(rows)} configurations, runtime {time.time()-t0:.0f} s\n")
    for key in ("score", "ds_K", "gds_K", "Pkink_K", "Pedge_K"):
        lines.append(f"=== ranked by {key} ===")
        rev = key != "Pedge_K"
        for r in rank(key, rev)[:10]:
            lines.append(
                f"{r[key]:9.3f}  {r['config_id']:<72s} "
                f"score={r['score']:.3f} ds={r['ds_K']:.3f} "
                f"gds={r['gds_K']:.3f} Pk={r['Pkink_K']:.3f} "
                f"Pe={r['Pedge_K']:.3f} valley={r['valley']:.2f}"
            )
        lines.append("")
    lines.append("=== official metric says ds_K > 2*lambda_sv = 1 meV ===")
    for r in sorted([r for r in rows if r["enhanced"]], key=lambda r: -r["ds_K"]):
        lines.append(
            f"ds={r['ds_K']:6.3f}  {r['config_id']:<72s} "
            f"Pk={r['Pkink_K']:.3f} Pe={r['Pedge_K']:.3f} score={r['score']:.3f} "
            f"genuine={r['enhanced_genuine']} (gds={r['gds_K']:.3f})"
        )
    lines.append("")
    lines.append("=== genuine Kramers pairs with gds_K > 1 meV ===")
    gen = sorted([r for r in rows if r["enhanced_genuine"]], key=lambda r: -r["gds_K"])
    for r in gen:
        lines.append(
            f"gds={r['gds_K']:6.3f}  {r['config_id']:<72s} "
            f"Pk={r['gPkink_K']:.3f} Pe={r['gPedge_K']:.3f} score={r['score']:.3f}"
        )
    if not gen:
        lines.append("(none)")
    text = "\n".join(lines)
    (HERE / "search_summary.txt").write_text(text)
    print(text)

    # best two *genuine* configurations (score first, then genuine splitting).
    # Rows whose official ds_K is a near_gap_doublet artefact (it pairs two
    # distinct wall subbands, ds_K >> gds_K) are excluded.
    best = sorted(
        [r for r in rows if np.isfinite(r["gds_K"]) and r["ds_K"] < 3.0],
        key=lambda r: (-r["score"], -r["gds_K"]),
    )[:2]
    (HERE / "best_configs.json").write_text(
        json.dumps([{k: r[k] for k in (
            "n_chains", "w", "V_edge", "edge_width", "V_gate", "dV",
            "mode", "F", "config_id", "score", "ds_K", "gds_K",
            "Pkink_K", "Pedge_K",
        )} for r in best], indent=1)
    )
    print(f"\nbest: {[r['config_id'] for r in best]}")
    print(f"done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
