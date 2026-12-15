"""Build the markdown tables of REPORT.md from the saved JSON results."""
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text())


def row(cells):
    return "| " + " | ".join(cells) + " |"


def fmt(v, n=3):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if v != v:
        return "nan"
    return f"{v:.{n}f}"


def main_metrics(r):
    return [
        fmt(r["ds_K"], 3), fmt(r["purity_K"], 4), fmt(r["Pkink_K"], 3),
        fmt(r["Pedge_K"], 4), fmt(r["valley"], 4), fmt(r["score"], 3),
    ]


HEAD = row(["config", "ds (meV)", "purity", "P_kink", "P_edge", "valley",
           "score"])
SEP = row(["---"] * 7)

rows = load("results_scaling_field.json")
lines = []

lines.append("### 1. Size scaling (Delta0 = 0.1 eV, w = 0.5 nm, F = 0)\n")
lines.append(HEAD)
lines.append(SEP)
for r in rows:
    if r["section"] == "size":
        lines.append(row([f"{r['n_chains']} chains"] + main_metrics(r)))

lines.append("\n### 2. In-plane field F*(y-y0), 150 chains\n")
lines.append(row(["F (meV/nm)", "ds (meV)", "ds_strict (meV)", "purity",
                  "P_kink", "P_edge", "valley", "score"]))
lines.append(row(["---"] * 8))
for r in rows:
    if r["section"] in ("field", "field_ref"):
        lines.append(row([
            fmt(r["F_meV_nm"], 0) + (" (ref)" if r["section"] == "field_ref" else ""),
            fmt(r["ds_K"], 3), fmt(r["ds_K_strict"], 3), fmt(r["purity_K"], 4),
            fmt(r["Pkink_K"], 3), fmt(r["Pedge_K"], 4), fmt(r["valley"], 4),
            fmt(r["score"], 3)]))

lines.append("\n### 3. Layer-selective gate (V_gate = 50 meV, top-layer "
             "common-mode step dV), 150 chains\n")
lines.append(HEAD)
lines.append(SEP)
for r in rows:
    if r["section"] == "gate":
        lines.append(row([f"dV = {r['dV_meV']:.0f} meV"] + main_metrics(r)))
    elif r["section"] == "gate_control":
        lines.append(row(["no gate (U=0 control)"] + main_metrics(r)))

lines.append("\n### 4. Non-magnetic Anderson disorder, 150 chains "
             "(5 realizations, mean +/- std)\n")
summary = load("disorder_summary.json")
lines.append(row(["sigma (meV)", "ds (meV)", "purity", "P_kink", "P_edge",
                  "valley", "score"]))
lines.append(row(["---"] * 7))
for s in summary:
    lines.append(row([
        f"{s['sigma_meV']:.0f}",
        f"{s['ds_K_mean']:.3f} +/- {s['ds_K_std']:.3f}",
        f"{s['purity_K_mean']:.4f} +/- {s['purity_K_std']:.4f}",
        f"{s['Pkink_K_mean']:.3f} +/- {s['Pkink_K_std']:.3f}",
        f"{s['Pedge_K_mean']:.4f} +/- {s['Pedge_K_std']:.4f}",
        f"{s['valley_mean']:.4f} +/- {s['valley_std']:.4f}",
        f"{s['score_mean']:.3f} +/- {s['score_std']:.3f}",
    ]))

try:
    mag = load("disorder_magnetic_summary.json")
    lines.append("\n### 4b. Supplementary: spin-dependent (magnetic) disorder\n")
    lines.append("Independent disorder on every spin-orbital; this breaks "
                 "time-reversal symmetry (K and K' then differ).\n")
    lines.append(row(["sigma (meV)", "ds_K (meV)", "ds_K' (meV)", "valley",
                      "P_kink", "score"]))
    lines.append(row(["---"] * 6))
    for s in mag:
        lines.append(row([
            f"{s['sigma_meV']:.0f}",
            f"{s['ds_K_mean']:.3f} +/- {s['ds_K_std']:.3f}",
            f"{s['ds_Kp_mean']:.3f} +/- {s['ds_Kp_std']:.3f}",
            f"{s['valley_mean']:.3f} +/- {s['valley_std']:.3f}",
            f"{s['Pkink_K_mean']:.3f} +/- {s['Pkink_K_std']:.3f}",
            f"{s['score_mean']:.3f} +/- {s['score_std']:.3f}",
        ]))
except FileNotFoundError:
    pass

text = "\n".join(lines) + "\n"
(HERE / "tables.md").write_text(text)
print(text)
