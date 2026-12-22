#!/usr/bin/env python3
"""Build Supplementary Figure: Two-way OLS variance decomposition of raw predicted epistasis.

Outputs inside ``analysis/results/00_supplementary_figs/``:
  - ``_epistasis_predicted_variance.png`` (300 DPI, clean — no embedded title or caption)
  - ``annotations/_epistasis_predicted_variance.txt`` (companion plain-text annotation)

Usage:
    MSR_ROOT=/path/to/msr_root PYTHONPATH=.:src:analysis \
        python analysis/scripts/build_epistasis_predicted_variance_si.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MSR_ROOT", str(REPO_ROOT))

for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "analysis"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from pipelines._tsu_common import load_tsu_test_frame
from pipelines import p07_epistasis_mechanisms as p07

SUPP_DIR = REPO_ROOT / "analysis" / "results" / "00_supplementary_figs"
OUT_PNG = SUPP_DIR / "_epistasis_predicted_variance.png"
OUT_ANN = SUPP_DIR / "annotations" / "_epistasis_predicted_variance.txt"
FIG2H_CSV = SUPP_DIR / "fig5_epistasis_levels_dual_minus_single_bootstrap_test.csv"

# Canonical Main Fig. 2 ordering, groups, colors, and Main Fig. 3 marker shapes
MODELS = [
    # (display_name, pred_key, csv_name, group, color, marker)
    ("Measured δΔΔG", None, None, "ref", "#4c1d95", None),
    ("ProSST", "prosst:epi", "ProSST", "0-shot", "#8e44ad", "^"),
    ("ProteinMPNN", "pmpnn:epi", "ProteinMPNN", "0-shot", "#34495e", "^"),
    ("ESM3-small-open", "esm3ind:epi", "ESM3-small-open", "0-shot", "#7f8c8d", "^"),
    ("ESM-MSR", "msrp0:epi", "ESM-MSR p0 · 1/2(MT_AB+WT_AB) − WT_A − WT_B", "Transfer", "#000000", "s"),
    ("Mutate Everything", "me2:epi", "ME stage 2", "Transfer", "#1b8a4b", "s"),
    ("ThermoMPNN-D", "tmpnnd:epi", "ThermoMPNN-D", "Transfer", "#1f5f8b", "s"),
    ("SPURS-multi", "spursm:epi", "SPURS multi", "Transfer", "#d35400", "s"),
    ("GeoDDG-3D", "geoddg:epi", "GeoDDG-3D", "Sup.", "#117a65", "o"),
    ("Rosetta", "rosetta:epi", "Rosetta", "Sup.", "#8c564b", "o"),
]

EXPECTED_WITHIN_PAIR_INTER = {
    "Measured δΔΔG": 15.5,
    "ProSST": 29.1,
    "ProteinMPNN": 22.3,
    "ESM3-small-open": 21.2,
    "ESM-MSR": 8.3,
    "Mutate Everything": 5.4,
    "ThermoMPNN-D": 0.8,
    "SPURS-multi": 1.3,
    "GeoDDG-3D": 24.6,
    "Rosetta": 31.7,
}


def parse_pair_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    p1, p2, m1, m2 = [], [], [], []
    for m in out["mut"]:
        a, b = m.split(":")
        pa, pb = int(a[1:-1]), int(b[1:-1])
        ma, mb = a[-1], b[-1]
        if pa > pb:
            pa, pb, ma, mb = pb, pa, mb, ma
        p1.append(pa)
        p2.append(pb)
        m1.append(ma)
        m2.append(mb)
    out["p1"] = p1
    out["p2"] = p2
    out["m1"] = m1
    out["m2"] = m2
    out["pair_id"] = out["code"] + ":" + out["p1"].astype(str) + ":" + out["p2"].astype(str)
    return out


def build_pair_design(sub: pd.DataFrame):
    """Precompute SVD-based orthonormal bases for additive row + column subspaces per site pair."""
    pairs = []
    for pid, grp in sub.groupby("pair_id", sort=True):
        idx = grp.index.to_numpy()
        dom = grp["code"].iloc[0]
        r_codes = pd.Categorical(grp["m1"]).codes
        c_codes = pd.Categorical(grp["m2"]).codes
        nr, nc = int(r_codes.max()) + 1, int(c_codes.max()) + 1
        X = np.zeros((len(idx), nr + nc), dtype=float)
        X[np.arange(len(idx)), r_codes] = 1.0
        X[np.arange(len(idx)), nr + c_codes] = 1.0
        u, s, _ = np.linalg.svd(X, full_matrices=False)
        tol = max(X.shape) * np.finfo(float).eps * s[0]
        U = u[:, s > tol]
        pairs.append((pid, dom, idx, U))
    domains = sorted(sub["code"].unique())
    dom_to_i = {d: i for i, d in enumerate(domains)}
    return pairs, domains, dom_to_i


def decompose_seed(vals: np.ndarray, pairs, n_dom: int, dom_to_i: dict):
    """Exact two-way OLS decomposition per site pair, aggregated globally and by domain."""
    mu_g = float(np.mean(vals))
    ss_tot = float(np.sum((vals - mu_g) ** 2))
    dom_within = np.zeros(n_dom, dtype=float)
    dom_rc = np.zeros(n_dom, dtype=float)
    dom_in = np.zeros(n_dom, dtype=float)
    ss_pair_between = 0.0
    for _pid, dom, idx, U in pairs:
        y = vals[idx]
        mu = float(np.mean(y))
        yc = y - mu
        ss_pair_between += len(y) * (mu - mu_g) ** 2
        sw = float(np.sum(yc ** 2))
        proj = U.T @ yc
        src = float(np.sum(proj ** 2))
        sin = max(0.0, sw - src)
        di = dom_to_i[dom]
        dom_within[di] += sw
        dom_rc[di] += src
        dom_in[di] += sin
    return dict(
        ss_tot=ss_tot,
        ss_pair_between=ss_pair_between,
        dom_within=dom_within,
        dom_rc=dom_rc,
        dom_in=dom_in,
        ss_within=float(dom_within.sum()),
        ss_rc=float(dom_rc.sum()),
        ss_in=float(dom_in.sum()),
    )


def to_seeds(arr) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    return a[None, :] if a.ndim == 1 else a


def joint_bootstrap_ci(seed_records: list[dict], dom_weights: np.ndarray, rng: np.random.Generator):
    """Joint domain x seed multinomial bootstrap (B = dom_weights.shape[0])."""
    B, _n_dom = dom_weights.shape
    n_seeds = len(seed_records)
    W_mat = np.stack([r["dom_within"] for r in seed_records], axis=0)
    I_mat = np.stack([r["dom_in"] for r in seed_records], axis=0)
    s_w = rng.multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=B) / float(n_seeds)
    num = dom_weights @ I_mat.T
    den = dom_weights @ W_mat.T
    frac_bs = 100.0 * (num / np.maximum(den, 1e-12))
    boot_vals = np.sum(s_w * frac_bs, axis=1)
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    print("Loading Homology-Restricted test frame...")
    fr, _ = load_tsu_test_frame(split="capped")
    p07.add_esm3_masked(fr, "tsuboyama_capped_test")
    erows = p07.epi_rows(fr)
    sub = parse_pair_cols(fr.spine.loc[erows])
    pairs, domains, dom_to_i = build_pair_design(sub)
    n_dom = len(domains)
    print(f"HR test: n={len(sub):,} doubles, {n_dom} domains, {len(pairs)} site pairs")

    B = 1000
    rng = np.random.default_rng(42)
    dom_weights = rng.multinomial(n_dom, np.full(n_dom, 1.0 / n_dom), size=B).astype(float)

    df_2h = pd.read_csv(FIG2H_CSV)
    cell_all = df_2h[df_2h["metric"] == "cell_mag_pooled"].set_index("model")
    cell_sub0 = df_2h[df_2h["metric"] == "cell_mag_pooled_sub0"].set_index("model")

    results = []
    ann_rows = []
    print("\n=== HR TEST TWO-WAY OLS PREDICTED EPISTASIS DECOMPOSITION ===")
    print(f"{'Model':20s} | {'Pair%':>5s} {'RC_tot%':>7s} {'In_tot%':>7s} || {'RC_w%':>6s} {'In_w%':>6s} {'[95% CI]':>15s} || {'rho_2h':>6s} {'[95% CI]':>15s}")
    print("-" * 105)
    for name, key, csv_name, group, color, marker in MODELS:
        if key is None:
            arr = sub["dddG_ML"].to_numpy(float)[None, :]
        else:
            arr = to_seeds(fr.preds[key])[:, erows]
        recs = [decompose_seed(arr[s], pairs, n_dom, dom_to_i) for s in range(arr.shape[0])]
        in_w = float(np.mean([100.0 * r["ss_in"] / r["ss_within"] for r in recs]))
        rc_w = float(np.mean([100.0 * r["ss_rc"] / r["ss_within"] for r in recs]))
        in_tot = float(np.mean([100.0 * r["ss_in"] / r["ss_tot"] for r in recs]))
        rc_tot = float(np.mean([100.0 * r["ss_rc"] / r["ss_tot"] for r in recs]))
        pr_tot = float(np.mean([100.0 * r["ss_pair_between"] / r["ss_tot"] for r in recs]))
        lo_w, hi_w = joint_bootstrap_ci(recs, dom_weights, rng)

        exp = EXPECTED_WITHIN_PAIR_INTER[name]
        assert abs(in_w - exp) <= 0.2, f"Mismatch for {name}: got {in_w:.2f}%, expected {exp:.1f}%"

        if csv_name is not None:
            r2h = cell_all.loc[csv_name]
            rho = float(r2h["value"])
            rho_lo = float(r2h["lo"])
            rho_hi = float(r2h["hi"])
            rho_s0 = float(cell_sub0.loc[csv_name]["value"])
        else:
            rho = rho_lo = rho_hi = rho_s0 = np.nan

        print(
            f"{name:20s} | {pr_tot:5.1f} {rc_tot:7.1f} {in_tot:7.1f} || {rc_w:6.1f} {in_w:6.1f} [{lo_w:4.1f}, {hi_w:4.1f}] || "
            + (f"{rho:6.3f} [{rho_lo:5.3f}, {rho_hi:5.3f}]" if np.isfinite(rho) else "   ---")
        )
        ann_rows.append(
            f"  - {name}: total pair={pr_tot:.1f}%, row+col={rc_tot:.1f}%, pairwise={in_tot:.1f}% | "
            f"within-pair row+col={rc_w:.1f}%, pairwise={in_w:.1f}% [95% CI: {lo_w:.1f}, {hi_w:.1f}]"
            + (f" | Fig. 2h rho={rho:.3f} [{rho_lo:.3f}, {rho_hi:.3f}]" if np.isfinite(rho) else "")
        )
        results.append(
            dict(
                name=name, group=group, color=color, marker=marker,
                n_seeds=arr.shape[0],
                pr_tot=pr_tot, rc_tot=rc_tot, in_tot=in_tot,
                rc_w=rc_w, in_w=in_w, lo_w=lo_w, hi_w=hi_w,
                rho=rho, rho_lo=rho_lo, rho_hi=rho_hi, rho_s0=rho_s0,
            )
        )

    # Confirm Canonical split point estimates for transfer models
    fr_c, _ = load_tsu_test_frame(split="mega")
    er_c = p07.epi_rows(fr_c)
    sub_c = parse_pair_cols(fr_c.spine.loc[er_c])
    pairs_c, doms_c, d2i_c = build_pair_design(sub_c)
    canon_lines = []
    print(f"\n=== CANONICAL SPLIT VERIFICATION ({len(sub_c):,} doubles, {len(doms_c)} domains, {len(pairs_c)} site pairs) ===")
    for nm, k in [("ESM-MSR", "msrp0:epi"), ("Mutate Everything", "me2:epi"), ("ThermoMPNN-D", "tmpnnd:epi"), ("SPURS-multi", "spursm:epi")]:
        arr = to_seeds(fr_c.preds[k])[:, er_c]
        recs = [decompose_seed(arr[s], pairs_c, len(doms_c), d2i_c) for s in range(arr.shape[0])]
        in_w = float(np.mean([100.0 * r["ss_in"] / r["ss_within"] for r in recs]))
        rc_w = float(np.mean([100.0 * r["ss_rc"] / r["ss_within"] for r in recs]))
        in_t = float(np.mean([100.0 * r["ss_in"] / r["ss_tot"] for r in recs]))
        print(f"  {nm:20s}: within-pair Row+Col={rc_w:.1f}%, Inter={in_w:.1f}%, total Inter={in_t:.1f}%")
        canon_lines.append(f"  - {nm}: within-pair row+col={rc_w:.1f}%, pairwise={in_w:.1f}% (total pairwise={in_t:.1f}%)")

    # ---------------- Build 2-panel figure (no embedded title or caption) ----------------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(12.6, 5.25), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.24, 1.0], left=0.145, right=0.985, top=0.865, bottom=0.145, wspace=0.295)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ---------- Panel a: Horizontal 100% stacked bars ----------
    y_pos = [10.4, 9.0, 8.15, 7.3, 5.85, 5.0, 4.15, 3.3, 1.85, 1.0]
    bar_h = 0.66

    ax_a.axhspan(2.85, 6.32, facecolor="#f3f4f6", edgecolor="none", zorder=0)
    ax_a.axhline(9.72, color="#9ca3af", ls="--", lw=0.9, zorder=1)

    for res, y in zip(results, y_pos):
        is_ref = res["group"] == "ref"
        is_msr = res["name"] == "ESM-MSR"
        c_inter = "#4c1d95" if is_ref else "#6d28d9"
        c_add = "#e2e8f0" if is_ref else "#b7e4c7"
        ec_lw = 1.05 if is_msr else 0.5
        ec_col = "#111827" if is_msr else "#ffffff"

        ax_a.barh(y, res["in_w"], height=bar_h, left=0.0, color=c_inter, edgecolor=ec_col, lw=ec_lw, zorder=2)
        ax_a.barh(y, res["rc_w"], height=bar_h, left=res["in_w"], color=c_add, edgecolor=ec_col, lw=ec_lw, zorder=2)

        xerr_lo = max(0.0, res["in_w"] - res["lo_w"])
        xerr_hi = max(0.0, res["hi_w"] - res["in_w"])
        ax_a.errorbar(
            res["in_w"], y, xerr=[[xerr_lo], [xerr_hi]],
            fmt="none", ecolor="#111827", elinewidth=1.25, capsize=2.8, capthick=1.0, zorder=4
        )

        if res["in_w"] >= 14.0:
            ax_a.text(
                res["in_w"] * 0.5, y, f"{res['in_w']:.1f}%",
                ha="center", va="center", color="white", fontsize=8.3, fontweight="bold", zorder=5
            )
        else:
            tx = max(res["hi_w"], res["in_w"]) + 1.3
            ax_a.text(
                tx, y, f"{res['in_w']:.1f}%",
                ha="left", va="center", color="#4c1d95", fontsize=8.5,
                fontweight="bold" if is_msr or res["in_w"] < 2.0 else "semibold", zorder=5
            )

        add_color = "#334155" if is_ref else "#14532d"
        ax_a.text(
            98.6, y, f"{res['rc_w']:.1f}%",
            ha="right", va="center", color=add_color, fontsize=8.2,
            fontweight="bold" if is_msr or res["in_w"] < 2.0 else "normal", zorder=5
        )

    y_msr = y_pos[4]
    ax_a.add_patch(Rectangle((0, y_msr - bar_h / 2), 100.0, bar_h, fill=False, ec="#111827", lw=1.15, zorder=3.5))

    ax_a.set_yticks(y_pos)
    ytick_labels = ax_a.set_yticklabels([r["name"] for r in results], fontsize=9.4)
    ytick_labels[0].set_fontweight("bold")
    ytick_labels[0].set_color("#3b0764")
    ytick_labels[4].set_fontweight("bold")

    group_spans = [
        ("Ref.", 10.4, 10.4, "#4c1d95"),
        ("0-shot", 7.3, 9.0, "#4b5563"),
        ("Transfer", 3.3, 5.85, "#111827"),
        ("Sup.", 1.0, 1.85, "#4b5563"),
    ]
    for glabel, y0, y1, gcol in group_spans:
        ym = 0.5 * (y0 + y1)
        ax_a.text(101.8, ym, glabel, rotation=90, ha="left", va="center", fontsize=8.4, color=gcol, fontweight="bold")
        if glabel != "Ref.":
            ax_a.plot([100.9, 100.9], [y0 - 0.3, y1 + 0.3], color="#9ca3af", lw=0.9, clip_on=False)

    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0.35, 11.05)
    ax_a.set_xticks([0, 20, 40, 60, 80, 100])
    ax_a.set_xlabel("Share of within-site-pair predicted epistasis variance (%)", fontsize=10.2, labelpad=6)
    ax_a.tick_params(axis="x", labelsize=9.1)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(axis="x", color="#e5e7eb", lw=0.6, zorder=0)
    ax_a.set_axisbelow(True)

    leg_a = [
        Patch(facecolor="#6d28d9", edgecolor="none", label=r"Genuine pairwise interaction ($\gamma_{ab}$)"),
        Patch(facecolor="#b7e4c7", edgecolor="#65a37e", lw=0.6, label=r"Additive row + column ($\alpha_a + \beta_b$)"),
    ]
    ax_a.legend(
        handles=leg_a, loc="lower center", bbox_to_anchor=(0.50, 1.02),
        ncol=2, frameon=False, fontsize=8.9, handlelength=1.15, handletextpad=0.45, columnspacing=1.2
    )

    # ---------- Panel b: Pairwise variance share vs Main Fig. 2h interaction rho ----------
    ax_b.axvspan(5.7, 9.3, facecolor="#ede9fe", edgecolor="none", zorder=0)
    ax_b.axvline(5.7, color="#8b5cf6", ls=":", lw=0.85, zorder=1)
    ax_b.axvline(9.3, color="#8b5cf6", ls=":", lw=0.85, zorder=1)
    ax_b.text(
        7.5, 0.483, "Est. noise-free\nbiological range\n(5.7–9.3%)",
        ha="center", va="top", fontsize=7.5, color="#5b21b6", linespacing=1.12,
        bbox=dict(boxstyle="round,pad=0.22", fc="#f5f3ff", ec="#c4b5fd", lw=0.6, alpha=0.95),
        zorder=7
    )

    ax_b.add_patch(Rectangle(
        (-0.5, 0.008), 3.3, 0.118, facecolor="#f8fafc", edgecolor="#cbd5e1",
        ls="--", lw=0.85, zorder=1
    ))

    model_results = [r for r in results if r["group"] != "ref"]
    for r in model_results:
        is_msr = r["name"] == "ESM-MSR"
        xerr = [[max(0.0, r["in_w"] - r["lo_w"])], [max(0.0, r["hi_w"] - r["in_w"])]]
        yerr = [[max(0.0, r["rho"] - r["rho_lo"])], [max(0.0, r["rho_hi"] - r["rho"])]]
        ax_b.errorbar(
            r["in_w"], r["rho"], xerr=xerr, yerr=yerr,
            fmt="none", ecolor=r["color"], elinewidth=1.25 if is_msr else 1.05,
            alpha=0.72, capsize=2.2, capthick=0.85, zorder=3
        )
        ax_b.scatter(
            r["in_w"], r["rho"],
            s=88 if is_msr else 62, marker=r["marker"],
            color=r["color"], edgecolor="white", linewidth=0.9, zorder=5
        )

    label_specs = {
        "ESM-MSR":           ((11.0, 0.376), "left",   "center", True,  "ESM-MSR\n(ρ = 0.351; 8.3%)"),
        "Mutate Everything": ((10.6, 0.162), "left",   "center", True,  "Mutate Everything\n(5.4%)"),
        "ThermoMPNN-D":      ((4.2,  0.030), "left",   "center", True,  "ThermoMPNN-D (0.8%)"),
        "SPURS-multi":       ((4.2,  0.088), "left",   "center", True,  "SPURS-multi (1.3%)"),
        "ESM3-small-open":   ((22.6, 0.320), "left",   "bottom", True,  "ESM3-small-open"),
        "ProteinMPNN":       ((30.2, 0.270), "center", "bottom", True,  "ProteinMPNN"),
        "ProSST":            ((34.2, 0.215), "center", "bottom", True,  "ProSST"),
        "GeoDDG-3D":         ((23.4, 0.048), "center", "top",    True,  "GeoDDG-3D"),
        "Rosetta":           ((33.5, 0.042), "center", "top",    True,  "Rosetta"),
    }
    for r in model_results:
        xytext, ha, va, use_arr, txt = label_specs[r["name"]]
        is_msr = r["name"] == "ESM-MSR"
        ap = dict(arrowstyle="-", color="#9ca3af", lw=0.75, shrinkA=2, shrinkB=5) if use_arr else None
        ax_b.annotate(
            txt, xy=(r["in_w"], r["rho"]), xytext=xytext,
            ha=ha, va=va, fontsize=8.1 if not is_msr else 8.4,
            fontweight="bold" if is_msr else "normal",
            color="#111827" if is_msr else "#1f2937",
            arrowprops=ap, zorder=6
        )

    leg_b = [
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#4b5563", markeredgecolor="white", markersize=7.2, label="0-shot"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#111827", markeredgecolor="white", markersize=6.8, label="Transfer"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#4b5563", markeredgecolor="white", markersize=6.8, label="Sup."),
    ]
    ax_b.legend(
        handles=leg_b, loc="upper right", bbox_to_anchor=(0.99, 0.99),
        frameon=True, facecolor="white", edgecolor="#e5e7eb",
        fontsize=8.2, handletextpad=0.35, borderpad=0.35, labelspacing=0.25
    )

    ax_b.set_xlim(-1.0, 40.2)
    ax_b.set_ylim(-0.005, 0.495)
    ax_b.set_xticks([0, 5, 10, 15, 20, 25, 30, 35, 40])
    ax_b.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax_b.set_xlabel("Within-pair genuine pairwise interaction variance (%)", fontsize=10.2, labelpad=6)
    ax_b.set_ylabel("Mutant-pair interaction ρ (Main Fig. 2h)", fontsize=10.2, labelpad=5)
    ax_b.tick_params(labelsize=9.1)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(color="#e5e7eb", lw=0.6, zorder=0)
    ax_b.set_axisbelow(True)

    fig.text(0.012, 0.955, "a", fontsize=14.5, fontweight="bold", ha="left", va="top")
    fig.text(0.575, 0.955, "b", fontsize=14.5, fontweight="bold", ha="left", va="top")

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    plt.close(fig)

    OUT_ANN.parent.mkdir(parents=True, exist_ok=True)
    ann_text = "\n".join([
        "Supplementary Figure — Two-way OLS variance decomposition of raw predicted epistasis",
        "======================================================================================",
        "",
        "Dataset: Homology-Restricted MegaScale test doubles with both constituent singles measured",
        f"(n = {len(sub):,} doubles across {n_dom} domains and {len(pairs)} site pairs; seed-averaged for multi-seed models).",
        "Model predictions use raw deployed cross-view epistasis (ddG_AB - ddG_A - ddG_B) without floor smoothing,",
        "decomposed within each site pair as M_ab = mu_ij + alpha_a + beta_b + gamma_ab via exact two-way OLS.",
        "",
        "a. Horizontal 100% stacked bar decomposition of within-site-pair variance into genuine both-identity-dependent",
        "   pairwise interactions (gamma_ab, purple) versus additive row-plus-column partner main effects",
        "   (alpha_a + beta_b, green). Error bars show 95% confidence intervals from a joint domain x replicate",
        "   multinomial bootstrap (B = 1,000, seed 42; domains shared across models, seeds resampled independently).",
        "",
        "b. Within-pair genuine pairwise interaction variance share (%) plotted against double-centered mutant-pair",
        "   interaction Spearman's rho from Main Fig. 2h (unlinked latent scale, all doubles; 95% joint bootstrap",
        "   crosshairs). The shaded purple band (5.7-9.3% within-pair; 2.4-4.1% total variance) marks the estimated",
        "   noise-free experimental biological pairwise range after subtracting 3.4-5.1% total-variance assay noise",
        "   (trypsin/chymotrypsin split-half reliability and sigma = 0.20 kcal/mol replicate error) from measured",
        "   delta-delta-delta-G (15.5% raw within-pair / 7.5% total).",
        "",
        "Homology-Restricted test results (all 45 site pairs):",
        *ann_rows,
        "",
        f"Canonical MegaScale split verification ({len(sub_c):,} doubles, {len(doms_c)} domains, {len(pairs_c)} site pairs):",
        *canon_lines,
        "",
    ])
    OUT_ANN.write_text(ann_text, encoding="utf-8")
    print(f"\nSaved:\n  {OUT_PNG}\n  {OUT_ANN}")


if __name__ == "__main__":
    main()
