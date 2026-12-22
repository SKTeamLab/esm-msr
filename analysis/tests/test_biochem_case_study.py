"""Unit tests for the resurrected biochemical residue/pair/epistasis case study."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
import pytest

_ANALYSIS_DIR = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _ANALYSIS_DIR / "scripts"
_REPO_ROOT = _ANALYSIS_DIR.parent
for _p in (str(_REPO_ROOT / "src"), str(_ANALYSIS_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_biochem_case_study_figures as fig_mod  # noqa: E402
import run_biochem_case_study_screen as scr_mod  # noqa: E402
from msr_analysis.paths import TSUBOYAMA_PDB_DIR  # noqa: E402


def test_ala_cycle_target():
    assert scr_mod.ala_cycle_target("A") == "G"
    for aa in scr_mod.AA_ORDER:
        if aa != "A":
            assert scr_mod.ala_cycle_target(aa) == "A"


def test_2d1u_table_invariants_if_pdb_present():
    pdb_path = Path(os.environ.get("MSR_2D1U_PDB", TSUBOYAMA_PDB_DIR / "2D1U.pdb")).expanduser()
    if not pdb_path.is_file():
        pytest.skip("2D1U.pdb not available locally")
    df = scr_mod.build_2d1u_table(pdb_path)
    singles = df[~df["is_double"]]
    doubles = df[df["is_double"]]
    assert len(singles) == 72 * 19
    assert (doubles["dist"] <= 8.0).sum() == 660 * 361
    assert doubles["is_ala_cycle"].sum() == 72 * 71 // 2 - 71  # 2,485 non-adjacent pairs
    dist_samp = doubles[doubles["is_dist_sample"]]
    pair_counts = dist_samp.groupby(["pos1", "pos2"]).size()
    assert len(pair_counts) == 2485
    assert (pair_counts == 20).all()
    assert not df["mut_type"].duplicated().any()


def _make_synthetic_data():
    rng = np.random.default_rng(7)
    aas = fig_mod.ORDERED_AAS
    s_rows = []
    for i, wt in enumerate(aas):
        for mt in aas:
            if wt == mt:
                continue
            s_rows.append({"wt1": wt, "pos1": i + 1, "mut1": mt, "score": float(rng.normal(-0.5, 0.7))})
    df_s = pd.DataFrame(s_rows)

    d_rows = []
    for i in range(20):
        for j in range(i + 2, 20):
            dist = float(rng.uniform(3.2, 22.0))
            for k in range(3):
                m1 = aas[(i + k) % 20]
                m2 = aas[(j + k) % 20]
                if m1 == aas[i]:
                    m1 = aas[(i + k + 1) % 20]
                if m2 == aas[j]:
                    m2 = aas[(j + k + 1) % 20]
                d_rows.append({
                    "wt1": aas[i], "pos1": i + 1, "mut1": m1,
                    "wt2": aas[j], "pos2": j + 1, "mut2": m2,
                    "dist": dist,
                    "is_double": True,
                    "score": float(rng.normal(0.0, 0.8 / max(dist / 4.0, 1.0))),
                })
    df_d = pd.DataFrame(d_rows)
    return df_s, df_d


def test_plotting_primitives_cpu():
    df_s, df_d = _make_synthetic_data()

    mat = fig_mod.aggregate_transition_matrix(df_s, "score")
    assert mat.shape == (20, 20)
    assert list(mat.index) == fig_mod.ORDERED_AAS
    assert list(mat.columns) == fig_mod.ORDERED_AAS
    for aa in fig_mod.ORDERED_AAS:
        assert np.isnan(mat.loc[aa, aa])

    agg_wt, _, _ = fig_mod.aggregate_preference_pairs(df_d, "score", use_wt=True, max_dist=8.0, normalize=True)
    agg_mt, _, _ = fig_mod.aggregate_preference_pairs(df_d, "score", use_wt=False, max_dist=None, normalize=False)
    assert not agg_wt.empty and not agg_mt.empty
    assert "plot_score" in agg_wt.columns and "pair_count" in agg_wt.columns

    cmap = fig_mod._make_zero_anchored_rdbu(-3.0, 1.0)
    assert np.allclose(cmap(0.75), plt.get_cmap("RdBu")(0.5), atol=1e-2)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig_mod.draw_transition_matrix(axes[0], df_s, "score", panel_label="a")
    fig_mod.draw_transition_matrix(axes[1], None, None, mat_override=mat * 0.2, panel_label="b")
    agg_ring = fig_mod.draw_preference_ring(
        axes[2],
        df_d,
        "score",
        use_wt=True,
        max_dist=8.0,
        normalize=False,
        vmin=-0.5,
        vmax=0.5,
        cbar_ticks=[-0.5, -0.25, 0.0, 0.25, 0.5],
        panel_label="c",
    )
    plt.close(fig)

    # Verify min-max log line-width scaling maps min_count -> min_lw (0.45) and max_count -> max_lw (3.6)
    # even when min_count >> 1.
    df_high_cnt = pd.concat([df_d.assign(score=df_d["score"] + 0.01 * k) for k in range(10)], ignore_index=True)
    # Make one AA pair much more frequent than others so min_count != max_count and min_count >= 10
    extra = df_high_cnt.head(50).copy()
    extra["wt1"] = fig_mod.ORDERED_AAS[0]
    extra["wt2"] = fig_mod.ORDERED_AAS[2]
    df_high_cnt = pd.concat([df_high_cnt, extra], ignore_index=True)
    fig_hw, ax_hw = plt.subplots(1, 1, figsize=(5, 5))
    agg_hw = fig_mod.draw_preference_ring(
        ax_hw,
        df_high_cnt,
        "score",
        use_wt=True,
        max_dist=None,
        normalize=False,
        min_lw=0.45,
        max_lw=3.6,
    )
    plt.close(fig_hw)
    assert agg_hw["pair_count"].min() >= 10
    min_row = agg_hw.loc[agg_hw["pair_count"].idxmin()]
    max_row = agg_hw.loc[agg_hw["pair_count"].idxmax()]
    assert np.isclose(min_row["lw"], 0.45, atol=1e-6)
    assert np.isclose(max_row["lw"], 3.6, atol=1e-6)

    fig_d = plt.figure(figsize=(6, 5))
    gs = GridSpec(1, 1, figure=fig_d)
    stats = fig_mod.draw_distance_decay(fig_d, gs[0, 0], df_d, "score", panel_label="a")
    plt.close(fig_d)
    assert stats["n"] == len(df_d)
    assert np.isfinite(stats["rho_abs_dist"])

    # Smoke-test MegaScale train vs. test distance & sat.-corrected epistasis plotter
    rng = np.random.default_rng(19)
    tt_rows = []
    for sp, n_dom, d_hi in [("train", 4, 14.0), ("test", 3, 6.8)]:
        for dom_i in range(n_dom):
            for p1 in range(1, 5):
                for p2 in range(p1 + 2, 7):
                    dist = float(rng.uniform(2.5, d_hi))
                    for k in range(8):
                        r_sc = float(rng.normal(0.0, 0.5))
                        tt_rows.append({
                            "split": sp,
                            "WT_name": f"{sp}_{dom_i}.pdb",
                            "p1": p1,
                            "p2": p2,
                            "dist": dist,
                            "dddG": r_sc + 0.85,
                            "dddG_satcorr": r_sc,
                        })
    df_tt = pd.DataFrame(tt_rows)
    fig_tt, st_tt = fig_mod.draw_megascale_train_test_distributions(df_tt)
    plt.close(fig_tt)
    assert st_tt["n_train"] > 0 and st_tt["n_test"] > 0
    assert st_tt["dist_max_test"] < 8.0
