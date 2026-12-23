#!/usr/bin/env python3
"""Generate SI Table S0d: Controlled length-scaling memory/runtime benchmarks (Main Fig. 5c-e)
and full-benchmark tracked RTX A4500 wall-clock hours.

Reads (via ``msr_analysis.paths.MSR_ROOT`` / ``REF_DIR`` with ``MSR_*`` env overrides):
  - ``<MSR_ROOT>/size_scaling_a4500/``
  - ``<MSR_ROOT>/size_scaling_halfstep_95/``
  - ``<MSR_ROOT>/rosetta_empirical_runtimes.csv``
  - ``analysis/reference/inference_resources_a4500.csv``
  - ``analysis/reference/leak_audit_structure_homology.csv``
  - ``analysis/reference/unistab/pgym_scaling_{probe.csv,summary.json}``

Writes:
  - analysis/results/00_supplementary_figs/tables/table_S0d_resource_scaling.tex
  - analysis/results/00_supplementary_figs/source_data/_table_S0d_resource_scaling.csv
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(WORKTREE_ROOT / "src"), str(WORKTREE_ROOT / "analysis"), str(WORKTREE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analysis.scoring.plot_size_scaling import (
    compute_dual_per_variant_ms,
    compute_vram_fits,
    load_all,
    load_rosetta_empirical,
    load_vram_ext,
)
from analysis.scripts._si_table_conventions import (
    MISSING_NA,
    MISSING_NE,
    REF_DIR,
    SUPP_SRC,
    TABLES_DIR,
    model_group,
    render_table,
)
from msr_analysis.paths import MSR_ROOT, atomic_to_csv, atomic_write_text

SIZE_SCALING_DIR = Path(os.environ.get("MSR_SIZE_SCALING_DIR", MSR_ROOT / "size_scaling_a4500")).expanduser()
HALFSTEP_DIR = Path(os.environ.get("MSR_HALFSTEP_DIR", MSR_ROOT / "size_scaling_halfstep_95")).expanduser()
ROSETTA_CSV = Path(os.environ.get("MSR_ROSETTA_RUNTIMES_CSV", MSR_ROOT / "rosetta_empirical_runtimes.csv")).expanduser()
A4500_BENCH_CSV = REF_DIR / "inference_resources_a4500.csv"
STRUCT_HOM_CSV = REF_DIR / "leak_audit_structure_homology.csv"
UNISTAB_SCALING_DIR = Path(os.environ.get("MSR_UNISTAB_SCALING_DIR", REF_DIR / "unistab")).expanduser()
UNISTAB_PROBE_CSV = UNISTAB_SCALING_DIR / "pgym_scaling_probe.csv"
UNISTAB_SUM_JSON = UNISTAB_SCALING_DIR / "pgym_scaling_summary.json"


def fmt_int_tex(n: int) -> str:
    return f"{int(n):,}".replace(",", "{,}")


def fmt_time(sec: float | None, *, cap_24h: bool = False, missing: str = MISSING_NA) -> str:
    if sec is None or (isinstance(sec, float) and not math.isfinite(sec)):
        return missing
    s = float(sec)
    if cap_24h and s > 86400.0:
        return r'$>24$ h'
    if s < 1.0:
        return f'{s * 1000.0:.0f} ms'
    if s < 60.0:
        return f'{s:.1f} s'
    if s < 3600.0:
        return f'{s / 60.0:.1f} m'
    if s < 86400.0:
        return f'{s / 3600.0:.1f} h'
    if s < 86400.0 * 30.0:
        return f'{s / 86400.0:.1f} d'
    return f'{s / (86400.0 * 30.0):.1f} mo'


def fmt_gb(v: float | None, *, missing: str = MISSING_NA) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return missing
    return f'{float(v):.2f}'


def fmt_lmax(v: float | None, *, missing: str = MISSING_NA) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return missing
    iv = int(round(float(v)))
    if iv >= 100000:
        return f'{int(round(iv / 1000.0)):,}k'
    return f'{iv:,}'


def main() -> None:
    df = load_all(SIZE_SCALING_DIR)
    df_ext = load_vram_ext(HALFSTEP_DIR) if HALFSTEP_DIR.exists() else pd.DataFrame()
    ros_per_pdb, ros_binned = load_rosetta_empirical(ROSETTA_CSV)

    # Fit L_max tiers for every VRAM/RAM family using plot_size_scaling.compute_vram_fits
    fam_specs = [
        {"key": "esm_msr_wt", "mem_col": "vram_min_alloc_gb", "label": "ESM-MSR GPU"},
        {"key": "esm_msr_wt_cpu", "mem_col": "ram_rss_peak_gb", "label": "ESM-MSR CPU"},
        {"key": "esmc600m_msr_wt", "mem_col": "vram_min_alloc_gb", "label": "ESMC-600M-MSR"},
        {"key": "esmc6b_msr_wt", "mem_col": "vram_min_alloc_gb", "label": "ESMC-6B-MSR"},
        {"key": "proteinmpnn", "mem_col": "vram_min_alloc_gb", "label": "ProteinMPNN"},
        {"key": "prosst", "mem_col": "vram_min_alloc_gb", "label": "ProSST"},
        {"key": "me_st2", "mem_col": "vram_min_alloc_gb", "label": "Mutate Everything"},
        {"key": "thermompnn_d", "mem_col": "vram_min_alloc_gb", "label": "ThermoMPNN"},
        {"key": "spurs_single", "mem_col": "vram_min_alloc_gb", "label": "SPURS"},
        {"key": "geoddg", "mem_col": "vram_min_alloc_gb", "label": "GeoDDG-3D"},
    ]
    fits_list = compute_vram_fits(df, df_ext, families=fam_specs)
    fit_objs = {f["fam"]["key"]: f for f in fits_list}

    # Verify ESM-MSR Dual-view per-variant ms/var across L=32..1024 directly from measured data
    pv_df = compute_dual_per_variant_ms(df, "esm_msr_dual")
    pv_map = {int(r.seq_len): float(r.ms_per_var) for r in pv_df.itertuples(index=False)}
    pv_lens = (32, 64, 128, 256, 512, 1024)
    for req_l in pv_lens:
        if req_l not in pv_map:
            raise KeyError(f"Missing ESM-MSR Dual-view per-variant timing at L={req_l} in {SIZE_SCALING_DIR}")

    # Load UniStab probe & projection summary
    u_probe = pd.read_csv(UNISTAB_PROBE_CSV)
    u_sum = json.load(open(UNISTAB_SUM_JSON, encoding="utf-8"))
    u_hw = u_sum["hardware"]
    u_nat = u_sum["projections"]["native_mode"]

    def _get_val(mkey: str, seq_len: int, col: str) -> float | None:
        sub = df[(df["model"] == mkey) & (df["seq_len"] == seq_len) & (df["status"] == "ok")]
        if sub.empty or col not in sub.columns:
            return None
        v = sub[col].iloc[0]
        return None if pd.isna(v) else float(v)

    def _get_double_str(mkey: str, seq_len: int) -> str:
        sub = df[(df["model"] == mkey) & (df["seq_len"] == seq_len) & (df["status"] == "ok")]
        if sub.empty:
            return MISSING_NA
        row = sub.iloc[0]
        dc = row.get("double_capable", False)
        if pd.isna(dc) or not bool(dc):
            return MISSING_NA
        di = row.get("double_impractical", False)
        if pd.notna(di) and bool(di):
            return r'$>24$ h'
        val = row.get("double_screen_s", np.nan)
        if pd.isna(val):
            return r'$>24$ h' if str(row.get("double_screen_method", "")).startswith("impractical") else MISSING_NA
        return fmt_time(float(val), cap_24h=True)

    def _format_lmax_tiers(fit_key: str) -> tuple[str, str, str, str]:
        """Return (16 GB, 24 GB, 32 GB, 40 GB) L_max strings derived strictly from df/df_ext fit."""
        fobj = fit_objs.get(fit_key)
        if fobj is None:
            return (MISSING_NA, MISSING_NA, MISSING_NA, MISSING_NA)
        L_all = fobj["L_all"]
        V_all = fobj["V_all"]
        max_L_ok = int(round(float(L_all[-1])))
        max_V_ok = float(V_all[-1])
        sub_m = df[df["model"] == fit_key]
        has_oom = bool(sub_m["status"].astype(str).str.lower().str.contains("oom").any())
        has_non_oom_err = bool((sub_m["status"] != "ok").any()) and not has_oom
        # If testing terminated on a non-OOM format error well below memory limits (e.g. GeoDDG-3D PDBIOException),
        # report the verified empirical lower bound (>max_L_ok) rather than an unconstrained extrapolation.
        if has_non_oom_err and max_V_ok < 10.0:
            lb = f"$>{fmt_int_tex(max_L_ok)}$"
            return (lb, lb, lb, lb)
        tiers = fobj["tier_L"]
        return (
            fmt_lmax(tiers.get(16)),
            fmt_lmax(tiers.get(24)),
            fmt_lmax(tiers.get(32)),
            fmt_lmax(tiers.get(40)),
        )

    # Panel A row specifications (strict 6-group order)
    panel_a_specs = [
        # Group 1: ESM-MSR
        ("ESM-MSR", "ESM-MSR (WT-view)", "esm_msr_wt", "esm_msr_wt", "vram_min_alloc_gb"),
        ("ESM-MSR", "ESM-MSR (WT-view, 6-CPU)", "esm_msr_wt_cpu", "esm_msr_wt_cpu", "ram_rss_peak_gb"),
        ("ESM-MSR", "ESM-MSR (Dual-view)", "esm_msr_dual", "esm_msr_wt", "vram_min_alloc_gb"),
        ("ESM-MSR", "ESM-MSR (indep. mask.)", "esm_msr_indep", "esm_msr_wt", "vram_min_alloc_gb"),
        ("ESM-MSR", "ESM-MSR (masked marg.)", "esm_msr_marg", "esm_msr_wt", "vram_min_alloc_gb"),
        # Group 2: ESMC-MSR
        ("ESMC-600M-MSR", "ESMC-600M-MSR (WT-view)", "esmc600m_msr_wt", "esmc600m_msr_wt", "vram_min_alloc_gb"),
        ("ESMC-600M-MSR", "ESMC-600M-MSR (Dual-view)", "esmc600m_msr_dual", "esmc600m_msr_wt", "vram_min_alloc_gb"),
        ("ESMC-6B-MSR", "ESMC-6B-MSR (WT-view)", "esmc6b_msr_wt", "esmc6b_msr_wt", "vram_min_alloc_gb"),
        ("ESMC-6B-MSR", "ESMC-6B-MSR (Dual-view)", "esmc6b_msr_dual", "esmc6b_msr_wt", "vram_min_alloc_gb"),
        # Group 4: Other zero-shot models
        ("ProteinMPNN", "ProteinMPNN", "proteinmpnn", "proteinmpnn", "vram_min_alloc_gb"),
        ("ProSST", "ProSST", "prosst", "prosst", "vram_min_alloc_gb"),
        # Group 5: Other transfer learning models
        ("Mutate Everything", "Mutate Everything (Stage 1)", "me_st1", "me_st2", "vram_min_alloc_gb"),
        ("Mutate Everything", "Mutate Everything (Stage 2)", "me_st2", "me_st2", "vram_min_alloc_gb"),
        ("ThermoMPNN", "ThermoMPNN", "thermompnn_single", "thermompnn_d", "vram_min_alloc_gb"),
        ("ThermoMPNN-D", "ThermoMPNN-D", "thermompnn_d", "thermompnn_d", "vram_min_alloc_gb"),
        ("SPURS", "SPURS", "spurs_single", "spurs_single", "vram_min_alloc_gb"),
        ("SPURS-multi", "SPURS-multi", "spurs_multi", "spurs_single", "vram_min_alloc_gb"),
        # Group 6: All other models (GeoDDG-3D from A4500; UniStab & Rosetta added below)
        ("GeoDDG-3D", "GeoDDG-3D", "geoddg", "geoddg", "vram_min_alloc_gb"),
    ]

    RES_GROUPS = {
        1: "ESM-MSR",
        2: "ESMC-MSR",
        4: "Other zero-shot models",
        5: "Other transfer learning models",
        6: "All other models",
    }

    def _append_res_row(rows_list: list[str], prev_g: int | None, gkey: str, row_tex: str, n_cols: int) -> int:
        g = model_group(gkey)
        if g != prev_g:
            if prev_g is not None:
                rows_list.append(r'\midrule')
            if g in RES_GROUPS:
                rows_list.append(f'\\multicolumn{{{n_cols}}}{{@{{}}l}}{{\\textit{{{RES_GROUPS[g]}}}}} \\\\')
        rows_list.append(row_tex)
        return g

    n_cols_a = 12
    body_a: list[str] = []
    csv_records: list[dict] = []
    prev_g: int | None = None

    for gkey, disp, mkey, fit_key, mem_col in panel_a_specs:
        v128 = _get_val(mkey, 128, mem_col)
        v512 = _get_val(mkey, 512, mem_col)
        v1024 = _get_val(mkey, 1024, mem_col)
        l16_s, l24_s, l32_s, l40_s = _format_lmax_tiers(fit_key)

        t1_256 = _get_val(mkey, 256, "single_screen_s")
        t1_1024 = _get_val(mkey, 1024, "single_screen_s")
        t1_256_s = fmt_time(t1_256)
        t1_1024_s = fmt_time(t1_1024)
        t2_256_s = _get_double_str(mkey, 256)
        t2_1024_s = _get_double_str(mkey, 1024)

        cells = [
            disp,
            fmt_gb(v128), fmt_gb(v512), fmt_gb(v1024),
            l16_s, l24_s, l32_s, l40_s,
            t1_256_s, t1_1024_s, t2_256_s, t2_1024_s,
        ]
        prev_g = _append_res_row(body_a, prev_g, gkey, " & ".join(cells) + r" \\", n_cols_a)
        csv_records.append({
            "panel": "A_size_scaling",
            "model": disp,
            "mem_L128_gb": v128,
            "mem_L512_gb": v512,
            "mem_L1024_gb": v1024,
            "Lmax_16gb": l16_s,
            "Lmax_24gb": l24_s,
            "Lmax_32gb": l32_s,
            "Lmax_40gb": l40_s,
            "t1_L256": t1_256_s,
            "t1_L1024": t1_1024_s,
            "t2_L256": t2_256_s,
            "t2_L1024": t2_1024_s,
        })

    # UniStab derived strictly from u_probe and u_sum (standard inference mode)
    def _u_nearest(L_target: int) -> pd.Series:
        return u_probe.iloc[(u_probe["L"] - L_target).abs().argsort().iloc[0]]

    u_128 = _u_nearest(128)
    u_256 = _u_nearest(256)
    u_512 = _u_nearest(512)
    u_1024 = _u_nearest(1024)
    L_u128, L_u256, L_u512, L_u1024 = int(u_128["L"]), int(u_256["L"]), int(u_512["L"]), int(u_1024["L"])

    u_nat_max_ok, u_nat_min_oom = int(u_nat["max_ok_L"]), int(u_nat["min_oom_L"])
    u_nat_l24_s = f"{fmt_int_tex(u_nat_max_ok)}--{fmt_int_tex(u_nat_min_oom - 1)}"

    u_nat_1mut_256 = 19.0 * float(L_u256) * float(u_256["native_ms_per_mut"]) / 1000.0
    u_nat_v1024 = (
        f"{float(u_1024['native_peak_alloc_gb']):.2f}"
        if str(u_1024["native_status"]) == "ok"
        else "OOM"
    )
    u_nat_t1_1024 = (
        fmt_time(19.0 * float(L_u1024) * float(u_1024["native_ms_per_mut"]) / 1000.0)
        if str(u_1024["native_status"]) == "ok"
        else "OOM"
    )

    # Exact double-mutant feasibility check for UniStab (all 361*L*(L-1)/2 pairs)
    u_nat_2mut_256_s = fmt_time(361.0 * L_u256 * (L_u256 - 1) / 2.0 * float(u_256["native_ms_per_mut"]) / 1000.0, cap_24h=True)
    u_nat_2mut_1024_s = r'$>24$ h' if str(u_1024["native_status"]) != "ok" else fmt_time(
        361.0 * L_u1024 * (L_u1024 - 1) / 2.0 * float(u_1024["native_ms_per_mut"]) / 1000.0, cap_24h=True
    )

    for disp, v128_u, v512_u, v1024_u, l24_s, t1_256_s, t1_1024_s, t2_256_s, t2_1024_s in [
        (
            r"UniStab$^\ddagger$",
            f"{float(u_128['native_peak_alloc_gb']):.2f}",
            f"{float(u_512['native_peak_alloc_gb']):.2f}",
            u_nat_v1024,
            u_nat_l24_s,
            fmt_time(u_nat_1mut_256),
            u_nat_t1_1024,
            u_nat_2mut_256_s,
            u_nat_2mut_1024_s,
        ),
    ]:
        cells = [
            disp, v128_u, v512_u, v1024_u,
            MISSING_NE, l24_s, MISSING_NE, MISSING_NE,
            t1_256_s, t1_1024_s, t2_256_s, t2_1024_s,
        ]
        prev_g = _append_res_row(body_a, prev_g, "UniStab", " & ".join(cells) + r" \\", n_cols_a)
        csv_records.append({
            "panel": "A_size_scaling",
            "model": disp,
            "mem_L128_gb": v128_u,
            "mem_L512_gb": v512_u,
            "mem_L1024_gb": v1024_u,
            "Lmax_16gb": MISSING_NE,
            "Lmax_24gb": l24_s,
            "Lmax_32gb": MISSING_NE,
            "Lmax_40gb": MISSING_NE,
            "t1_L256": t1_256_s,
            "t1_L1024": t1_1024_s,
            "t2_L256": t2_256_s,
            "t2_L1024": t2_1024_s,
        })

    # Rosetta (6-core CPU empirical estimate across all PDBs in rosetta_empirical_runtimes.csv)
    n_ros_pdbs = int(len(ros_per_pdb))
    ros_256_sub = ros_per_pdb[(ros_per_pdb["L"] >= 200) & (ros_per_pdb["L"] <= 320)]
    ros_t1_256 = float(ros_256_sub["single_6cpu_s"].median()) if not ros_256_sub.empty else float(ros_binned.iloc[4]["single_6cpu_s"])
    ros_t2_256 = float(ros_256_sub["double_6cpu_s"].median()) if not ros_256_sub.empty else float(ros_binned.iloc[4]["double_6cpu_s"])
    ros_t2_256_s = fmt_time(ros_t2_256, cap_24h=True)
    ros_cells = [
        r"Rosetta (6-CPU est.)$^\dagger$",
        MISSING_NA, MISSING_NA, MISSING_NA,
        MISSING_NA, MISSING_NA, MISSING_NA, MISSING_NA,
        fmt_time(ros_t1_256), MISSING_NE, ros_t2_256_s, r'$>24$ h',
    ]
    prev_g = _append_res_row(body_a, prev_g, "Rosetta", " & ".join(ros_cells) + r" \\", n_cols_a)
    csv_records.append({
        "panel": "A_size_scaling",
        "model": "Rosetta (6-CPU est.)",
        "t1_L256": fmt_time(ros_t1_256),
        "t1_L1024": MISSING_NE,
        "t2_L256": ros_t2_256_s,
        "t2_L1024": ">24 h",
    })

    header_a = [
        r' & \multicolumn{3}{c}{Peak VRAM/RAM ($B=1$, GB)} & \multicolumn{4}{c}{Est.\ $L_{\max}$ (aa)} & \multicolumn{2}{c}{1-mut ($19L$)} & \multicolumn{2}{c}{2-mut ($180.5\,L(L{-}1)$)} \\',
        r'\cmidrule(lr){2-4}\cmidrule(lr){5-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}',
        r'Model & $128$ & $512$ & $1{,}024$ & 16 GB & 24 GB & 32 GB & 40 GB & $L{=}256$ & $L{=}1{,}024$ & $L{=}256$ & $L{=}1{,}024$ \\',
    ]

    k_nat_ok = u_probe.loc[u_probe["native_status"] == "ok", "k_native"]
    u_gpu_name = str(u_hw["gpu_name"])
    u_vram_tier = int(round(float(u_hw["vram_gb"])))
    u_dtype = str(u_hw["dtype_tag"])
    u_k_nat_min, u_k_nat_max = int(k_nat_ok.min()), int(k_nat_ok.max())

    pv_vals_str = ", ".join(f"{pv_map[L]:.2f}" for L in pv_lens[:-1]) + f", and {pv_map[pv_lens[-1]]:.2f}"
    cap_a = (
        r'Length-scaling peak $B=1$ memory (GPU VRAM, or host RAM RSS for 6-core CPU \texttt{float32} ESM-MSR), '
        r'quadratic-extrapolated $L_{\max}$ at 16--40 GB (GPU VRAM, or host RAM for 6-CPU ESM-MSR; final three points incl.\ RTX 5090 32 GB next-step/half-step probes: $L=2{,}048$ for ESM-MSR GPU and 95\%-cap probes for baselines), '
        r'and exhaustive single- ($19L$) and double-mutant ($361\,L(L{-}1)/2$) screening times on an RTX A4500 (20 GB) (Main Fig.~5c--e). '
        f'ESM-MSR (Dual-view) per-variant cost is {pv_vals_str} ms/variant '
        f'at $L={pv_lens[0]}$--${fmt_int_tex(pv_lens[-1])}$ '
        f'({pv_map[256]:.1f} s / {pv_map[1024] / 60.0:.1f} min per 1{{,}}000 doubles at $L=256$ / $1{{,}}024$). '
        f'$^\\ddagger$UniStab: {u_gpu_name} ({u_vram_tier} GB, \\texttt{{{u_dtype}}}, $k={u_k_nat_min}$--${u_k_nat_max}$) '
        f'at nearest lengths $L={L_u128}, {L_u256}, {L_u512}, {L_u1024}$ '
        f'(OOM at $L={fmt_int_tex(u_nat_min_oom)}$). '
        f'$^\\dagger$Rosetta: 3-iteration Cartesian $\\Delta\\Delta G$ medians across {n_ros_pdbs} PDBs scaled to 6 CPU cores ($200\\le L\\le 320$ for $L=256$). '
        r'\texttt{---} = inapplicable (single-only/additive on 2-mut, or Rosetta without $L_{\max}$ memory scaling); \texttt{n.e.} = not evaluated; $>24$ h = exceeds cap.'
    )

    tex_a = render_table(
        caption_title="Controlled Length-Scaling Memory Footprint, Capacity Limits, and Mutational Screening Runtimes (Main Fig. 5c--e)",
        caption_body=cap_a,
        label="tab:si_resource_scaling",
        col_spec="lrrrrrrrrrrr",
        header_lines=header_a,
        body_rows=body_a,
        use_resizebox=True,
        fontsize=r'\footnotesize',
        tabcolsep='3.5pt',
    )

    # -------------------------------------------------------------------------
    # Panel B: Full-Benchmark Tracked RTX A4500 Hours (inference_resources_a4500.csv)
    # -------------------------------------------------------------------------
    ir = pd.read_csv(A4500_BENCH_CSV)
    ir_by_lbl = {str(r.label): r for r in ir.itertuples(index=False)}

    wt_lbl = "esm_msr_wt_s1" if "esm_msr_wt_s1" in ir_by_lbl else "esm_msr_final_p0_wt_s1"
    dual_lbl = "esm_msr_dual_s1" if "esm_msr_dual_s1" in ir_by_lbl else "esm_msr_devel_s1"

    panel_b_specs = [
        ("ESM-MSR", "ESM-MSR (WT-view)", wt_lbl),
        ("ESM-MSR", "ESM-MSR (Dual-view)", dual_lbl),
        ("ProteinMPNN", "ProteinMPNN", "proteinmpnn"),
        ("Mutate Everything", "Mutate Everything (Stage 2)", "me_st2_s1"),
        ("ThermoMPNN", "ThermoMPNN / -D", "thermompnn_s1"),
        ("SPURS", "SPURS / -multi", "spurs_retrain_s1"),
    ]

    n_cols_b = 10
    body_b: list[str] = []
    prev_gb: int | None = None

    def _fmt_h(v: float) -> str:
        if v < 0.01:
            return f'{v:.4f}'
        if v < 1.0:
            return f'{v:.3f}'
        return f'{v:.2f}'

    for gkey, disp, lbl in panel_b_specs:
        r = ir_by_lbl[lbl]
        n_fail = int(r.n_failed) if pd.notna(r.n_failed) else 0
        fail_s = "0" if n_fail == 0 else str(n_fail)
        cells = [
            disp,
            _fmt_h(float(r.tsuboyama_h)),
            _fmt_h(float(r.external_h)),
            _fmt_h(float(r.dms_h)),
            _fmt_h(float(r.domainome_h)),
            _fmt_h(float(r.proteingym_h)),
            _fmt_h(float(r.inference_h)),
            f"{float(r.ram_peak_gb):.2f}",
            f"{float(r.vram_device_peak_gb):.2f}",
            fail_s,
        ]
        prev_gb = _append_res_row(body_b, prev_gb, gkey, " & ".join(cells) + r" \\", n_cols_b)
        csv_records.append({
            "panel": "B_a4500_benchmark_hours",
            "model": disp,
            "tsuboyama_h": float(r.tsuboyama_h),
            "external_h": float(r.external_h),
            "dms_h": float(r.dms_h),
            "domainome_h": float(r.domainome_h),
            "proteingym_h": float(r.proteingym_h),
            "total_h": float(r.inference_h),
            "ram_peak_gb": float(r.ram_peak_gb),
            "vram_peak_gb": float(r.vram_device_peak_gb),
            "n_failed": n_fail,
        })

    # UniStab projected ProteinGym GPU-hours, VRAM, and OOM lower bounds derived strictly from u_sum
    u_nat_all = u_nat["cohorts"]["all_176"]
    u_nat_h_lo, u_nat_h_hi = float(u_nat_all["gpu_hours_loglog_interp"]), float(u_nat_all["gpu_hours_cubic_fit"])
    u_vram_str = f"{float(u_hw['vram_gb']):.2f}"
    u_nat_oom_lb = max(int(u_nat["n_oom"]), int(u_nat["cohorts"][">1000"]["assays"]))

    for disp, pg_str, oom_lb in [
        (r"UniStab (projected)$^\ddagger$", f"{u_nat_h_lo:,.0f}--{u_nat_h_hi:,.0f}", u_nat_oom_lb),
    ]:
        oom_str = rf"$\ge {oom_lb}$"
        cells = [
            disp, MISSING_NE, MISSING_NE, MISSING_NE, MISSING_NE,
            pg_str, MISSING_NE, MISSING_NE, u_vram_str, oom_str,
        ]
        prev_gb = _append_res_row(body_b, prev_gb, "UniStab", " & ".join(cells) + r" \\", n_cols_b)
        csv_records.append({
            "panel": "B_a4500_benchmark_hours",
            "model": disp,
            "proteingym_h": pg_str,
            "vram_peak_gb": float(u_hw["vram_gb"]),
            "n_failed": f">={oom_lb}",
        })

    header_b = [
        r'Model & Tsuboyama & External & DMS & Domainome & ProteinGym & Total & Peak RAM & Peak VRAM & Failed \\',
        r' & (h) & (h) & (h) & (h) & (h) & (h) & (GB) & (GB) & ($>20$ GB) \\',
    ]

    # Derive every Panel B caption number directly from shown ir rows, u_probe, u_sum, and struct_homology
    shown_lbls = {lbl for _, _, lbl in panel_b_specs}
    ir_shown = ir[ir["label"].astype(str).isin(shown_lbls)]
    n_tasks_min = int(ir_shown["n_proteins"].min())
    n_tasks_max = int(ir_shown["n_proteins"].max())
    wt_h = float(ir_by_lbl[wt_lbl].inference_h)
    dual_h = float(ir_by_lbl[dual_lbl].inference_h)
    speedup_x = int(round(dual_h / wt_h))

    msr_failed_ids = [s.strip() for s in str(ir_by_lbl[dual_lbl].failed).split(",") if s.strip()]
    me_failed_ids = [s.strip() for s in str(ir_by_lbl["me_st2_s1"].failed).split(",") if s.strip()]
    msr_genes = ", ".join(rf"\texttt{{{x.split('_')[0]}}}" for x in msr_failed_ids)
    me_genes = ", ".join(rf"\texttt{{{x.split('_')[0]}}}" for x in me_failed_ids)

    # Resolve scored structure lengths for ESM-MSR failed assays (u_probe structure lengths take priority over full UniProt seq_len)
    sh_df = pd.read_csv(STRUCT_HOM_CSV, usecols=["item_id", "seq_len"])
    sh_len_map = dict(zip(sh_df["item_id"].astype(str), sh_df["seq_len"].astype(int)))
    probe_len_map = {
        str(r.task_name).removeprefix("pg_"): int(r.L)
        for r in u_probe.itertuples(index=False)
    }
    fail_lens = [probe_len_map.get(fid, sh_len_map[fid]) for fid in msr_failed_ids]
    fail_l_min, fail_l_max = min(fail_lens), max(fail_lens)

    u_n_assays = int(u_nat_all["assays"])
    u_n_vars_m = float(u_nat_all["variants"]) / 1e6
    u_days_lo = int(round(min(float(u_nat_all["gpu_days_loglog_interp"]), float(u_nat_all["gpu_days_cubic_fit"]))))
    u_days_hi = int(round(max(float(u_nat_all["gpu_days_loglog_interp"]), float(u_nat_all["gpu_days_cubic_fit"]))))
    u_probe_n = int(len(u_probe))

    cap_b = (
        f'Single-seed end-to-end inference hours, peak host RAM, peak device VRAM, and OOM assay counts tracked on one '
        f'RTX A4500 (20 GB) across {fmt_int_tex(n_tasks_min)}--{fmt_int_tex(n_tasks_max)} protein tasks (\\texttt{{inference\\_resources\\_a4500.csv}}). '
        f'20 GB OOM failures occur only on extreme-length ProteinGym assays '
        f'(ESM-MSR: {msr_genes}, $L={fmt_int_tex(fail_l_min)}$--${fmt_int_tex(fail_l_max)}$, scored on 32--40 GB GPUs; '
        f'Mutate Everything: {me_genes}). '
        f'ESM-MSR (WT-view) completes all suites in {wt_h:.2f} h (${speedup_x}\\times$ faster than Dual-view at {dual_h:.2f} h). '
        f'$^\\ddagger$UniStab reports log-log to cubic GPU-hour projections across {u_n_assays} unseen ProteinGym assays '
        f'({u_n_vars_m:.2f}M variants; {u_days_lo}--{u_days_hi} GPU-days) '
        f'from the {u_probe_n}-assay {u_gpu_name} probe. \\texttt{{n.e.}} = not evaluated.'
    )

    tex_b = render_table(
        caption_title="Tracked End-to-End Inference Wall-Clock Hours and Peak Memory Across Benchmark Suites (RTX A4500, 20 GB)",
        caption_body=cap_b,
        label="tab:si_benchmark_runtimes",
        col_spec="lrrrrrrrrr",
        header_lines=header_b,
        body_rows=body_b,
        use_resizebox=True,
        fontsize=r'\footnotesize',
        tabcolsep='3.5pt',
    )

    out_tex = TABLES_DIR / "table_S0d_resource_scaling.tex"
    out_csv = SUPP_SRC / "_table_S0d_resource_scaling.csv"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    SUPP_SRC.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_tex, tex_a + "\n" + tex_b)
    atomic_to_csv(pd.DataFrame(csv_records), out_csv, index=False)
    print(f"Wrote {out_tex} ({len(tex_a + tex_b)} bytes) and {out_csv} ({len(csv_records)} rows)")


if __name__ == "__main__":
    main()
