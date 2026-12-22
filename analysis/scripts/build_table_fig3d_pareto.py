#!/usr/bin/env python3
"""Generate SI Table S5e: External Thermostability vs. Non-Stability ProteinGym
Single-Model Pareto Frontier (accompanying Main Fig. 3d; clean models only).

Computes exact deduplicated 12-set External Thermostability metrics (Spearman rho +/- SD,
Pearson r +/- SD, RMSE +/- SD, paired joint cluster x seed bootstrap p vs. ESM-MSR at B=1,000)
and 139-assay Non-Stability ProteinGym 4-category macro-average metrics (Spearman rho +/- SD,
95% joint category-stratified (UniProt_ID, Selection Type) x seed CI, paired p vs. ESM-MSR at
B=1,000), plus hollow additive-counterpart coordinates and Pareto-frontier membership.

Writes:
  - analysis/results/00_supplementary_figs/tables/table_S5e_pareto_thermo_vs_nonstab_hr.tex
  - analysis/results/00_supplementary_figs/source_data/_table_S5e_pareto_thermo_vs_nonstab.csv

Run CPU-only:
    CUDA_VISIBLE_DEVICES="" python analysis/scripts/build_table_fig3d_pareto.py
"""
from __future__ import annotations

import math
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(WORKTREE_ROOT / "src"),
    str(WORKTREE_ROOT / "analysis"),
    str(WORKTREE_ROOT / "analysis" / "scripts"),
    str(WORKTREE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analysis.scripts._si_esm3_loaders import ESM3_L_NAME, ESM3_M_NAME, load_model_on_frame
from analysis.scripts._si_table_conventions import (
    DEFAULT_B,
    MISSING_NA,
    SUPP_SRC,
    TABLES_DIR,
    append_grouped_row,
    bold_best_clean,
    build_standard_caption,
    fmt_p,
    fmt_val_sd,
    render_table,
    standardize_model_name,
)
from analysis.scripts.pairwise_ensemble_heatmap import (
    EXT12_DDG,
    MULTI_THERMO_SETS,
    _extract_model_seeds,
    _safe_rho,
    _weighted_spearman_fast,
    canonical_thermo_id,
)
from analysis.scripts.pareto_thermo_vs_nonstab_pgym import _compute_extra_esm3_pgym_per_assay
from msr_analysis.data import load_frame
from msr_analysis.paths import (
    MSR_ROOT,
    P0,
    PUBLIC,
    RETRAINED,
    atomic_to_csv,
    atomic_write_text,
    resolve_bench_family_dir,
    resolve_family_dir,
    results_dir,
    runner_folder,
)
from msr_analysis.proteingym import pgym_reference

NONSTAB_CATS = ("Expression", "Activity", "Binding", "OrganismalFitness")
PARETO_CACHE_DIR = Path(
    os.environ.get("MSR_PARETO_CACHE_DIR", results_dir("99_misc/pareto_thermo_nonstab", create=True))
).expanduser()

# Zero-shot log-odds models do not predict on the kcal/mol scale -> RMSE is structurally N/A ('---')
NON_KCAL_MODELS = {
    "ESM3-small-open",
    "ESM3-medium",
    "ESM3-large",
    "ESMC-600M",
    "ESMC-6B",
    "ProteinMPNN",
    "ProSST",
    "ProSST (dual-view, unmasked)",
}

# Models with >1 seed/replicate for SD reporting
SEEDED_MODELS = {
    "ESM-MSR",
    "ESM-MSR (WT-view only)",
    "ESM-MSR σ=0.5",
    "ESMC-600M-MSR",
    "ESMC-600M-MSR σ=0.5",
    "ESMC-6B-MSR",
    "ESMC-6B-MSR σ=0.5",
    "ProteinMPNN",
    "Mutate Everything",
    "ThermoMPNN / -D",
    "SPURS / -multi",
    "Rosetta",
}


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return np.nan
    return float(pearsonr(x[m], y[m])[0])


def _safe_rmse(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan
    return float(np.sqrt(np.mean((x[m] - y[m]) ** 2)))


def _macro_from_vec(pa_by_seed: np.ndarray, ns_unips: np.ndarray, ns_cats: np.ndarray) -> tuple[float, float]:
    """Compute 4-category macro Spearman mean and cross-seed SD (ddof=1) matching Main Fig. 3d."""
    n_seeds = pa_by_seed.shape[0]
    seed_macros = np.empty(n_seeds, dtype=np.float64)
    for si in range(n_seeds):
        c_vals = []
        for c_nm in NONSTAB_CATS:
            mask = np.flatnonzero(ns_cats == c_nm)
            u_df = pd.DataFrame({"u": ns_unips[mask], "idx": mask})
            u_means = []
            for _, sub in u_df.groupby("u", sort=False):
                vals = pa_by_seed[si, sub["idx"].to_numpy()]
                if np.isfinite(vals).any():
                    u_means.append(float(np.nanmean(vals)))
            c_vals.append(float(np.mean(u_means)) if u_means else np.nan)
        seed_macros[si] = float(np.nanmean(c_vals))
    mean_v = float(np.nanmean(seed_macros))
    sd_v = float(np.nanstd(seed_macros, ddof=1)) if n_seeds > 1 else np.nan
    return mean_v, sd_v


def _extract_canonical_ext12(frames: dict, mkey: str, *, force_singles_only: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (ref_df with cluster & y, P matrix of shape (S, N_unique)) matching pareto_thermo_vs_nonstab_pgym.py."""
    per_ds_arrs = {}
    n_seeds = 1
    for ds in EXT12_DDG:
        fr = frames[ds]
        so = True if force_singles_only else (ds not in MULTI_THERMO_SETS)
        if mkey in (ESM3_M_NAME, ESM3_L_NAME):
            d = load_model_on_frame(fr, ds, mkey)
            key = "wt" if so else "dep"
            arr = np.asarray(d[key], dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
        elif mkey == "ProSST_dual":
            arr = np.asarray(
                fr.preds.get("prosst:comb", fr.preds["prosst"]) if not so else fr.preds["prosst"],
                dtype=np.float64,
            )
            if arr.ndim == 1:
                arr = arr[None, :]
        else:
            arr = _extract_model_seeds(fr, mkey, singles_only=so, tobit_msr=False)
        per_ds_arrs[ds] = arr
        n_seeds = max(n_seeds, arr.shape[0])

    s_dfs = []
    for si in range(n_seeds):
        parts = []
        for ds in EXT12_DDG:
            fr = frames[ds]
            sp = fr.spine
            use = sp["use"].to_numpy(bool) & np.isfinite(sp["y"].to_numpy(np.float64))
            arr = per_ds_arrs[ds]
            p_arr = arr[min(si, arr.shape[0] - 1), use]
            cid = canonical_thermo_id(sp["code"].to_numpy()[use], sp["mut"].to_numpy()[use])
            parts.append(pd.DataFrame({
                "id": cid,
                "cluster": sp["cluster"].astype(str).to_numpy()[use],
                "y": sp["y"].to_numpy(np.float64)[use],
                "p": np.asarray(p_arr, dtype=np.float64),
            }))
        s_dfs.append(
            pd.concat(parts, ignore_index=True)
            .groupby("id", sort=False)
            .agg(cluster=("cluster", "first"), y=("y", "mean"), p=("p", "mean"))
        )
    ref = s_dfs[0][["cluster", "y"]].copy()
    P = np.vstack([d.reindex(ref.index)["p"].to_numpy(np.float64) for d in s_dfs])
    return ref, P


def _read_esmc_ext_seed(frames: dict, ext_hits: list[tuple[str, Path]], *, force_wt_only: bool = False) -> pd.DataFrame:
    parts = []
    for ds, fp in ext_hits:
        sp = frames[ds].spine
        use = sp["use"].to_numpy(bool) & np.isfinite(sp["y"].to_numpy(np.float64))
        dfp = pd.read_csv(fp, usecols=lambda c: c in ("id", "wt_lora_pred", "combined_pred"), low_memory=False)
        mp_wt = dict(zip(dfp["id"].astype(str), dfp["wt_lora_pred"].to_numpy(np.float64)))
        has_cb = ("combined_pred" in dfp.columns) and bool(dfp["combined_pred"].notna().any())
        mp_cb = dict(zip(dfp["id"].astype(str), dfp["combined_pred"].to_numpy(np.float64))) if has_cb else mp_wt
        src_map = mp_wt if (force_wt_only or ds not in MULTI_THERMO_SETS or not has_cb) else mp_cb
        ids = sp["id"].astype(str).to_numpy()[use]
        cid = canonical_thermo_id(sp["code"].to_numpy()[use], sp["mut"].to_numpy()[use])
        parts.append(pd.DataFrame({
            "id": cid,
            "cluster": sp["cluster"].astype(str).to_numpy()[use],
            "y": sp["y"].to_numpy(np.float64)[use],
            "p": [src_map.get(k, np.nan) for k in ids],
        }))
    return pd.concat(parts, ignore_index=True).groupby("id", sort=False).agg(
        cluster=("cluster", "first"), y=("y", "mean"), p=("p", "mean")
    )


def _load_summary_map(d: Path | None) -> dict[str, float]:
    if d is None:
        return {}
    sp = d / "summary.csv"
    if not sp.exists():
        return {}
    df = pd.read_csv(sp)
    col = next((c for c in ("spearman_combined", "spearman", "rho") if c in df.columns), None)
    if col is None or "DMS_id" not in df.columns:
        return {}
    return {
        str(k): float(v)
        for k, v in zip(df["DMS_id"], df[col])
        if pd.notna(v) and np.isfinite(float(v))
    }


def _eval_pgym_dir(ns_dms_list: list[str], wt_dir: Path, comb_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    wt_map = _load_summary_map(wt_dir)
    cb_map = _load_summary_map(comb_dir)
    arr_wt = np.full(len(ns_dms_list), np.nan, dtype=np.float64)
    arr_dep = np.full(len(ns_dms_list), np.nan, dtype=np.float64)
    for idx, dms in enumerate(ns_dms_list):
        r_wt = wt_map.get(dms, np.nan)
        if not np.isfinite(r_wt):
            fp_wt = wt_dir / f"{dms}.csv"
            if fp_wt.exists():
                d_wt = pd.read_csv(fp_wt, usecols=["DMS_score", "wt_lora_pred"])
                r_wt = _safe_rho(d_wt["wt_lora_pred"].to_numpy(np.float64), d_wt["DMS_score"].to_numpy(np.float64), min_n=3)
        r_dep = r_wt
        if comb_dir is not None:
            r_c = cb_map.get(dms, np.nan)
            if not np.isfinite(r_c) and (comb_dir / f"{dms}.csv").exists():
                d_cb = pd.read_csv(comb_dir / f"{dms}.csv", usecols=["DMS_score", "combined_pred"])
                r_c = _safe_rho(d_cb["combined_pred"].to_numpy(np.float64), d_cb["DMS_score"].to_numpy(np.float64), min_n=3)
            if np.isfinite(r_c):
                r_dep = r_c
        if np.isfinite(r_wt):
            arr_wt[idx] = r_wt
            arr_dep[idx] = r_dep
    return arr_wt, arr_dep


def _paired_one_sided_p(boot_ref: np.ndarray, boot_cmp: np.ndarray) -> float:
    diff = boot_ref - boot_cmp
    B = len(diff)
    n_fail = int(np.sum(diff <= 0.0))
    return float((1 + n_fail) / (B + 1))


def _render_from_records(records: list[dict], *, B: int, n_ns_assays: int = 139) -> tuple[str, Path, Path]:
    # Bold best clean values across Groups 1-6
    best_th_rho = bold_best_clean(records, "th_rho", higher_is_better=True)
    best_th_r = bold_best_clean(records, "th_r", higher_is_better=True)
    best_th_rmse = bold_best_clean(records, "th_rmse", higher_is_better=False)
    best_ns_rho = bold_best_clean(records, "ns_rho", higher_is_better=True)

    # Compute exact B=1,000 transfer-only Berger IUTs (ESM-MSR vs. Mutate Everything, ThermoMPNN/-D, SPURS/-multi)
    transfer_base = {"Mutate Everything", "ThermoMPNN / -D", "SPURS / -multi"}
    t_recs = [r for r in records if r["model"] in transfer_base]
    piut_th = max(float(r["p_th"]) for r in t_recs)
    piut_ns = max(float(r["p_ns"]) for r in t_recs)

    # Render LaTeX body rows with strict 6-group banners
    n_cols = 10
    body_rows: list[str] = []
    prev_grp: int | None = None
    for idx, r in enumerate(records):
        m = r["model"]
        cov_badge = (int(r["n_pg_scored"]), n_ns_assays) if int(r["n_pg_scored"]) < n_ns_assays else None
        disp = standardize_model_name(m, leaked=False, cov_badge=cov_badge)
        cells = [
            disp,
            fmt_val_sd(r["th_rho"], r["th_rho_sd"], bold=(idx in best_th_rho)),
            fmt_val_sd(r["th_r"], r["th_r_sd"], bold=(idx in best_th_r)),
            fmt_val_sd(r["th_rmse"], r["th_rmse_sd"], bold=(idx in best_th_rmse), missing=MISSING_NA),
            fmt_p(r["p_th"], B=B),
            fmt_val_sd(r["ns_rho"], r["ns_sd"], bold=(idx in best_ns_rho)),
            f"[{float(r['ns_lo']):.3f}, {float(r['ns_hi']):.3f}]",
            fmt_p(r["p_ns"], B=B),
            str(r["add_str"]),
            str(r["frontier"]),
        ]
        prev_grp = append_grouped_row(body_rows, prev_grp, m, " & ".join(cells) + r" \\", n_cols=n_cols)

    header_lines = [
        r' & \multicolumn{4}{c}{External Thermostability (12 sets, $n{=}10{,}123$)} & \multicolumn{3}{c}{Non-Stability ProteinGym (139 assays)} & \multicolumn{2}{c}{Additive / Pareto} \\',
        r'\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}',
        r'Model & $\rho \pm \mathrm{SD}$ & $r \pm \mathrm{SD}$ & RMSE & $p$ & $\rho \pm \mathrm{SD}$ & 95\% CI & $p$ & Additive ($\rho_{\mathrm{th}}, \rho_{\mathrm{fn}}$) & Frontier \\',
    ]

    scope = (
        r'Clean single-model trade-off between pooled, mean-deduplicated External Thermostability '
        r'(12 $\Delta\Delta G$ sets, $n=10{,}123$ unique variants, 444 clusters; Rosetta scaled by $1/2.94$; S571 excluded) '
        r'and Non-Stability ProteinGym (4-category macro-average across 139 unseen assays and 125 \texttt{(UniProt, Selection Type)} units; '
        r'accompanying Main Fig.~3d; overlapped comparators excluded).'
    )
    readout_note = (
        r'Deployed multi-mutant readouts are shown (all ESM-MSR and ESMC-MSR models use direct dual-view across all 47/47 held-out multi-mutant PGym assays; canonical ProSST uses WT-view throughout), '
        r'with distinct additive counterparts in Additive ($\rho_{\mathrm{th}}, \rho_{\mathrm{fn}}$). '
        r'Frontier marks non-dominance among 9 canonical models (Yes) or the ESMC-inclusive set (Yes$^\ddagger$). '
        f'Transfer-only Berger IUTs ($B{{=}}1{{,}}000$; ESM-MSR vs.\\ Mutate Everything, ThermoMPNN, SPURS): '
        f'Thermostability $p_{{\\mathrm{{IUT}}}}={piut_th:.3f}$, Function $p_{{\\mathrm{{IUT}}}}={piut_ns:.3f}$.'
    )
    missing_note = (
        r'Orange badges indicate 136/139 PGym coverage ($>2{,}000$-aa cap); '
        r'\texttt{---} = inapplicable kcal/mol RMSE, self-$p$, or identical additive readout.'
    )

    cap_body = build_standard_caption(
        scope,
        metrics_note=r'Mean $\pm$ SD across $n=3$ seeds/replicates (single runs otherwise).',
        readout_note=readout_note,
        bootstrap_note=r'One-sided $p$-values test $\rho_{\text{ESM-MSR}} > \rho_{\text{model}}$ via paired joint unit $\times$ seed bootstrap ($B=1{,}000$; uncorrected).',
        leak_note=r'Best clean value per column is bolded.',
        missing_note=missing_note,
    )

    tex = render_table(
        caption_title="External Thermostability versus Non-Stability ProteinGym Single-Model Pareto Frontier (Main Fig. 3d; Clean Models Only)",
        caption_body=cap_body,
        label="tab:si_pareto_thermo_vs_nonstab",
        col_spec="lrrrrrrrrr",
        header_lines=header_lines,
        body_rows=body_rows,
        use_resizebox=True,
        fontsize=r'\footnotesize',
        tabcolsep='3.5pt',
    )

    out_tex = TABLES_DIR / "table_S5e_pareto_thermo_vs_nonstab_hr.tex"
    out_csv = SUPP_SRC / "_table_S5e_pareto_thermo_vs_nonstab.csv"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    SUPP_SRC.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_tex, tex)
    atomic_to_csv(pd.DataFrame(records), out_csv, index=False)
    return tex, out_tex, out_csv


def main() -> None:
    B = DEFAULT_B  # 1,000
    if "--from-csv" in sys.argv:
        csv_p = SUPP_SRC / "_table_S5e_pareto_thermo_vs_nonstab.csv"
        records = [r for r in pd.read_csv(csv_p).to_dict(orient="records") if r.get("model") != "ProSST (dual-view, unmasked)"]
        tex, out_tex, out_csv = _render_from_records(records, B=B)
        print(f"[Fig3d Table] Rendered from CSV -> {out_tex} ({len(tex)} bytes)")
        return

    print(f"[Fig3d Table] Loading 12 External Thermostability frames (EXT12_DDG={len(EXT12_DDG)} sets)...")
    frames = {ds: load_frame(ds, heldout=True) for ds in EXT12_DDG}

    # Reference 139 non-stability ProteinGym assays
    ref176 = pgym_reference(heldout=True, drop_large=False, include_fallback_small=True)
    ns_ref = ref176[ref176["category"].isin(NONSTAB_CATS)].copy()
    ns_dms_list = list(ns_ref.index)
    ns_unips = ns_ref["uniprot"].astype(str).to_numpy()
    ns_cats = ns_ref["category"].astype(str).to_numpy()
    n_ns_assays = len(ns_dms_list)
    n_ns_units = int(len(set(zip(ns_unips, ns_cats))))
    print(f"[Fig3d Table] Non-stability ProteinGym: {n_ns_assays} assays across {n_ns_units} (UniProt, Selection Type) units")

    # Load cached per-assay Non-Stability ProteinGym matrix for canonical models + ProSST dual + additive companions
    per_unit_pkl = PARETO_CACHE_DIR / "per_unit_proteingym_valsd_prosst_wt.pkl"
    with open(per_unit_pkl, "rb") as fh:
        pu_cache = pickle.load(fh)
    with open(PARETO_CACHE_DIR / "single_additive_and_prosst_dual_valsd_v2.pkl", "rb") as fh:
        sa_cache = pickle.load(fh)
    with open(PARETO_CACHE_DIR / "esmc_sigma_pareto_cache.pkl", "rb") as fh:
        esmc_cache = pickle.load(fh)
    with open(PARETO_CACHE_DIR / "esm3_medium_additive_pareto.pkl", "rb") as fh:
        esm3m_add_cache = pickle.load(fh)
    wt_comb_df = pd.read_csv(PARETO_CACHE_DIR / "wt_vs_combined_companions.csv")

    # Build External 12-set prediction matrices P_ext[model] -> shape (S, N_unique) aligned to canonical ref_df
    print("[Fig3d Table] Extracting per-seed External 12-set predictions...")
    P_ext: dict[str, np.ndarray] = {}
    ref_df, P_ext["ESM-MSR"] = _extract_canonical_ext12(frames, "ESM-MSR", force_singles_only=False)
    _, P_ext["ESM-MSR (WT-view only)"] = _extract_canonical_ext12(frames, "ESM-MSR", force_singles_only=True)
    _, P_ext["ESM-MSR σ=0.5"] = _extract_canonical_ext12(frames, "ESM-MSR σ=0.5", force_singles_only=False)

    canon_map = [
        ("ESM3-small-open", "ESM3-small-open", False),
        ("ESM3-medium", ESM3_M_NAME, False),
        ("ESM3-large", ESM3_L_NAME, False),
        ("ProteinMPNN", "ProteinMPNN", False),
        ("ProSST", "ProSST", True),
        ("ProSST (dual-view, unmasked)", "ProSST_dual", False),
        ("Mutate Everything", "MutateEverything", False),
        ("ThermoMPNN / -D", "ThermoMPNN", False),
        ("SPURS / -multi", "SPURS", False),
        ("Rosetta", "Rosetta", False),
    ]
    for disp, mkey, f_so in canon_map:
        d_ref, P_m = _extract_canonical_ext12(frames, mkey, force_singles_only=f_so)
        # Reindex to ref_df order (guaranteed identical set of canonical ids)
        order = d_ref.index.get_indexer(ref_df.index)
        P_ext[disp] = P_m[:, order]

    # ESMC zero-shot & ESMC-MSR (600M & 6B; sigma=1.0, 0.5)
    for zs_folder, zs_name, ft_fam, ft_name in [
        ("esmc-600m-true-zs", "ESMC-600M", "FINAL_p0_esmc600m", "ESMC-600M-MSR"),
        ("esmc-6b-true-zs", "ESMC-6B", "FINAL_p0_esmc6b", "ESMC-6B-MSR"),
    ]:
        zs_dir = MSR_ROOT / "esm3_zeroshot_catalog" / zs_folder / "independent"
        ext_files = [(ds, zs_dir / "external" / f"{ds}.csv") for ds in EXT12_DDG]
        d_zs = _read_esmc_ext_seed(frames, ext_files, force_wt_only=False).reindex(ref_df.index)
        P_ext[zs_name] = d_zs["p"].to_numpy(np.float64)[None, :]

        for sg, disp in (("1.0", ft_name), ("0.5", f"{ft_name} σ=0.5")):
            seed_arrs = []
            for s in (1, 2, 3):
                ext_hits = []
                for ds in EXT12_DDG:
                    base = resolve_bench_family_dir(runner_folder(ds), ft_fam, s)
                    hits = sorted(base.glob(f"best.ckpt_sigma{sg}_*predictions*.csv"), key=lambda p: "skip_reverse" in p.name)
                    ext_hits.append((ds, hits[0]))
                d_s = _read_esmc_ext_seed(frames, ext_hits, force_wt_only=False).reindex(ref_df.index)
                seed_arrs.append(d_s["p"].to_numpy(np.float64))
            P_ext[disp] = np.vstack(seed_arrs)

    y_ext = ref_df["y"].to_numpy(np.float64)
    cl_ext = ref_df["cluster"].to_numpy()
    _, cl_inv = np.unique(cl_ext, return_inverse=True)
    n_cl = int(cl_inv.max() + 1)
    n_var = len(y_ext)
    print(f"[Fig3d Table] External 12-set deduplicated: n={n_var:,} variants across {n_cl} clusters")

    # Build Non-Stability ProteinGym per-assay matrices PA_pg[model] -> shape (S, 139)
    print("[Fig3d Table] Loading per-assay Non-Stability ProteinGym arrays (139 assays)...")
    PA_pg: dict[str, np.ndarray] = {}

    pu_models = list(pu_cache["models"])
    pu_dms = list(pu_cache["dms_ids"])
    dms_to_pu_idx = {d: i for i, d in enumerate(pu_dms)}
    ns_pu_idxs = np.array([dms_to_pu_idx[d] for d in ns_dms_list], dtype=int)

    pu_key_map = {
        "ESM-MSR": "ESM-MSR",
        "ESM-MSR σ=0.5": "ESM-MSR σ=0.5",
        "ESM3-small-open": "ESM3-small-open",
        "ProteinMPNN": "ProteinMPNN",
        "ProSST": "ProSST",
        "Mutate Everything": "MutateEverything",
        "ThermoMPNN / -D": "ThermoMPNN",
        "SPURS / -multi": "SPURS",
        "Rosetta": "Rosetta",
    }
    for disp, ck in pu_key_map.items():
        mi = pu_models.index(ck)
        arr = np.asarray(pu_cache["per_assay"][(mi, mi)], dtype=np.float64)  # (176, S)
        PA_pg[disp] = arr[ns_pu_idxs, :].T.copy()  # (S, 139)

    # Extra ESM3 zero-shot (ESM3-medium, ESM3-large)
    extra_esm3_pg = _compute_extra_esm3_pgym_per_assay(ns_dms_list)
    PA_pg["ESM3-medium"] = extra_esm3_pg[ESM3_M_NAME][None, :]
    PA_pg["ESM3-large"] = extra_esm3_pg[ESM3_L_NAME][None, :]

    # ESM-MSR (WT-view only) on 139 non-stability PGym directly from final_pgym_wt/esm-msr/s{1..3}
    wt_rows = []
    for s in (1, 2, 3):
        aw, _ = _eval_pgym_dir(ns_dms_list, resolve_family_dir(MSR_ROOT / "final_pgym_wt", "FINAL_p0") / f"s{s}", None)
        wt_rows.append(aw)
    PA_pg["ESM-MSR (WT-view only)"] = np.vstack(wt_rows)

    # ProSST (dual-view, unmasked): start from ProSST WT-view and replace any multi-mutant assay with dual_unmasked
    prosst_dual = PA_pg["ProSST"][0].copy()
    pd_dir = PUBLIC / "prosst_multi/dual_unmasked/proteingym_multi"
    for j, dms in enumerate(ns_dms_list):
        fp_pd = pd_dir / f"{dms}.csv.gz"
        if fp_pd.exists():
            d_pd = pd.read_csv(fp_pd, usecols=lambda c: c in ("DMS_score", "comb_pred"))
            if "DMS_score" in d_pd.columns and "comb_pred" in d_pd.columns:
                r_pd = _safe_rho(d_pd["comb_pred"].to_numpy(np.float64), d_pd["DMS_score"].to_numpy(np.float64), min_n=3)
                if np.isfinite(r_pd):
                    prosst_dual[j] = r_pd
    PA_pg["ProSST (dual-view, unmasked)"] = prosst_dual[None, :]

    # ESMC zero-shot & ESMC-MSR on 139 non-stability PGym
    for zs_folder, zs_name, ft_fam, ft_name in [
        ("esmc-600m-true-zs", "ESMC-600M", "FINAL_p0_esmc600m", "ESMC-600M-MSR"),
        ("esmc-6b-true-zs", "ESMC-6B", "FINAL_p0_esmc6b", "ESMC-6B-MSR"),
    ]:
        zs_dir = MSR_ROOT / "esm3_zeroshot_catalog" / zs_folder / "independent" / "proteingym_wt"
        zs_cb_dir = MSR_ROOT / "esm3_zeroshot_catalog" / zs_folder / "independent" / "proteingym_multi"
        _, ad = _eval_pgym_dir(ns_dms_list, zs_dir, zs_cb_dir if zs_cb_dir.is_dir() else None)
        PA_pg[zs_name] = ad[None, :]

        for sg, disp in (("1.0", ft_name), ("0.5", f"{ft_name} σ=0.5")):
            pg_wt_base = resolve_family_dir(MSR_ROOT / ("final_pgym_wt" if sg == "1.0" else f"final_pgym_wt_sigma{sg}"), ft_fam)
            pg_cb_base = resolve_family_dir(MSR_ROOT / ("final_pgym_comb" if sg == "1.0" else f"final_pgym_comb_sigma{sg}"), ft_fam)
            s_rows = []
            for s in (1, 2, 3):
                cb_dir = pg_cb_base / f"s{s}"
                _, ad = _eval_pgym_dir(ns_dms_list, pg_wt_base / f"s{s}", cb_dir if cb_dir.exists() else None)
                s_rows.append(ad)
            PA_pg[disp] = np.vstack(s_rows)

    # -------------------------------------------------------------------------
    # Paired Joint Bootstraps (B = 1,000) on Both Axes
    # -------------------------------------------------------------------------
    model_order = [
        # Group 1
        "ESM-MSR",
        "ESM-MSR (WT-view only)",
        "ESM-MSR σ=0.5",
        # Group 2
        "ESMC-600M-MSR",
        "ESMC-600M-MSR σ=0.5",
        "ESMC-6B-MSR",
        "ESMC-6B-MSR σ=0.5",
        # Group 3
        "ESM3-small-open",
        "ESM3-medium",
        "ESM3-large",
        "ESMC-600M",
        "ESMC-6B",
        # Group 4
        "ProteinMPNN",
        "ProSST",
        # Group 5
        "Mutate Everything",
        "ThermoMPNN / -D",
        "SPURS / -multi",
        # Group 6
        "Rosetta",
    ]

    print(f"[Fig3d Table] Running paired joint cluster x seed bootstrap (B={B}) on External 12-set...")
    rng_th = np.random.default_rng(20261219)
    boot_th = {m: np.empty(B, dtype=np.float64) for m in model_order}
    empty_ry = np.empty(0, dtype=np.float64)
    for b in range(B):
        cw = rng_th.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl))
        w = cw[cl_inv].astype(np.float64)
        for m in model_order:
            P = P_ext[m]
            ns = P.shape[0]
            if ns == 1:
                boot_th[m][b] = _weighted_spearman_fast(P[0], empty_ry, y_ext, w)
            else:
                sw = rng_th.multinomial(ns, np.full(ns, 1.0 / ns))
                acc = 0.0
                for si in range(ns):
                    if sw[si] > 0:
                        acc += sw[si] * _weighted_spearman_fast(P[si], empty_ry, y_ext, w)
                boot_th[m][b] = acc / ns

    print(f"[Fig3d Table] Running paired category-stratified unit x seed bootstrap (B={B}) on Non-Stab PGym...")
    # Pre-group per-category (UniProt_ID -> assay indices) for fast category-stratified resampling
    cat_units: dict[str, list[np.ndarray]] = {}
    for c_nm in NONSTAB_CATS:
        mask = np.flatnonzero(ns_cats == c_nm)
        u_df = pd.DataFrame({"u": ns_unips[mask], "idx": mask})
        cat_units[c_nm] = [sub["idx"].to_numpy() for _, sub in u_df.groupby("u", sort=False)]

    # Pre-average per-unit per-seed matrices for fast O(U) resampling
    unit_mats: dict[str, dict[str, np.ndarray]] = {m: {} for m in model_order}
    for m in model_order:
        PA = PA_pg[m]
        ns = PA.shape[0]
        for c_nm in NONSTAB_CATS:
            u_list = cat_units[c_nm]
            U = len(u_list)
            um = np.full((ns, U), np.nan, dtype=np.float64)
            for ui, idxs in enumerate(u_list):
                vals = PA[:, idxs]
                for si in range(ns):
                    if np.isfinite(vals[si]).any():
                        um[si, ui] = float(np.nanmean(vals[si]))
            unit_mats[m][c_nm] = um

    rng_pg = np.random.default_rng(20261220)
    boot_pg = {m: np.empty(B, dtype=np.float64) for m in model_order}
    for b in range(B):
        cat_draws = {c_nm: rng_pg.integers(0, len(cat_units[c_nm]), size=len(cat_units[c_nm])) for c_nm in NONSTAB_CATS}
        for m in model_order:
            ns = PA_pg[m].shape[0]
            sw = rng_pg.multinomial(ns, np.full(ns, 1.0 / ns)) if ns > 1 else np.array([1])
            acc_s = 0.0
            for si in range(ns):
                if sw[si] == 0:
                    continue
                c_means = []
                for c_nm in NONSTAB_CATS:
                    drawn = unit_mats[m][c_nm][si, cat_draws[c_nm]]
                    c_means.append(float(np.nanmean(drawn)) if np.isfinite(drawn).any() else np.nan)
                acc_s += sw[si] * float(np.nanmean(c_means))
            boot_pg[m][b] = acc_s / ns

    # Additive hollow-marker coordinates (matching Main Fig. 3d)
    add_lookup: dict[str, tuple[float, float]] = {}
    sa_add = sa_cache.get("additive", {})
    sa_name_map = {
        "ESM-MSR": "ESM-MSR",
        "ESM-MSR σ=0.5": "ESM-MSR σ=0.5",
        "ESM3-small-open": "ESM3-small-open",
        "ESM3-large": "ESM3-large",
        "ProteinMPNN": "ProteinMPNN",
        "ProSST": "ProSST",
        "Mutate Everything": "MutateEverything",
        "ThermoMPNN / -D": "ThermoMPNN",
        "SPURS / -multi": "SPURS",
        "Rosetta": "Rosetta",
    }
    for disp, sk in sa_name_map.items():
        if sk in sa_add:
            add_lookup[disp] = (float(sa_add[sk][0]), float(sa_add[sk][1]))
    add_lookup["ESM3-medium"] = (float(esm3m_add_cache["thermo"]), float(esm3m_add_cache["nonstab"]))
    for ek in ("ESMC-600M", "ESMC-600M-MSR", "ESMC-600M-MSR σ=0.5", "ESMC-6B", "ESMC-6B-MSR", "ESMC-6B-MSR σ=0.5"):
        if ek in esmc_cache:
            add_lookup[ek] = (float(esmc_cache[ek]["thermo_add"]), float(esmc_cache[ek]["nonstab_add"]))

    # Compute point estimates, seed SDs, CIs, and paired p-values vs ESM-MSR
    canonical9 = {
        "ESM-MSR", "ESM-MSR σ=0.5", "ESM3-small-open", "ProteinMPNN", "ProSST",
        "Mutate Everything", "ThermoMPNN / -D", "SPURS / -multi", "Rosetta",
    }
    records: list[dict] = []
    for m in model_order:
        P = P_ext[m]
        ns = P.shape[0]
        rhos = np.array([_safe_rho(P[si], y_ext, min_n=5) for si in range(ns)], dtype=np.float64)
        pears = np.array([_safe_pearson(P[si], y_ext) for si in range(ns)], dtype=np.float64)
        rmses = np.array([_safe_rmse(P[si], y_ext) for si in range(ns)], dtype=np.float64)

        th_rho = float(np.nanmean(rhos))
        th_rho_sd = float(np.nanstd(rhos, ddof=1)) if (ns > 1 and m in SEEDED_MODELS) else np.nan
        th_r = float(np.nanmean(pears))
        th_r_sd = float(np.nanstd(pears, ddof=1)) if (ns > 1 and m in SEEDED_MODELS) else np.nan
        is_kcal = m not in NON_KCAL_MODELS
        th_rmse = float(np.nanmean(rmses)) if is_kcal else np.nan
        th_rmse_sd = float(np.nanstd(rmses, ddof=1)) if (is_kcal and ns > 1 and m in SEEDED_MODELS) else np.nan
        th_lo, th_hi = np.percentile(boot_th[m], [2.5, 97.5])
        p_th = np.nan if m == "ESM-MSR" else _paired_one_sided_p(boot_th["ESM-MSR"], boot_th[m])

        ns_rho, ns_sd = _macro_from_vec(PA_pg[m], ns_unips, ns_cats)
        if m not in SEEDED_MODELS:
            ns_sd = np.nan
        ns_lo, ns_hi = np.percentile(boot_pg[m], [2.5, 97.5])
        p_ns = np.nan if m == "ESM-MSR" else _paired_one_sided_p(boot_pg["ESM-MSR"], boot_pg[m])
        n_pg_scored = int(np.isfinite(PA_pg[m]).any(axis=0).sum())

        add_pair = add_lookup.get(m)
        if add_pair is not None and (abs(add_pair[0] - th_rho) >= 0.0005 or abs(add_pair[1] - ns_rho) >= 0.0005):
            add_str = f"({add_pair[0]:.3f}, {add_pair[1]:.3f})"
        else:
            add_str = MISSING_NA

        records.append({
            "model": m,
            "leaked": False,  # All models in Main Fig. 3d are strictly clean on both axes
            "th_rho": th_rho,
            "th_rho_sd": th_rho_sd,
            "th_lo": float(th_lo),
            "th_hi": float(th_hi),
            "th_r": th_r,
            "th_r_sd": th_r_sd,
            "th_rmse": th_rmse,
            "th_rmse_sd": th_rmse_sd,
            "p_th": p_th,
            "ns_rho": ns_rho,
            "ns_sd": ns_sd,
            "ns_lo": float(ns_lo),
            "ns_hi": float(ns_hi),
            "p_ns": p_ns,
            "n_pg_scored": n_pg_scored,
            "add_str": add_str,
        })

    # Determine Pareto-frontier membership:
    # (a) Canonical 9 clean single models (dashed frontier in Main Fig. 3d)
    # (b) Expanded all-clean frontier including ESMC-6B-MSR family
    def _pareto_set(sub_recs: list[dict]) -> set[str]:
        nd = set()
        for a in sub_recs:
            dominated = False
            for b in sub_recs:
                if b["model"] == a["model"]:
                    continue
                if (b["th_rho"] >= a["th_rho"] and b["ns_rho"] >= a["ns_rho"]) and (
                    b["th_rho"] > a["th_rho"] or b["ns_rho"] > a["ns_rho"]
                ):
                    dominated = True
                    break
            if not dominated:
                nd.add(a["model"])
        return nd

    pf_canon9 = _pareto_set([r for r in records if r["model"] in canonical9])
    pf_all = _pareto_set([r for r in records if r["model"] not in ("ESM-MSR (WT-view only)", "ProSST (dual-view, unmasked)")])
    print("[Fig3d Table] Canonical-9 Pareto frontier:", sorted(pf_canon9))
    print("[Fig3d Table] Expanded-clean Pareto frontier:", sorted(pf_all))

    for r in records:
        m = r["model"]
        if m in pf_canon9:
            r["frontier"] = "Yes"
        elif m in pf_all:
            r["frontier"] = r"Yes$^\ddagger$"
        else:
            r["frontier"] = "No"

    tex, out_tex, out_csv = _render_from_records(records, B=B, n_ns_assays=n_ns_assays)
    print(f"[Fig3d Table] Wrote {out_tex} ({len(tex)} bytes) and {out_csv} ({len(records)} rows)")


if __name__ == "__main__":
    main()
