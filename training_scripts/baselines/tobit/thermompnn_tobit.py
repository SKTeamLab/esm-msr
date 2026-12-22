"""Train ThermoMPNN (single) and ThermoMPNN-D (epistatic) with ESM-MSR's noisy-floor Tobit NLL.

Uses $MSR_BASELINE_DATA/items_{train,val}.csv (censor_range=True on train,
cens==0 on val) without modifying the upstream ThermoMPNN-D repository.

For ThermoMPNN-D synthetic double-aug rows (DIRECT=False, A -> B), A is drawn from uncensored
WT-backbone singles with Rosetta PDBs so dG_ref = dG_wt + ddG_A is known, and B is drawn from
same-protein WT-backbone singles (including censored singles), so:
  z_B = dG_ref - pred_{A->B},  y_B = dG_ref + (ddG_B - ddG_A) = dG_wt + ddG_B,
  bound_B = dG_bound_B,  cens = cens_B.
Thus 100% of both direct and double-aug rows train under exact tobit_regression_loss.
"""
import argparse
import math
import os
import sys
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

TMPNN = os.environ.get("THERMOMPNN_DIR", os.path.expanduser("~/software/ThermoMPNN-D"))
sys.path.insert(0, TMPNN)

from omegaconf import OmegaConf  # noqa: E402
from thermompnn.datasets.v2_datasets import MegaScaleDatasetv2, Mutation, tied_featurize_mut  # noqa: E402
from thermompnn.protein_mpnn_utils import parse_PDB  # noqa: E402
from thermompnn.train_thermompnn import parse_cfg  # noqa: E402
from thermompnn.trainer.v2_trainer import TransferModelPLv2, TransferModelPLv2Siamese  # noqa: E402

DATA = os.environ.get("MSR_BASELINE_DATA", os.path.expanduser("~/baseline_tobit/data"))
ROSETTA = os.environ.get("MSR_ROSETTA_DIR", "data/tsuboyama/FINAL_results/")
CONFIGS = {"single": "train_single.yaml", "epistatic": "train_epistatic.yaml"}

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
TOBIT_SIGMA_Y = 0.28
TOBIT_MU_F = -0.14
TOBIT_SIGMA_F = 0.50


def tobit_regression_loss(
    z: torch.Tensor,
    y: torch.Tensor,
    bound: torch.Tensor,
    cens: torch.Tensor,
    sigma_y: float = TOBIT_SIGMA_Y,
    mu_f: float = TOBIT_MU_F,
    sigma_f: float = TOBIT_SIGMA_F,
) -> torch.Tensor:
    z, y, bound = z.float(), y.float(), bound.float()
    scale = 2.0 * sigma_y ** 2
    lo, hi = cens < 0, cens > 0
    num = (cens == 0) & torch.isfinite(y)
    y_s = torch.where(num, y, torch.zeros_like(y))
    t1 = (
        -0.5 * ((y_s - z) / sigma_y) ** 2
        - math.log(sigma_y)
        - _LOG_SQRT_2PI
        + torch.special.log_ndtr((y_s - mu_f) / sigma_f)
    )
    t2 = (
        -0.5 * ((y_s - mu_f) / sigma_f) ** 2
        - math.log(sigma_f)
        - _LOG_SQRT_2PI
        + torch.special.log_ndtr((y_s - z) / sigma_y)
    )
    L_num = scale * (-torch.logaddexp(t1, t2) - (math.log(sigma_y) + _LOG_SQRT_2PI))
    b_ok = torch.isfinite(bound)
    b_s = torch.where(b_ok, bound, torch.zeros_like(bound))
    L_lo = -scale * torch.special.log_ndtr((b_s - z) / sigma_y)
    L_hi = -scale * torch.special.log_ndtr((z - b_s) / sigma_y)
    zero = torch.zeros_like(L_num)
    return (
        torch.where(num, L_num, zero)
        + torch.where(lo & b_ok, L_lo, zero)
        + torch.where(hi & b_ok, L_hi, zero)
    )


class OctItemsTobitDataset(MegaScaleDatasetv2):
    def __init__(self, cfg, split, items=None):
        self.cfg = cfg
        self.split = split
        self.side_chains = self.cfg.data.get("side_chains", False)
        items = pd.read_csv(os.path.join(DATA, f"items_{split}.csv"), low_memory=False) if items is None else items
        items = items.copy()
        items["WT_name"] = items["code"] + ".pdb"
        items["aa_seq"] = items["wt_seq"]
        items["dG_ref"] = items["dG_wt"].astype(float)
        if "dG_bound" not in items.columns:
            items["dG_bound"] = np.nan
        if "cens" not in items.columns:
            items["cens"] = 0
        items["cens"] = items["cens"].fillna(0).astype(int)
        is_double = items["mut_type"].str.contains(":")

        mut_list = []
        if "single" in cfg.data.mut_types:
            mut_list.append(items.loc[~is_double])
        if "double" in cfg.data.mut_types:
            mut_list.append(items.loc[is_double])
        df = pd.concat(mut_list, axis=0).reset_index(drop=True)
        df["DIRECT"] = True
        df["wt_orig"] = df["mut_type"].str[0]

        self.wt_names = sorted(items["WT_name"].unique())
        self.pdb_data = {}
        for wt_name in self.wt_names:
            code = wt_name.removesuffix(".pdb")
            self.pdb_data[code] = parse_PDB(os.path.join(DATA, "pdbs", f"{code}.pdb"), side_chains=self.side_chains)[0]
            assert self.pdb_data[code]["seq"] == items.loc[items.code == code, "wt_seq"].iloc[0], code

        df_list = [df]
        if "double-aug" in cfg.data.mut_types:
            # Starting state A: uncensored WT-backbone singles with Rosetta PDB models
            # (so dG_A = dG_wt + ddG_A is known and finite).
            all_wt_singles = items.loc[items["kind"] == "single"].reset_index(drop=True)
            start_pool = all_wt_singles.loc[all_wt_singles["cens"] == 0].reset_index(drop=True)
            avail_models = {}
            for code in start_pool["code"].unique():
                d = os.path.join(ROSETTA, code, "pdb_models")
                if os.path.isdir(d):
                    os.makedirs(os.path.join(ROSETTA, code, "pt_models"), exist_ok=True)
                    avail_models[code] = set(os.listdir(d))
            has_model = pd.Series(
                [
                    (c in avail_models) and (f"A[{mt}].pdb" in avail_models[c])
                    for c, mt in zip(start_pool["code"], start_pool["mut_type"])
                ],
                index=start_pool.index,
            )
            print(f"[{split}] Tobit aug start pool (cens==0, Rosetta): {int(has_model.sum())} / {len(start_pool)}; dest pool (all WT singles): {len(all_wt_singles)}")
            start_pool = start_pool.loc[has_model].reset_index(drop=True)
            double_aug = self._augment_double_mutants_tobit(start_pool, all_wt_singles, c=1)
            print(f"[{split}] Generated {len(double_aug)} Tobit augmented double mutations (cens={double_aug['cens'].value_counts().to_dict()})")
            double_aug["DIRECT"] = False
            self.tmp = start_pool
            df_list.append(double_aug)

        self.df = pd.concat(df_list, axis=0).sort_values(by="WT_name").reset_index(drop=True)
        print(f"[{split}] {len(self.df)} rows ({int(self.df.DIRECT.sum())} direct) over {len(self.wt_names)} libraries; cens={self.df['cens'].value_counts().to_dict()}")
        self._sort_dataset()

    def _augment_double_mutants_tobit(self, start_df, dest_df, c=1):
        """Pair each uncensored Rosetta-modeled single A with a same-protein single B at a different position.
        Sets dG_ref = dG_wt + ddG_A, ddG_ML = ddG_B - ddG_A, dG_bound = dG_bound_B, cens = cens_B."""
        s_df = start_df.copy(deep=True)
        d_df = dest_df.copy(deep=True)
        s_pos = s_df["mut_type"].str[1:-1].values
        s_wtn = s_df["WT_name"].values
        s_mut = s_df["mut_type"].values
        s_ddg = s_df["ddG_ML"].values.astype(float)
        s_dgw = s_df["dG_wt"].values.astype(float)

        d_pos = d_df["mut_type"].str[1:-1].values
        d_wtn = d_df["WT_name"].values
        d_mut = d_df["mut_type"].values
        d_ddg = d_df["ddG_ML"].values.astype(float)
        d_bnd = d_df["dG_bound"].values.astype(float)
        d_cns = d_df["cens"].values.astype(int)

        wtn_chunks = {u: (d_wtn == u) for u in np.unique(d_wtn)}
        pos_chunks = {p: (d_pos == p) for p in np.unique(d_pos)}

        if self.cfg.data.range is not None:
            w = -d_ddg
            w = w - np.min(w)
            all_probs = w ** int(self.cfg.data.range)
        else:
            all_probs = None

        if "seed" in self.cfg.data:
            np.random.seed(self.cfg.data.seed)

        mutation_list, ddg_list, dgref_list, bnd_list, cens_list = [], [], [], [], []
        for p, wtn, m, dA, dgw in tqdm(zip(s_pos, s_wtn, s_mut, s_ddg, s_dgw), total=len(s_df), desc="tobit-aug"):
            mask = wtn_chunks[wtn] & (~pos_chunks[p]) if p in pos_chunks else wtn_chunks[wtn]
            opts = d_mut[mask]
            ddgB = d_ddg[mask]
            bndB = d_bnd[mask]
            cnsB = d_cns[mask]
            if all_probs is not None:
                pr = all_probs[mask]
                pr_sum = np.sum(pr)
                pr = pr / pr_sum if pr_sum > 0 else None
            else:
                pr = None
            chosen = np.random.choice(np.arange(opts.size), size=c, p=pr)
            for ch in chosen:
                mutation_list.append(m[-1] + m[1:-1] + m[0] + ":" + opts[ch])
                ddg_list.append(float(ddgB[ch]) - float(dA))
                dgref_list.append(float(dgw) + float(dA))
                bnd_list.append(float(bndB[ch]))
                cens_list.append(int(cnsB[ch]))

        df_list = []
        for c_i in range(c):
            tmp_df = s_df.copy(deep=True)
            tmp_df["mut_type"] = mutation_list[c_i::c]
            tmp_df["ddG_ML"] = ddg_list[c_i::c]
            tmp_df["dG_ref"] = dgref_list[c_i::c]
            tmp_df["dG_bound"] = bnd_list[c_i::c]
            tmp_df["cens"] = cens_list[c_i::c]
            df_list.append(tmp_df)
        return pd.concat(df_list, axis=0).reset_index(drop=True)

    def __getitem__(self, idx):
        tmp_pdb = super().__getitem__(idx)
        row = self.df.iloc[idx]
        tmp_pdb["tobit_dG_ref"] = float(row["dG_ref"])
        tmp_pdb["tobit_dG_bound"] = float(row["dG_bound"]) if np.isfinite(row["dG_bound"]) else float("nan")
        tmp_pdb["tobit_cens"] = int(row["cens"])
        return tmp_pdb


def collate_tobit(batch, side_chains=False):
    base = tied_featurize_mut(batch, side_chains=side_chains)
    dG_ref = torch.tensor([[b["tobit_dG_ref"]] for b in batch], dtype=torch.float32)
    dG_bound = torch.tensor([[b["tobit_dG_bound"]] for b in batch], dtype=torch.float32)
    cens = torch.tensor([[b["tobit_cens"]] for b in batch], dtype=torch.int64)
    return (*base, dG_ref, dG_bound, cens)


class TransferModelPLv2Tobit(TransferModelPLv2):
    def shared_eval(self, batch, batch_idx, prefix):
        (
            X, S, mask, lengths, chain_M, chain_encoding_all, residue_idx,
            mut_positions, mut_wildtype_AAs, mut_mutant_AAs, mut_ddGs, atom_mask,
            dG_ref, dG_bound, cens,
        ) = batch
        preds, _ = self(
            X, S, mask, chain_M, residue_idx, chain_encoding_all,
            mut_positions, mut_wildtype_AAs, mut_mutant_AAs, mut_ddGs, atom_mask,
        )
        dG_ref = dG_ref.to(preds.device).view_as(mut_ddGs)
        dG_bound = dG_bound.to(preds.device).view_as(mut_ddGs)
        cens = cens.to(preds.device).view_as(mut_ddGs)

        # Destabilizing-positive pred -> absolute unfolding dG: z = dG_ref - pred, y = dG_ref - mut_ddGs
        loss = tobit_regression_loss(dG_ref - preds, dG_ref - mut_ddGs, dG_bound, cens).mean()
        self.log(f"{prefix}_tobit_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=len(mut_ddGs))

        unc = (cens == 0).view(-1)
        if unc.any():
            p_u = preds.view(-1)[unc]
            y_u = mut_ddGs.view(-1)[unc]
            for out in self.out:
                for metric in self.metrics[f"{prefix}_metrics"][out].values():
                    try:
                        metric.update(p_u, y_u)
                    except IndexError:
                        continue
                for name, metric in self.metrics[f"{prefix}_metrics"][out].items():
                    try:
                        metric.compute()
                    except ValueError:
                        continue
                    self.log(f"{prefix}_{out}_{name}", metric, prog_bar=True, on_step=False, on_epoch=True, batch_size=len(mut_ddGs))
        return loss

    def configure_optimizers(self):
        ret = super().configure_optimizers()
        if isinstance(ret, dict) and "monitor" in ret:
            ret["monitor"] = "val_tobit_loss"
        return ret


class TransferModelPLv2SiameseTobit(TransferModelPLv2Siamese):
    def shared_eval(self, batch, batch_idx, prefix):
        (
            X, S, mask, lengths, chain_M, chain_encoding_all, residue_idx,
            mut_positions, mut_wildtype_AAs, mut_mutant_AAs, mut_ddGs, atom_mask,
            dG_ref, dG_bound, cens,
        ) = batch
        pred_ddG_A, pred_ddG_B = self(
            X, S, mask, chain_M, residue_idx, chain_encoding_all,
            mut_positions, mut_wildtype_AAs, mut_mutant_AAs, mut_ddGs, atom_mask,
        )
        pred_ddG_avg = (pred_ddG_A + pred_ddG_B) / 2.0
        pred_ddG_sym = torch.abs(pred_ddG_A - pred_ddG_B) / 2.0

        dG_ref = dG_ref.to(pred_ddG_avg.device).view_as(mut_ddGs)
        dG_bound = dG_bound.to(pred_ddG_avg.device).view_as(mut_ddGs)
        cens = cens.to(pred_ddG_avg.device).view_as(mut_ddGs)

        tobit_l = tobit_regression_loss(dG_ref - pred_ddG_avg, dG_ref - mut_ddGs, dG_bound, cens).mean()
        loss = self.ALPHA * tobit_l + self.BETA * torch.mean(pred_ddG_sym)
        self.log(f"{prefix}_tobit_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=len(mut_ddGs))

        unc = (cens == 0).view(-1)
        if unc.any():
            p_u = pred_ddG_avg.view(-1)[unc]
            y_u = mut_ddGs.view(-1)[unc]
            s_u = pred_ddG_sym.view(-1)[unc]
            for out in self.out:
                for name, metric in self.metrics[f"{prefix}_metrics"][out].items():
                    try:
                        if "sym" in name:
                            metric.update(s_u, torch.zeros_like(s_u))
                        else:
                            metric.update(p_u, y_u)
                    except IndexError:
                        continue
                for name, metric in self.metrics[f"{prefix}_metrics"][out].items():
                    try:
                        metric.compute()
                    except ValueError:
                        continue
                    self.log(f"{prefix}_{out}_{name}", metric, prog_bar=True, on_step=False, on_epoch=True, batch_size=len(mut_ddGs))
        return loss

    def configure_optimizers(self):
        ret = super().configure_optimizers()
        if isinstance(ret, dict) and "monitor" in ret:
            ret["monitor"] = "val_tobit_loss"
        return ret


def load_cfg(model, seed):
    cfg = OmegaConf.merge(
        OmegaConf.create({"platform": {"accel": "gpu", "thermompnn_dir": TMPNN}, "data_loc": {"rosetta_data": ROSETTA}}),
        OmegaConf.load(os.path.join(TMPNN, "examples/configs", CONFIGS[model])),
    )
    cfg.name = f"{model}_tobit_seed{seed}"
    cfg.data.seed = seed
    return parse_cfg(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["single", "epistatic"], required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_workers", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader

    pl.seed_everything(args.seed, workers=True)
    cfg = load_cfg(args.model, args.seed)
    cfg.training.num_workers = args.num_workers
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    os.chdir(os.path.join(TMPNN, "thermompnn"))

    train_ds = OctItemsTobitDataset(cfg, "train")
    val_ds = OctItemsTobitDataset(cfg, "val")
    collate = lambda b: collate_tobit(b, side_chains=cfg.data.side_chains)  # noqa: E731

    if args.smoke:
        idx_d = int(train_ds.df.index[train_ds.df["DIRECT"]].to_list()[0])
        idx_a = int(train_ds.df.index[~train_ds.df["DIRECT"]].to_list()[0]) if (~train_ds.df["DIRECT"]).any() else 1
        idx_c = int(train_ds.df.index[train_ds.df["cens"] != 0].to_list()[0]) if (train_ds.df["cens"] != 0).any() else 0
        b_tr = collate([train_ds[idx_d], train_ds[idx_a], train_ds[idx_c]])
        print(f"SMOKE {args.model}: batch len={len(b_tr)}, mut_ddGs={b_tr[10].shape}, dG_ref={b_tr[12].shape}, cens={b_tr[14].view(-1).tolist()}")
        model_pl = TransferModelPLv2SiameseTobit(cfg) if cfg.model.aggregation == "siamese" else TransferModelPLv2Tobit(cfg)
        loss = model_pl.shared_eval(b_tr, 0, "train")
        loss.backward()
        assert torch.isfinite(loss), f"Non-finite loss: {loss}"
        print(f"SMOKE {args.model} PASSED: loss={loss.item():.4f}")
        return

    train_loader = DataLoader(train_ds, collate_fn=collate, shuffle=cfg.training.shuffle, num_workers=cfg.training.num_workers, batch_size=cfg.training.batch_size)
    val_loader = DataLoader(val_ds, collate_fn=collate, shuffle=False, num_workers=cfg.training.num_workers, batch_size=cfg.training.batch_size)
    model_pl = TransferModelPLv2SiameseTobit(cfg) if cfg.model.aggregation == "siamese" else TransferModelPLv2Tobit(cfg)

    os.makedirs(args.out, exist_ok=True)
    ckpt = ModelCheckpoint(
        monitor="val_ddG_spearman",
        mode="max",
        dirpath=args.out,
        filename=cfg.name + "_{epoch:02d}_{val_ddG_spearman:.04f}",
        save_last=True,
    )
    trainer = pl.Trainer(
        callbacks=[ckpt],
        logger=pl.loggers.CSVLogger(args.out, name="csv"),
        log_every_n_steps=100,
        max_epochs=cfg.training.epochs,
        accelerator=cfg.platform.accel,
        devices=1,
        limit_train_batches=cfg.training.batch_fraction,
    )
    trainer.fit(model_pl, train_loader, val_loader)
    print("best checkpoint:", ckpt.best_model_path, ckpt.best_model_score)
    with open(os.path.join(args.out, "best_checkpoint.txt"), "w") as f:
        f.write(f"{ckpt.best_model_path}\n")


if __name__ == "__main__":
    main()
