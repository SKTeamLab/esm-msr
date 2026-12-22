#!/usr/bin/env python3
"""Build MutateEverything inputs for M1261 under $ME_DATA/m1261.

Reuses existing .a3m MSAs from $ME_DATA (125/133 proteins already exist across
external_test_feb / additional_test_march / etc.) and fetches any remaining
MSAs via the official ColabFold MMseqs2 API (https://api.colabfold.com).
"""
from __future__ import annotations

import io
import os
import shutil
import tarfile
import time
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[3]
M1261_CSV = REPO_ROOT / "data" / "preprocessed" / "m1261_mapped.csv"
ME_DATA = Path(os.environ.get("ME_DATA_DIR", str(REPO_ROOT / "baselines" / "mutate_everything" / "data")))
OUT_ROOT = ME_DATA / "m1261"


def canon(s: str) -> str:
    return ":".join(sorted(str(s).split(":"), key=lambda m: int(m[1:-1])))


def me_row(pdb_id: str, seq: str, mi: str, ddg: float, component: bool = False) -> dict:
    ms = mi.split(":")
    row = {
        "pdb_id": pdb_id,
        "mut_info": mi,
        "ddg": ddg,
        "wt_seq": seq,
        "uid": f"{pdb_id}_{mi}",
        "component": component,
    }
    for i, m in enumerate(ms, 1):
        row[f"fr{i}"] = m[0]
        row[f"pos{i}"] = int(m[1:-1])
        row[f"to{i}"] = m[-1]
    if len(ms) > 2:
        row["mut_fr_list"] = str([m[0] for m in ms])
        row["mut_pos_list"] = str([int(m[1:-1]) for m in ms])
        row["mut_to_list"] = str([m[-1] for m in ms])
    return row


def fetch_colabfold_msa(pdb_id: str, seq: str, out_a3m: Path) -> None:
    """Query ColabFold MMseqs2 API (env+uniref30) for a single sequence and save uniref.a3m."""
    host = "https://api.colabfold.com"
    headers = {"User-Agent": "esm-msr-benchmark-m1261"}
    r = requests.post(
        f"{host}/ticket/msa",
        data={"q": f">{pdb_id}\n{seq}\n", "mode": "all"},
        headers=headers,
        timeout=60,
    )
    r.raise_for_status()
    ticket = r.json()
    tid = ticket["id"]
    print(f"  [colabfold] {pdb_id} (L={len(seq)}): ticket {tid} ({ticket.get('status')})", flush=True)
    for _ in range(180):
        st = requests.get(f"{host}/ticket/{tid}", headers=headers, timeout=60).json()
        status = st.get("status")
        if status == "COMPLETE":
            break
        if status in ("ERROR", "MAINTENANCE"):
            raise RuntimeError(f"ColabFold error for {pdb_id}: {st}")
        time.sleep(3)
    else:
        raise TimeoutError(f"ColabFold timed out for {pdb_id}")

    dl = requests.get(f"{host}/result/download/{tid}", headers=headers, timeout=120)
    dl.raise_for_status()
    with tarfile.open(fileobj=io.BytesIO(dl.content), mode="r:gz") as tf:
        names = tf.getnames()
        # Prefer uniref.a3m (standard ColabFold UniRef30+BFD/MGnify MSA); combine bfd if present
        a3m_chunks = []
        for target in ("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m"):
            hits = [n for n in names if n.endswith(target)]
            if hits:
                raw = tf.extractfile(hits[0]).read().decode("utf-8", errors="ignore").replace("\x00", "")
                if a3m_chunks:
                    # Drop duplicate query header+seq from second file
                    lines = raw.splitlines()
                    if len(lines) >= 2 and lines[0].startswith(">"):
                        lines = lines[2:]
                    raw = "\n".join(lines) + "\n"
                a3m_chunks.append(raw)
        if not a3m_chunks:
            raise RuntimeError(f"No .a3m found in ColabFold tar for {pdb_id}: {names}")
        combined = "".join(a3m_chunks)
    out_a3m.parent.mkdir(parents=True, exist_ok=True)
    out_a3m.write_text(combined)
    n_seqs = sum(1 for ln in combined.splitlines() if ln.startswith(">"))
    print(f"  [colabfold] {pdb_id}: wrote {out_a3m} ({n_seqs} seqs)", flush=True)


def main():
    m = pd.read_csv(M1261_CSV)
    # Index all existing MSAs across ME_DATA by exact sequence and by PDB id
    seq_to_a3m: dict[str, Path] = {}
    id_to_a3m: dict[str, Path] = {}
    for root, _, files in os.walk(ME_DATA):
        if str(OUT_ROOT) in root:
            continue
        for fn in files:
            if fn.endswith(".fasta"):
                fp = Path(root) / fn
                stem = fp.stem
                a3m = Path(str(fp).replace("/fasta/", "/msa/").replace(".fasta", ".a3m"))
                if a3m.exists() and a3m.stat().st_size > 0:
                    seq = "".join(l.strip() for l in fp.read_text().splitlines() if not l.startswith(">"))
                    seq_to_a3m.setdefault(seq, a3m)
                    id_to_a3m.setdefault(stem, a3m)

    for sub in ("mutations", "fasta", "msa"):
        (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

    if "PDB" not in m.columns:
        m["PDB"] = m["code"].astype(str) + m["chain"].astype(str)
    mut_col = "mut_type" if "mut_type" in m.columns else "mut_info_seq_pos"
    m["mut_info_canon"] = m[mut_col].map(canon)
    rows = []
    n_reused, n_fetched = 0, 0
    for pdb_id, g in m.groupby("PDB", sort=True):
        seq = g["wt_seq"].iloc[0]
        # Write fasta
        fdir = OUT_ROOT / "fasta" / pdb_id
        fdir.mkdir(parents=True, exist_ok=True)
        (fdir / f"{pdb_id}.fasta").write_text(f">{pdb_id}\n{seq}\n")
        # Copy or fetch MSA
        a3m_dest = OUT_ROOT / "msa" / pdb_id / f"{pdb_id}.a3m"
        a3m_dest.parent.mkdir(parents=True, exist_ok=True)
        if not (a3m_dest.exists() and a3m_dest.stat().st_size > 0):
            src_a3m = seq_to_a3m.get(seq) or id_to_a3m.get(pdb_id)
            if src_a3m is not None:
                shutil.copy2(src_a3m, a3m_dest)
                n_reused += 1
            else:
                fetch_colabfold_msa(pdb_id, seq, a3m_dest)
                n_fetched += 1
        else:
            n_reused += 1

        # Deduplicated multi-mutant rows + component singles (for additive baseline)
        gu = g.drop_duplicates("mut_info_canon")
        singles_seen = set()
        for _, r in gu.iterrows():
            mi = r["mut_info_canon"]
            rows.append(me_row(pdb_id, seq, mi, -float(r["ddG"]), component=False))
            for tok in mi.split(":"):
                if tok not in singles_seen:
                    singles_seen.add(tok)
                    rows.append(me_row(pdb_id, seq, tok, 0.0, component=True))

    out_csv = OUT_ROOT / "mutations" / "m1261.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[build_m1261_me_data] Done: {m['PDB'].nunique()} proteins (reused={n_reused}, fetched={n_fetched}), {len(rows)} rows -> {out_csv}")


if __name__ == "__main__":
    main()
