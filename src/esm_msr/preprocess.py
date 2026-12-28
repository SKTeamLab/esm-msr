"""Structure downloading, cleaning, repair, and mutation-mapping utilities for ESM-MSR.

Provides PDB/AlphaFold structure retrieval (:func:`download_pdb`, :func:`get_alphafold_structure`),
non-canonical residue replacement (:func:`fix_noncanonical_residues`), Modeller loop/atom repair
(:func:`repair_pdb`), heavy-atom distance matrix calculation (:func:`compute_pairwise_heavy_atom_dist_matrix`),
PDB-to-sequence index alignment (:func:`get_pdb_to_seq_mapping`), variant DataFrame standardization
(:func:`standardize_input_df`), and a CLI for preprocessing external benchmark datasets.
"""
import ast
import requests
import pandas as pd
import numpy as np
import torch
import sys
import os
import tempfile
import shutil
import re
import argparse
import logging
import itertools

from esm.utils.structure.protein_chain import ProteinChain

from Bio import pairwise2
from Bio import PDB
from Bio.PDB import MMCIFParser, PDBParser, PDBIO
from Bio.PDB.PDBIO import Select

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent  # src/esm_msr/preprocess.py -> repo root

def parse_mutation_column_to_separate_columns(df, column_name):
    """
    Parse a DataFrame column containing mutation strings into separate columns
    for each mutation component (fr1, pos1, to1, fr2, pos2, to2, etc.).
    """
    result_df = df.copy(deep=True)
    
    max_mutations = 0
    for mutation_string in df[column_name]:
        if pd.isna(mutation_string) or mutation_string == '':
            continue
        
        mutations = mutation_string.split(':')
        max_mutations = max(max_mutations, len(mutations))
    
    for i in range(1, max_mutations + 1):
        result_df[f'fr{i}'] = None
        result_df[f'pos{i}'] = None
        result_df[f'to{i}'] = None
    
    for idx, mutation_string in result_df[column_name].items():
        if pd.isna(mutation_string) or mutation_string == '':
            continue
  
        mutations = mutation_string.split(':')
        
        for i, part in enumerate(mutations, 1):
            match = re.match(r'([A-Za-z])(\d+)([A-Za-z])', part)
            
            if match:
                result_df.at[idx, f'fr{i}'] = match.group(1)
                result_df.at[idx, f'pos{i}'] = int(match.group(2))
                result_df.at[idx, f'to{i}'] = match.group(3)
            else:
                raise AssertionError(f"Could not parse mutation '{part}' in string '{mutation_string}'. Ensure strictly formatted identifiers.")
    
    return result_df

def download_pdb(pdb_id, output_dir='.', file_format='pdb', get_fasta=True, dataset=None):
    """Download an experimental PDB/mmCIF structure (and optionally its FASTA) from RCSB."""
    pdb_id = pdb_id.lower().strip()
    os.makedirs(output_dir, exist_ok=True)
    
    result = {'pdb': None, 'fasta': None}
    
    if file_format.lower() == 'pdb':
        file_ext = '.pdb'
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    elif file_format.lower() == 'cif':
        file_ext = '.cif'
        url = f"https://files.rcsb.org/download/{pdb_id}.cif"
    else:
        raise ValueError("Format must be 'pdb' or 'cif'")
    
    output_file = os.path.join(output_dir, f"{pdb_id}{file_ext}")
    
    try:
        response = requests.get(url)
        response.raise_for_status() 
        
        with open(output_file, 'wb') as f:
            f.write(response.content)
        print(f"Downloaded {pdb_id} structure to {output_file}")
        result['pdb'] = output_file
    except requests.exceptions.RequestException as e:
        print(f"Failed to download {pdb_id} structure: {str(e)}")
    
    if get_fasta:
        fasta_url = f"https://www.rcsb.org/fasta/entry/{pdb_id}"
        fasta_file = os.path.join(output_dir, f"{pdb_id}.fasta")
        
        try:
            fasta_response = requests.get(fasta_url)
            fasta_response.raise_for_status()
            
            with open(fasta_file, 'wb') as f:
                f.write(fasta_response.content)
            print(f"Downloaded {pdb_id} sequence to {fasta_file}")
            result['fasta'] = fasta_file
        except requests.exceptions.RequestException as e:
            print(f"Failed to download {pdb_id} sequence: {str(e)}")
    
    return result

def get_alphafold_structure(uniprot_id, output_file, sequence):
    """Download an AlphaFold DB structure for ``uniprot_id`` and write its companion FASTA."""
    result = {'pdb': None, 'fasta': output_file.replace('.pdb', '.fasta')}
    with open(output_file.replace('.pdb', '.fasta'), 'w') as file:
        file.write(f'>{uniprot_id}\n{sequence}')

    base_url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_v6.pdb"
    
    response = requests.get(base_url)
    if response.status_code == 200:
        with open(output_file, 'w') as file:
            file.write(response.text)
            result['pdb'] = output_file
        print(f"AlphaFold structure for {uniprot_id} saved to {output_file}")
    else:
        print(f"Structure for UniProt ID {uniprot_id} not found. Status code: {response.status_code}")

    return result

def remove_caps(input_pdb, verbose=True):
    """Strip terminal ACE/NME capping residues in-place from a PDB file."""
    parser = PDBParser(QUIET=True)
    original_model = parser.get_structure('original', input_pdb)[0]

    residues_to_remove = []
    for chain in original_model.get_chains():
        for residue in chain:
            res_name = residue.get_resname()
            if res_name in ['ACE', 'NME']:
                residues_to_remove.append((chain.id, residue.id))
    
    if residues_to_remove and verbose:
        print(f"Removing capping groups: {residues_to_remove}")
    
    for chain_id, res_id in residues_to_remove:
        try:
            chain = original_model[chain_id]
            chain.detach_child(res_id)
        except Exception as e:
            if verbose: print(f"Could not remove {chain_id}:{res_id} - {str(e)}")

    io = PDBIO()
    io.set_structure(original_model)
    io.save(input_pdb)

def remove_heteroatoms(pdb_file, output_file, verbose=False):
    """Write a copy of ``pdb_file`` keeping only standard polymer residues (empty hetero flag)."""
    pdb_file = os.path.abspath(pdb_file)
    output_file = os.path.abspath(output_file)
    
    if not os.path.exists(pdb_file):
        if verbose: print(f"Error: Input file {pdb_file} does not exist.")
        return False

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('structure', pdb_file)
    
    class StandardResidueSelect(Select):
        def accept_residue(self, residue):
            hetero_flag = residue.id[0]
            if hetero_flag != ' ':
                return False
            else:
                return True

    io = PDBIO()
    io.set_structure(structure)
    io.save(output_file, select=StandardResidueSelect())
    
    if verbose:
        print(f"Cleaned structure saved to {output_file}")
        
    return True

_STD_AA_SET = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY",
    "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
    "THR", "TRP", "TYR", "VAL",
})

# Common modified polymer amino acids -> canonical 3-letter parent (used for BioPython fallback when OpenMM/PDBFixer is unavailable).
_FALLBACK_NONCANONICAL_MAP = {
    "MSE": "MET", "SEP": "SER", "TPO": "THR", "PTR": "TYR",
    "CSO": "CYS", "CSD": "CYS", "CME": "CYS", "OCS": "CYS", "CSS": "CYS", "CYX": "CYS", "SMC": "CYS",
    "HYP": "PRO", "MLY": "LYS", "M3L": "LYS", "KCX": "LYS", "ALY": "LYS", "LLP": "LYS",
    "PCA": "GLU", "GLH": "GLU", "ASH": "ASP", "NLE": "LEU",
    "HIE": "HIS", "HID": "HIS", "HIP": "HIS", "NEP": "HIS",
}

_CANONICAL_BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT", "CB"})


def _is_noncanonical_polymer_residue(residue) -> bool:
    """Return True if a residue is a non-standard amino acid (excluding waters and non-peptide ligands)."""
    resname = residue.get_resname().strip().upper()
    if resname in _STD_AA_SET:
        return False
    if resname in _FALLBACK_NONCANONICAL_MAP:
        return True
    hetflag = residue.get_id()[0]
    if hetflag == " ":
        return True
    atom_names = {atom.get_name().strip().upper() for atom in residue.get_atoms()}
    return {"N", "CA", "C"}.issubset(atom_names)


def _extract_pdb_experimental_headers(pdb_file: str) -> str:
    """Return leading EXPDTA/CRYST1 header lines from a PDB file so rewrites preserve experimental detection."""
    kept = []
    try:
        with open(pdb_file, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                rec = line[:6].strip()
                if rec in ("ATOM", "HETATM"):
                    break
                if rec in ("EXPDTA", "CRYST1"):
                    kept.append(line if line.endswith("\n") else line + "\n")
    except OSError:
        return ""
    return "".join(kept)


def _prepend_pdb_headers(pdb_file: str, header_text: str) -> None:
    """Prepend saved EXPDTA/CRYST1 header lines to ``pdb_file`` when not already present."""
    if not header_text:
        return
    with open(pdb_file, "r", encoding="utf-8", errors="ignore") as fh:
        body = fh.read()
    lines_to_add = []
    for hdr_line in header_text.splitlines(keepends=True):
        rec = hdr_line[:6].strip()
        if not any(b.startswith(rec) for b in body.splitlines()[:20]):
            lines_to_add.append(hdr_line)
    if lines_to_add:
        with open(pdb_file, "w", encoding="utf-8") as fh:
            fh.write("".join(lines_to_add) + body)


def _fix_noncanonical_biopython_fallback(input_pdb, output_pdb, verbose=False):
    """Pure-BioPython fallback converting common modified residues (e.g. MSE -> MET) when PDBFixer/OpenMM cannot be loaded."""
    saved_headers = _extract_pdb_experimental_headers(input_pdb)
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("fallback", input_pdb)
    converted = []
    unmapped = []

    for model in structure:
        for chain in model:
            retarget = []
            for residue in list(chain):
                if not _is_noncanonical_polymer_residue(residue):
                    continue
                resname = residue.get_resname().strip().upper()
                target = _FALLBACK_NONCANONICAL_MAP.get(resname)
                res_id = residue.get_id()
                if target is None:
                    unmapped.append(f"{chain.id}:{res_id[1]}({resname})")
                    continue
                # For selenomethionine (MSE -> MET), rename SE -> SD (sulfur) to preserve all heavy atoms.
                if resname == "MSE":
                    if "SE" in residue and "SD" not in residue:
                        se_atom = residue["SE"]
                        residue.detach_child("SE")
                        se_atom.id = "SD"
                        se_atom.name = "SD"
                        se_atom.fullname = " SD "
                        se_atom.element = "S"
                        residue.add(se_atom)
                else:
                    # Drop modification-only heteroatoms (e.g. phosphate on SEP/TPO/PTR) while keeping backbone + CB.
                    for atom in list(residue):
                        if atom.get_name().strip().upper() not in _CANONICAL_BACKBONE_ATOMS:
                            residue.detach_child(atom.get_id())
                residue.resname = target
                retarget.append((residue, (" ", res_id[1], res_id[2])))
                converted.append(f"{chain.id}:{res_id[1]} {resname}->{target}")

            # Two-pass ID update prevents sibling-ID collisions when clearing hetflag to ' '.
            for idx_tmp, (res, _) in enumerate(retarget, start=1):
                res.id = (" ", 200000 + idx_tmp, " ")
            for res, new_id in retarget:
                res.id = new_id

    if verbose:
        if converted:
            print(f"BioPython fallback converted {len(converted)} non-canonical residue(s): {', '.join(converted)}")
        if unmapped:
            print(f"BioPython fallback skipped unmapped non-canonical residue(s): {', '.join(unmapped)}")

    io = PDBIO()
    io.set_structure(structure)
    io.save(output_pdb)
    _prepend_pdb_headers(output_pdb, saved_headers)
    return output_pdb


_PDB_SINGLE_CHAR_CHAINS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz"


def is_mmcif_path(path) -> bool:
    """Return True when ``path`` refers to an mmCIF structure file (``.cif`` / ``.mmcif``)."""
    if not path:
        return False
    return Path(str(path)).suffix.lower() in (".cif", ".mmcif")


def convert_mmcif_to_pdb(cif_file, output_pdb, target_chain=None):
    """Convert model 0 of an mmCIF file to a PDB file suitable for ESM3 / PDBFixer.

    - Preserves ``_exptl.method`` as an ``EXPDTA`` header line so experimental vs.
      predicted (AlphaFold3/Boltz) pLDDT detection stays accurate.
    - When ``target_chain`` is specified (single chain or comma-separated chains),
      isolates only those chain(s) so large multi-subunit complexes never exceed
      PDB's 99,999-atom limit or collide multi-character chain IDs.
    - Remaps any multi-character mmCIF chain ID (e.g. ``'AA'``) to an unused
      1-character PDB chain ID (e.g. ``'A'``) and returns ``(output_pdb, effective_chain)``.
    - Skips non-polymer ``HETATM`` ligands with >3-character CCD names so ``PDBIO``
      never writes column-shifted PDB lines.
    """
    if not os.path.isfile(cif_file):
        raise AssertionError(f"mmCIF file not found at: {cif_file}")

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("mmcif_in", cif_file)
    models = list(structure.get_models())
    if not models:
        raise AssertionError(f"mmCIF file '{cif_file}' contains no structural models.")
    model = models[0]

    # Preserve experimental method header for downstream is_experimental_pdb() detection.
    expdta_header = ""
    mmcif_dict = getattr(parser, "_mmcif_dict", None) or {}
    raw_methods = mmcif_dict.get("_exptl.method")
    if raw_methods:
        if isinstance(raw_methods, str):
            raw_methods = [raw_methods]
        methods = [str(m).strip() for m in raw_methods if str(m).strip() not in ("", "?", ".")]
        if methods:
            expdta_header = f"EXPDTA    {'; '.join(methods)}\n"

    available_chains = [c.id for c in model]
    effective_chain = None

    if target_chain is not None and str(target_chain).strip():
        req_chains = [c.strip() for c in str(target_chain).split(",") if c.strip()]
        for ch_id in req_chains:
            if ch_id not in model:
                raise AssertionError(
                    f"Chain '{ch_id}' not found in mmCIF '{cif_file}'. Available chains: {available_chains}"
                )
        req_set = set(req_chains)
        for ch in list(model):
            if ch.id not in req_set:
                model.detach_child(ch.id)

        used_single = {cid for cid in req_chains if len(cid) == 1}
        remap = {}
        for cid in req_chains:
            if len(cid) == 1:
                remap[cid] = cid
            else:
                new_id = next((c for c in _PDB_SINGLE_CHAR_CHAINS if c not in used_single), None)
                if new_id is None:
                    raise AssertionError(
                        f"Could not allocate a 1-character PDB chain ID for mmCIF chain '{cid}'."
                    )
                used_single.add(new_id)
                remap[cid] = new_id

        # Two-pass chain rename avoids sibling-ID collisions inside BioPython's Model.
        chains_to_rename = [model[cid] for cid in req_chains if remap[cid] != cid]
        for idx_tmp, ch in enumerate(chains_to_rename):
            ch.id = f"__tmp_{idx_tmp}__"
        for ch, orig_id in zip(chains_to_rename, [cid for cid in req_chains if remap[cid] != cid]):
            ch.id = remap[orig_id]

        effective_chain = ",".join(remap[cid] for cid in req_chains)
    else:
        all_ids = [c.id for c in model]
        used_single = {cid for cid in all_ids if len(cid) == 1}
        to_rename = []
        for cid in all_ids:
            if len(cid) != 1:
                new_id = next((c for c in _PDB_SINGLE_CHAR_CHAINS if c not in used_single), None)
                if new_id is None:
                    raise AssertionError(
                        f"mmCIF '{cif_file}' has too many chains to convert all chains to PDB; specify --chain."
                    )
                used_single.add(new_id)
                to_rename.append((model[cid], new_id))
        for idx_tmp, (ch, _) in enumerate(to_rename):
            ch.id = f"__tmp_{idx_tmp}__"
        for ch, new_id in to_rename:
            ch.id = new_id

    class _PDBSafeSelect(Select):
        def accept_residue(self, residue):
            if residue.id[0] != " " and len(residue.get_resname().strip()) > 3:
                return False
            return True

    out_parent = os.path.dirname(os.path.abspath(output_pdb))
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)

    io = PDBIO()
    io.set_structure(model)
    io.save(output_pdb, select=_PDBSafeSelect())

    if expdta_header:
        with open(output_pdb, "r", encoding="utf-8", errors="ignore") as fh:
            body = fh.read()
        with open(output_pdb, "w", encoding="utf-8") as fh:
            fh.write(expdta_header + body)

    return output_pdb, effective_chain


def fix_noncanonical_residues(input_pdb, output_pdb, verbose=False):
    """Replace non-canonical residues with canonical equivalents via PDBFixer while preserving chain IDs and PDB numbering."""
    saved_headers = _extract_pdb_experimental_headers(input_pdb)
    parser = PDBParser(QUIET=True)
    original_model = parser.get_structure('original', input_pdb)[0]
    
    original_chains = []
    for chain in original_model:
        if chain.id not in [c[0] for c in original_chains]:
            num_residues = len(list(chain.get_residues()))
            original_chains.append((chain.id, num_residues))
    
    std_aa = _STD_AA_SET
    noncanonical_residues = {}
    for chain in original_model:
        for residue in chain:
            if _is_noncanonical_polymer_residue(residue):
                res_id = residue.get_id()[1]
                res_key = f"{chain.id}:{res_id}"
                noncanonical_residues[res_key] = residue.get_resname()

    # Fast path: when no non-canonical polymer residues exist, avoid importing PDBFixer / OpenMM entirely.
    if not noncanonical_residues:
        if os.path.abspath(input_pdb) != os.path.abspath(output_pdb):
            shutil.copyfile(input_pdb, output_pdb)
        if verbose:
            print(f"No non-canonical residues found in {input_pdb}; skipped PDBFixer.")
        return output_pdb

    # imported here: only needed when non-canonical polymer residues are actually present
    try:
        from pdbfixer import PDBFixer
        from openmm.app import PDBFile
    except (ImportError, OSError) as exc:
        logging.warning(
            "PDBFixer/OpenMM could not be imported (%s). Falling back to BioPython non-canonical residue "
            "replacement for %d residue(s). On macOS, install OpenMM via 'conda install -c conda-forge openmm pdbfixer' "
            "if full PDBFixer functionality is needed.",
            exc,
            len(noncanonical_residues),
        )
        return _fix_noncanonical_biopython_fallback(input_pdb, output_pdb, verbose=verbose)

    fixer = PDBFixer(input_pdb)
    fixer.findNonstandardResidues()
    
    original_topology = {}
    for chain in fixer.topology.chains():
        chain_dict = {}
        for residue in chain.residues():
            chain_dict[residue.id] = residue.name
        original_topology[chain.id] = chain_dict
    
    fixer.replaceNonstandardResidues()

    used_keep_ids = False
    with tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False) as tf:
        temp_output = tf.name
        try:
            # keepIds=True preserves original chain IDs across internal TER breaks
            # (e.g. GFP/1EMA chromophore CRO) as well as negative residue numbers & insertion codes.
            PDBFile.writeFile(fixer.topology, fixer.positions, tf, keepIds=True)
            used_keep_ids = True
        except ValueError:
            tf.seek(0)
            tf.truncate()
            PDBFile.writeFile(fixer.topology, fixer.positions, tf, keepIds=False)

    try:
        fixed = parser.get_structure('fixed', temp_output)
    finally:
        if os.path.exists(temp_output):
            os.remove(temp_output)

    chain_id_map = {}
    if used_keep_ids:
        for model in fixed:
            for chain in model:
                chain_id_map[chain.id] = chain.id
    else:
        # Fallback when keepIds=True failed (e.g. >9999 resnum): map segments using OpenMM's
        # actual topology chain IDs (not unique original_chains, which breaks on internal TER splits).
        topo_chain_ids = [ch.id for ch in fixer.topology.chains()]
        fixed_chains = []
        for model in fixed:
            for chain in model:
                if chain.id not in [c[0] for c in fixed_chains]:
                    num_residues = len(list(chain.get_residues()))
                    fixed_chains.append((chain.id, num_residues))

        if len(topo_chain_ids) == len(fixed_chains):
            for (fixed_id, _), orig_id in zip(fixed_chains, topo_chain_ids):
                chain_id_map[fixed_id] = orig_id
        else:
            original_idx = 0
            for fixed_id, _ in fixed_chains:
                while original_idx < len(original_chains) and original_chains[original_idx][1] == 0:
                    original_idx += 1
                if original_idx < len(original_chains):
                    chain_id_map[fixed_id] = original_chains[original_idx][0]
                    original_idx += 1

        for model in fixed:
            # Merge any chains whose restored orig_id collides (e.g. internal TER split of chain A).
            merged_targets = {}
            for chain in list(model):
                target_id = chain_id_map.get(chain.id, chain.id)
                if target_id not in merged_targets:
                    merged_targets[target_id] = chain
                else:
                    dest_chain = merged_targets[target_id]
                    for res in list(chain):
                        chain.detach_child(res.id)
                        dest_chain.add(res)
                    model.detach_child(chain.id)
            for idx_tmp, ch in enumerate(merged_targets.values()):
                ch.id = f"__tmp_{idx_tmp}__"
            for target_id, ch in merged_targets.items():
                ch.id = target_id

        # Restore Original PDB Numbering
        topo_residues = list(fixer.topology.residues())
        fixed_residues = list(fixed.get_residues())

        if len(topo_residues) == len(fixed_residues):
            target_ids = []
            for t_res, f_res in zip(topo_residues, fixed_residues):
                # OpenMM Topology stores the PDB residue number in t_res.id (including negatives like '-2')
                # and any insertion code in t_res.insertionCode (e.g. 'A').
                raw_id = str(t_res.id).strip()
                match = re.match(r"^(-?\d+)([a-zA-Z]?)$", raw_id)
                if match:
                    res_seq = int(match.group(1))
                    ic_attr = str(getattr(t_res, "insertionCode", "") or "").strip()
                    icode = (match.group(2) or ic_attr or " ")[0]
                    target_ids.append((f_res, (f_res.id[0], res_seq, icode)))
            # Two-pass ID reassignment avoids BioPython sibling-ID collisions when restoring original numbering.
            for idx_tmp, (f_res, _) in enumerate(target_ids, start=1):
                f_res.id = (f_res.id[0], 100000 + idx_tmp, " ")
            for f_res, orig_id in target_ids:
                f_res.id = orig_id
        elif verbose:
            print("Warning: PDBFixer dropped residues; could not perfectly map original PDB indices back to intermediate file.")
    # -----------------------------------------------

    if verbose:
        new_topology = {}
        for model in fixed:
            for chain in model:
                chain_dict = {}
                for residue in chain:
                    res_id = residue.get_id()[1]
                    res_name = residue.get_resname()
                    chain_dict[res_id] = res_name
                new_topology[chain.id] = chain_dict
        
        changes = []
        for orig_chain_id, orig_chain_data in original_topology.items():
            new_chain_id = None
            for fixed_id, orig_id in chain_id_map.items():
                if orig_id == orig_chain_id:
                    new_chain_id = orig_id
                    break
            
            if new_chain_id and new_chain_id in new_topology:
                for res_id, old_name in orig_chain_data.items():
                    if res_id in new_topology[new_chain_id]:
                        new_name = new_topology[new_chain_id][res_id]
                        if old_name != new_name and old_name not in std_aa:
                            changes.append(f"Chain {new_chain_id}, Residue {res_id}: {old_name} → {new_name}")
        
        if changes:
            print(f"\nNon-canonical residues replaced in {input_pdb}:")
            for change in changes:
                print(f"  {change}")
            print(f"Total: {len(changes)} residues replaced\n")
        else:
            print(f"No non-canonical residues were replaced in {input_pdb}")

        remaining_nonstandard = {}
        for model in fixed:
            for chain in model:
                residues_to_remove = []
                for residue in chain:
                    resname = residue.get_resname()
                    if resname not in std_aa:
                        res_id = residue.get_id()[1]
                        res_key = f"{chain.id}:{res_id}"
                        remaining_nonstandard[res_key] = resname
                        residues_to_remove.append(residue.id)
                
                for res_id in residues_to_remove:
                    try:
                        chain.detach_child(res_id)
                        if verbose:
                            print(f"Removed non-standard residue: Chain {chain.id}, Residue {res_id[1]}: {remaining_nonstandard[f'{chain.id}:{res_id[1]}']}")
                    except Exception as e:
                        if verbose:
                            print(f"Failed to remove residue: Chain {chain.id}, Residue {res_id[1]}: {str(e)}")

        if remaining_nonstandard and verbose:
            print(f"\nRemoved {len(remaining_nonstandard)} remaining non-standard residues that PDBFixer couldn't convert")

    io = PDBIO()
    io.set_structure(fixed)
    io.save(output_pdb)
    _prepend_pdb_headers(output_pdb, saved_headers)

    return output_pdb

def renumber_pdb(pdb_file, output_file):
    """Sequentially renumber residues from 1 per chain using a two-pass offset to avoid ID collisions."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('structure', pdb_file)

    offset = 10000
    for model in structure:
        for chain in model:
            for i, residue in enumerate(chain.get_list(), start=1):
                residue.id = (' ', i + offset, ' ')

    for model in structure:
        for chain in model:
            residues = sorted(chain.get_list(), key=lambda res: res.get_id()[1])
            for i, residue in enumerate(residues, start=1):
                residue.id = (' ', i, ' ')

    io = PDBIO()
    io.set_structure(structure)
    io.save(output_file)

CANONICAL_CORE_COLUMNS = (
    'uid', 'code', 'chain', 'mut_type', 'mut_type_pdb',
    'ddG', 'target_type', 'n_mut', 'pdb_file', 'wt_seq', 'mut_seq',
)

AA1_TO_3 = {
    'A': 'ALA', 'C': 'CYS', 'D': 'ASP', 'E': 'GLU', 'F': 'PHE',
    'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'K': 'LYS', 'L': 'LEU',
    'M': 'MET', 'N': 'ASN', 'P': 'PRO', 'Q': 'GLN', 'R': 'ARG',
    'S': 'SER', 'T': 'THR', 'V': 'VAL', 'W': 'TRP', 'Y': 'TYR',
}


def _sort_mut_tokens(mut_str: str) -> str:
    """Sort colon-delimited 1-based sequence mutations in ascending position order."""
    tokens = [t.strip() for t in str(mut_str).split(':') if t.strip()]
    return ':'.join(sorted(tokens, key=lambda m: int(m[1:-1])))


def _clean_rel_pdb_path(p: str, struct_rel_prefix: str = 'data/structures') -> str:
    """Normalize a structure path to ``data/structures/<filename>``."""
    s = str(p).replace('\\', '/')
    marker = '/data/structures/'
    if marker in s:
        return struct_rel_prefix.rstrip('/') + '/' + s.split(marker, 1)[1]
    if s.startswith('data/structures/'):
        return struct_rel_prefix.rstrip('/') + '/' + s[len('data/structures/'):]
    return struct_rel_prefix.rstrip('/') + '/' + os.path.basename(s)


def normalize_mapped_df(
    df: pd.DataFrame,
    dataset_name: str = None,
    struct_rel_prefix: str = 'data/structures',
) -> pd.DataFrame:
    """Normalize a preprocessed external benchmark DataFrame into the canonical ``*_mapped.csv`` schema.

    Canonical core columns (always present, zero NaNs):
      ``uid, code, chain, mut_type, mut_type_pdb, ddG, target_type, n_mut, pdb_file, wt_seq, mut_seq``

    Preserved dataset-specific metadata (only when applicable & clean):
      - ``wt_code`` on ``ssym`` (direct/reverse WT structure pairing)
      - ``pH`` / ``temp`` (when present, numeric, and NaN-free; ``T`` is normalized to ``temp``)
      - ``y_orig``, ``curation_action``, ``curation_reason`` on ``ptmulc`` and ``m1261c``
    """
    src = df.copy()
    if 'uid' not in src.columns and src.index.name == 'uid':
        src = src.reset_index()
    src = src.reset_index(drop=True)

    ds_key = (dataset_name or '').strip().lower()
    out = pd.DataFrame(index=src.index)

    out['code'] = src['code'].astype(str)
    out['chain'] = src['chain'].astype(str)

    # 1-based structure-sequence mutation string, colon-separated & position-sorted
    if 'mut_type' in src.columns and src['mut_type'].notna().all():
        out['mut_type'] = src['mut_type'].map(_sort_mut_tokens)
    elif 'mut_info_seq_pos' in src.columns and src['mut_info_seq_pos'].notna().all():
        out['mut_type'] = src['mut_info_seq_pos'].map(_sort_mut_tokens)
    elif {'wild_type', 'seq_pos', 'mutation'}.issubset(src.columns):
        out['mut_type'] = (
            src['wild_type'].astype(str)
            + src['seq_pos'].astype(int).astype(str)
            + src['mutation'].astype(str)
        )
    elif {'wt_seq', 'mut_seq'}.issubset(src.columns):
        derived = []
        for ws, ms in zip(src['wt_seq'].astype(str), src['mut_seq'].astype(str)):
            if len(ws) != len(ms):
                raise AssertionError(f"Sequence length mismatch deriving mut_type: {len(ws)} vs {len(ms)}")
            toks = [f"{a}{i + 1}{b}" for i, (a, b) in enumerate(zip(ws, ms)) if a != b]
            if not toks:
                raise AssertionError("Zero sequence differences found when deriving mut_type")
            derived.append(':'.join(toks))
        out['mut_type'] = derived
    else:
        raise KeyError("Cannot construct canonical 'mut_type' from DataFrame columns")

    # PDB-numbered mutation string
    if 'mut_type_pdb' in src.columns and src['mut_type_pdb'].notna().all():
        out['mut_type_pdb'] = src['mut_type_pdb'].astype(str)
    elif 'mut_info' in src.columns and src['mut_info'].notna().all():
        out['mut_type_pdb'] = src['mut_info'].astype(str)
    elif 'PDB_Mut' in src.columns and src['PDB_Mut'].notna().all():
        out['mut_type_pdb'] = src['PDB_Mut'].astype(str)
    elif {'wild_type', 'position', 'mutation'}.issubset(src.columns):
        pos_s = src['position'].map(lambda v: str(int(v)) if isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer() else str(v).strip())
        out['mut_type_pdb'] = src['wild_type'].astype(str) + pos_s + src['mutation'].astype(str)
    else:
        raise KeyError("Cannot construct canonical 'mut_type_pdb' from DataFrame columns")

    # Canonical uid (preserve existing when provided)
    if 'uid' in src.columns and src['uid'].notna().all():
        out['uid'] = src['uid'].astype(str)
    else:
        out['uid'] = out['code'] + out['chain'] + '_' + out['mut_type_pdb']

    # Canonical unfolding-positive target + target_type
    is_dtm = (
        ds_key == 's571'
        or ('dTm' in src.columns and 'ddG' not in src.columns)
        or ('target_type' in src.columns and (src['target_type'].astype(str) == 'dTm').all())
    )
    if is_dtm:
        raw_y = src['dTm'] if 'dTm' in src.columns else src['ddG']
        out['ddG'] = pd.to_numeric(raw_y, errors='raise').astype('float64')
        out['target_type'] = 'dTm'
    else:
        if 'ddG' not in src.columns:
            raise KeyError("Missing required target column 'ddG'")
        out['ddG'] = pd.to_numeric(src['ddG'], errors='raise').astype('float64')
        out['target_type'] = 'ddG'

    out['n_mut'] = out['mut_type'].map(lambda s: len(str(s).split(':'))).astype(int)
    out['pdb_file'] = src['pdb_file'].map(lambda p: _clean_rel_pdb_path(p, struct_rel_prefix=struct_rel_prefix))
    out['wt_seq'] = src['wt_seq'].astype(str)
    out['mut_seq'] = src['mut_seq'].astype(str)

    # Validate zero NaNs in core columns and exact wt_seq / mut_seq consistency
    for col in CANONICAL_CORE_COLUMNS:
        if out[col].isna().any():
            raise AssertionError(f"Canonical column '{col}' contains NaNs")
    for idx, (mt_s, ws, ms) in enumerate(zip(out['mut_type'], out['wt_seq'], out['mut_seq'])):
        if len(ws) != len(ms):
            raise AssertionError(f"Row {idx}: len(wt_seq)={len(ws)} != len(mut_seq)={len(ms)}")
        seq_list = list(ws)
        for tok in str(mt_s).split(':'):
            wt_aa, pos, mt_aa = tok[0], int(tok[1:-1]), tok[-1]
            if pos < 1 or pos > len(ws) or ws[pos - 1] != wt_aa:
                raise AssertionError(
                    f"Row {idx} ({out.at[idx, 'uid']}): mutation '{tok}' mismatches wt_seq at pos {pos}"
                )
            seq_list[pos - 1] = mt_aa
        if ''.join(seq_list) != ms:
            raise AssertionError(f"Row {idx} ({out.at[idx, 'uid']}): mut_seq inconsistent with wt_seq + {mt_s}")

    # Reorder core columns strictly
    out = out[list(CANONICAL_CORE_COLUMNS)].copy()

    # Optional dataset-specific metadata
    if ds_key == 'ssym' or (ds_key == '' and 'wt_code' in src.columns and src['wt_code'].notna().all()):
        if 'wt_code' not in src.columns or src['wt_code'].isna().any():
            raise AssertionError("ssym requires non-null 'wt_code'")
        out['wt_code'] = src['wt_code'].astype(str)

    if 'pH' in src.columns:
        ph_num = pd.to_numeric(src['pH'], errors='coerce')
        if ph_num.notna().all():
            out['pH'] = src['pH']

    temp_col = 'temp' if 'temp' in src.columns else ('T' if 'T' in src.columns else None)
    if temp_col is not None:
        t_num = pd.to_numeric(src[temp_col], errors='coerce')
        if t_num.notna().all():
            out['temp'] = src[temp_col]

    if ds_key in ('ptmulc', 'm1261c') or {'y_orig', 'curation_action', 'curation_reason'}.issubset(src.columns):
        out['y_orig'] = pd.to_numeric(src['y_orig'], errors='raise').astype('float64')
        out['curation_action'] = src['curation_action'].astype(str)
        out['curation_reason'] = src['curation_reason'].fillna('').astype(str)

    return out


def _extract_sequence_for_chain_from_fasta(sequence_file: str, chain_id: str, fallback_seq: str = None) -> str:
    """Resolve the full-length 1-letter sequence for ``chain_id`` from an RCSB/AF FASTA file."""
    strong_match_seq = None
    weak_match_seq = None
    generic_match_seq = None
    current_header = None
    current_seq_parts = []

    def process_record(header, sequence):
        nonlocal strong_match_seq, weak_match_seq, generic_match_seq
        if not all(c in "ACTG" for c in sequence[:20]):
            chain_block_match = re.search(r'Chain(s)?\s+([^|]+)', header)
            if chain_block_match:
                chain_str = chain_block_match.group(2).strip()
                for part in [p.strip() for p in chain_str.split(',')]:
                    part_match = re.match(r'([^\[\s]+)(?:\[auth\s+([^\]]+)\])?', part)
                    if part_match:
                        pdb_c, auth_c = part_match.group(1), part_match.group(2)
                        if auth_c and auth_c == chain_id:
                            strong_match_seq = sequence
                        elif pdb_c == chain_id:
                            weak_match_seq = sequence
            if f"Chain {chain_id}" in header or f"Chains {chain_id}" in header:
                generic_match_seq = sequence
            elif chain_id in header and generic_match_seq is None:
                generic_match_seq = sequence

    with open(sequence_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if current_header:
                    process_record(current_header, "".join(current_seq_parts))
                current_header = line
                current_seq_parts = []
            else:
                current_seq_parts.append(line)
        if current_header:
            process_record(current_header, "".join(current_seq_parts))

    complete_seq = strong_match_seq or weak_match_seq or generic_match_seq
    if complete_seq is None:
        logging.warning(f"Could not find sequence for chain {chain_id} in {sequence_file}")
        complete_seq = fallback_seq or ''
    return complete_seq.strip('X')


def _merge_repaired_chain_with_all_chains(original_pdb_path: str, repaired_chain_pdb: str, chain_id: str, output_file: str):
    """Merge ``repaired_chain_pdb`` back into ``original_pdb_path`` preserving chain order."""
    parser = PDBParser(QUIET=True)
    original_structure = parser.get_structure('original', original_pdb_path)
    target_model = original_structure[0]

    repaired_ref_structure = parser.get_structure('repaired_ref', repaired_chain_pdb)
    repaired_chain_obj = repaired_ref_structure[0][chain_id]

    original_order = [c.id for c in target_model]
    original_order.remove(chain_id)
    original_order.insert(0, chain_id)

    chains_to_add = {}
    for c in target_model:
        chains_to_add[c.id] = repaired_chain_obj if c.id == chain_id else c

    for cid in original_order:
        if target_model.has_id(cid):
            target_model.detach_child(cid)
    for cid in original_order:
        if cid in chains_to_add:
            target_model.add(chains_to_add[cid])

    io = PDBIO()
    io.set_structure(original_structure)
    io.save(output_file)


def _repair_pdb_pdbfixer(
    isolated_pdb: str,
    pdb_file: str,
    output_file: str,
    sequence_file: str = None,
    chain_id: str = 'A',
    verbose: bool = False,
    return_all_chains: bool = True,
) -> bool:
    """Repair missing residues (from ``sequence_file`` or SEQRES) and heavy atoms using PDBFixer."""
    try:
        from pdbfixer import PDBFixer
        from openmm.app import PDBFile
    except (ImportError, OSError) as exc:
        raise ImportError(
            f"PDBFixer/OpenMM could not be imported ({exc}). --model_missing_regions requires a working "
            "OpenMM + PDBFixer install. On x86_64 macOS (Intel or Rosetta), PyPI openmm==8.6.1 has a broken "
            "wheel; run `pip install 'openmm==8.6.0' pdbfixer` (or create a fresh conda env and install "
            "`conda install -c conda-forge openmm pdbfixer` BEFORE running `pip install -e .`)."
        ) from exc

    pdb_seq = get_seq(isolated_pdb, chain_id)
    complete_seq = pdb_seq
    if sequence_file:
        if not os.path.isabs(sequence_file):
            sequence_file = os.path.abspath(sequence_file)
        complete_seq = _extract_sequence_for_chain_from_fasta(sequence_file, chain_id, fallback_seq=pdb_seq)

    fixer = PDBFixer(filename=isolated_pdb)
    chain_ids = [c.id for c in fixer.topology.chains()]
    if chain_id not in chain_ids:
        raise AssertionError(f"Chain {chain_id} not found in isolated structure {isolated_pdb}")
    target_chain_idx = chain_ids.index(chain_id)

    if complete_seq and pdb_seq != complete_seq:
        best_alignment = pairwise2.align.globalms(
            complete_seq, pdb_seq, 2, -1, -2, -0.5, penalize_end_gaps=(False, False)
        )[0]
        aligned_complete, aligned_pdb = best_alignment[0], best_alignment[1]
        missing = {}
        pdb_res_pos = 0
        cur_gap = []
        gap_start = 0
        for c_aa, p_aa in zip(aligned_complete, aligned_pdb):
            if p_aa == '-':
                if not cur_gap:
                    gap_start = pdb_res_pos
                if c_aa in AA1_TO_3:
                    cur_gap.append(AA1_TO_3[c_aa])
            else:
                if cur_gap:
                    missing[(target_chain_idx, gap_start)] = cur_gap
                    cur_gap = []
                pdb_res_pos += 1
        if cur_gap:
            missing[(target_chain_idx, gap_start)] = cur_gap
        fixer.missingResidues = missing
        if verbose:
            logging.info(f"PDBFixer filling {sum(len(v) for v in missing.values())} missing residues on chain {chain_id}")
    elif sequence_file:
        fixer.missingResidues = {}
    else:
        fixer.findMissingResidues()

    fixer.findMissingAtoms()
    fixer.addMissingAtoms()

    clean_chain_file = "clean_repaired_pdbfixer.pdb"
    with open(clean_chain_file, 'w') as fh:
        PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=False)
    if chain_id != 'A':
        p_fix = PDBParser(QUIET=True).get_structure('fix', clean_chain_file)
        for c in p_fix[0]:
            c.id = chain_id
        io_fix = PDBIO()
        io_fix.set_structure(p_fix)
        io_fix.save(clean_chain_file)

    if return_all_chains:
        _merge_repaired_chain_with_all_chains(pdb_file, clean_chain_file, chain_id, output_file)
    else:
        shutil.copy(clean_chain_file, output_file)
    return True


def repair_pdb(pdb_file, output_file, sequence_file=None, chain_id='A',
               num_models=1, use_dope=True, verbose=False, return_all_chains=True, debug_dir=None,
               use_modeller=False):
    """Repair missing heavy atoms and loop/terminal gaps in ``chain_id`` using PDBFixer (default) or MODELLER."""
    pdb_file = os.path.abspath(pdb_file)
    output_file = os.path.abspath(output_file)
    if sequence_file and not os.path.isabs(sequence_file):
        sequence_file = os.path.abspath(sequence_file)

    filename = os.path.basename(pdb_file)
    pdb_id = filename[:4] if len(filename) >= 4 else filename.split('.')[0]

    original_cwd = os.getcwd()

    if debug_dir:
        working_dir = os.path.abspath(debug_dir)
        os.makedirs(working_dir, exist_ok=True)
        from contextlib import nullcontext
        dir_context = nullcontext(working_dir)
        if verbose:
            print(f"DEBUG MODE: Saving intermediates to {working_dir}")
    else:
        dir_context = tempfile.TemporaryDirectory()

    with dir_context as temp_dir:
        try:
            os.chdir(temp_dir)

            parser = PDBParser(QUIET=True)
            try:
                original_structure = parser.get_structure('original', pdb_file)
            except Exception as e:
                raise AssertionError(f"Failed to parse {pdb_file}: {e}")

            chain_found = False
            for chain in original_structure.get_chains():
                if chain.id == chain_id:
                    chain_found = True
                    chain.id = chain_id
                    break

            if not chain_found:
                raise AssertionError(f"Chain {chain_id} not found in {pdb_file}")

            class TargetChainSelect(Select):
                def accept_chain(self, chain):
                    return chain.get_id() == chain_id

            isolated_pdb_name = f"{pdb_id}_{chain_id}_isolated.pdb"
            io = PDBIO()
            io.set_structure(original_structure)
            io.save(isolated_pdb_name, select=TargetChainSelect())

            if not use_modeller:
                return _repair_pdb_pdbfixer(
                    isolated_pdb_name,
                    pdb_file,
                    output_file,
                    sequence_file=sequence_file,
                    chain_id=chain_id,
                    verbose=verbose,
                    return_all_chains=return_all_chains,
                )

            # Needs Modeller Environment Access when use_modeller=True.
            from modeller import Environ, Model, AutoModel, assess

            env = Environ()
            env.io.atom_files_directory = ['.']
            env.libs.topology.read(file='$(LIB)/top_heav.lib')
            env.libs.parameters.read(file='$(LIB)/par.lib')

            pdb_code = f"{pdb_id}_{chain_id}"
            temp_pdb_link = os.path.join(temp_dir, f"{pdb_code}.pdb")
            if os.path.exists(temp_pdb_link):
                os.remove(temp_pdb_link)
            os.symlink(os.path.abspath(isolated_pdb_name), temp_pdb_link)

            mdl = Model(env, file=temp_pdb_link)

            target_chain_modeller = next((c for c in mdl.chains if c.name == chain_id), None)
            if not target_chain_modeller:
                target_chain_modeller = list(mdl.chains)[0]

            pdb_seq = ''.join([residue.code for residue in target_chain_modeller.residues])

            if sequence_file:
                complete_seq = _extract_sequence_for_chain_from_fasta(sequence_file, chain_id, fallback_seq=pdb_seq)
            else:
                complete_seq = pdb_seq

            if pdb_seq == complete_seq and not has_missing_atoms(mdl, target_chain_modeller.name):
                if verbose:
                    print(f"No repair needed for {pdb_file}")
                clean_chain_file = isolated_pdb_name
            else:
                alignments = pairwise2.align.globalms(complete_seq, pdb_seq, 2, -1, -2, -0.5)
                best_alignment = alignments[0]
                aligned_complete, aligned_pdb = best_alignment[0], best_alignment[1]

                print("Repairing missing residues:")
                print(aligned_pdb)
                print(aligned_complete)

                target_code = 'TARGET_SEQ'
                aln_file = "alignment.pir"

                try:
                    residue_ids = [int(r.num) for r in target_chain_modeller.residues]
                    min_res, max_res = min(residue_ids), max(residue_ids)
                except ValueError:
                    min_res, max_res = 1, len(pdb_seq)

                with open(aln_file, 'w') as f:
                    f.write(f">P1;{pdb_code}\n")
                    modeller_chain_id = target_chain_modeller.name
                    f.write(f"structure:{pdb_code}:{min_res}:{modeller_chain_id}:{max_res}:{modeller_chain_id}:.:.:.:.\n")
                    f.write(f"{aligned_pdb}*\n\n")
                    f.write(f">P1;{target_code}\n")
                    f.write(f"sequence:{target_code}:1:{modeller_chain_id}:{len(complete_seq)}:{modeller_chain_id}:.:.:.:.\n")
                    f.write(f"{aligned_complete}*\n")

                class MyCompleteModel(AutoModel):
                    def special_patches(self, aln):
                        pass

                a = MyCompleteModel(env, alnfile=aln_file, knowns=pdb_code, sequence=target_code)
                a.starting_model = 1
                a.ending_model = num_models

                if use_dope:
                    a.assess_methods = (assess.DOPE, assess.GA341)

                a.make()

                best_model_file = None
                if num_models > 1 and use_dope:
                    dope_scores = []
                    for i in range(1, num_models + 1):
                        try:
                            name = a.outputs[i - 1]['name']
                            mdl_tmp = Model(env, file=name)
                            score = mdl_tmp.assess_normalized_dope()
                            dope_scores.append((name, score))
                        except Exception:
                            pass

                    if dope_scores:
                        dope_scores.sort(key=lambda x: x[1])
                        best_model_file = dope_scores[0][0]

                if not best_model_file:
                    if len(a.outputs) > 0:
                        best_model_file = a.outputs[0]['name']
                    else:
                        best_model_file = f"{target_code}.B99990001.pdb"

                repaired_parser = PDBParser(QUIET=True)
                repaired_structure = repaired_parser.get_structure('repaired', best_model_file)
                for model in repaired_structure:
                    for chain in model:
                        chain.id = chain_id
                        break
                    break

                clean_chain_file = "clean_repaired.pdb"
                io = PDBIO()
                io.set_structure(repaired_structure)
                io.save(clean_chain_file)

            if return_all_chains:
                _merge_repaired_chain_with_all_chains(pdb_file, clean_chain_file, chain_id, output_file)
            else:
                shutil.copy(clean_chain_file, output_file)

            return True

        except Exception as e:
            raise AssertionError(f"Error repairing {pdb_file}: {str(e)}")
        finally:
            os.chdir(original_cwd)


def compute_pairwise_heavy_atom_dist_matrix(coords: torch.Tensor, exclude_backbone: bool = True) -> torch.Tensor:
    """
    Computes a fully vectorized pairwise distance matrix between all residues.
    coords: [L, 37, 3] or [1, L, 37, 3] tensor
    Returns: [L, L] tensor of minimum heavy atom distances.
    """
    if coords.dim() == 4:
        if coords.shape[0] == 1:
            coords = coords.squeeze(0)
        else:
            raise AssertionError(f"Expected coords to have a batch size of 1, but got shape {coords.shape}.")
    elif coords.dim() != 3:
        raise AssertionError(f"Expected coords to be 3D [L, 37, 3] or 4D [1, L, 37, 3], but got shape {coords.shape}.")
        
    L = coords.shape[0]
    dist_matrix = torch.full((L, L), float('nan'), device=coords.device)
    
    is_finite = torch.isfinite(coords).all(dim=-1)
    
    if exclude_backbone:
        sc_mask = is_finite & (torch.arange(37, device=coords.device) > 3)
        has_valid_sc = sc_mask.any(dim=-1) 
        ca_mask = is_finite & (torch.arange(37, device=coords.device) == 1)
        valid_mask = torch.where(has_valid_sc.unsqueeze(-1), sc_mask, ca_mask)
    else:
        valid_mask = is_finite & (torch.arange(37, device=coords.device) != 1)

    safe_coords = torch.where(
        valid_mask.unsqueeze(-1), 
        coords, 
        torch.tensor(1e9, dtype=coords.dtype, device=coords.device)
    )
    
    for i in range(L):
        c1 = safe_coords[i][valid_mask[i]] 
        if c1.shape[0] == 0:
            continue
            
        c1_batch = c1.unsqueeze(0).expand(L, -1, -1) 
        dists = torch.cdist(c1_batch.to(torch.float32), safe_coords.to(torch.float32)) 
        min_dists = dists.amin(dim=(1, 2)) 
        min_dists[min_dists >= 1e8] = float('nan')
        dist_matrix[i] = min_dists
        
    return dist_matrix

def get_pdb_to_seq_mapping(pdb_file, chain_id, original_seq, chain_obj=None):
    """
    Construct a mapping between 1-based sequence indices and PDB residue indices.

    Derives residue indices and insertion codes directly from ESM3's
    :class:`ProteinChain` parser so BioPython and ESM3 filtering rules
    (e.g. ``HETATM`` records, ``UNK`` residues, and modified amino acids)
    cannot diverge.
    """
    if chain_obj is None:
        chain_obj = ProteinChain.from_pdb(pdb_file, chain_id)

    parsed_seq = chain_obj.sequence
    if not parsed_seq:
        raise AssertionError(
            f"Chain '{chain_id}' was not found or contains no amino-acid residues in '{pdb_file}'."
        )

    if original_seq != parsed_seq:
        raise AssertionError(
            f"Sequence mismatch! Provided sequence (len {len(original_seq)}): {original_seq}\n"
            f"ESM3 ProteinChain sequence (len {len(parsed_seq)}): {parsed_seq}\n"
            f"Ensure the sequence matches chain '{chain_id}' in '{pdb_file}'."
        )

    pdb_residues = [
        f"{int(res_num)}{str(ic).strip()}"
        for res_num, ic in zip(chain_obj.residue_index, chain_obj.insertion_code)
    ]
    if len(pdb_residues) != len(original_seq):
        raise AssertionError(
            f"Residue index length mismatch ({len(pdb_residues)} vs sequence len {len(original_seq)}) "
            f"for chain '{chain_id}' in '{pdb_file}'."
        )

    seq_to_pdb = {i + 1: pdb_residues[i] for i in range(len(original_seq))}
    pdb_to_seq = {v: k for k, v in seq_to_pdb.items()}

    return seq_to_pdb, pdb_to_seq


def generate_screening_df(args) -> pd.DataFrame:
    """Generates a mutation DataFrame programmatically based on screening parameters.
    
    Assumes all residue inputs are in PDB numbering and renumbers them to internal 1-based sequence indices.
    """
    if not os.path.isfile(args.pdb_file):
        raise AssertionError(f"PDB file not found at: {args.pdb_file}")

    logging.info(f"Generating screening DataFrame for {args.pdb_file} (Chain {args.chain})...")
    
    try:
        chain_obj = ProteinChain.from_pdb(args.pdb_file, args.chain)
    except Exception as e:
        raise AssertionError(f"Failed to load chain {args.chain} from {args.pdb_file}: {e}")
        
    original_seq = chain_obj.sequence
    if not original_seq:
        raise AssertionError(f"Chain '{args.chain}' was not found or contains no amino-acid residues in '{args.pdb_file}'.")
    seq_to_pdb, pdb_to_seq = get_pdb_to_seq_mapping(args.pdb_file, args.chain, original_seq, chain_obj=chain_obj)

    target_positions = []
    
    if args.screen_residues:
        req_res = [r.strip().upper() for r in args.screen_residues.split(',') if r.strip()]
        for r in req_res:
            if r in pdb_to_seq:
                target_positions.append(pdb_to_seq[r])
            else:
                raise AssertionError(f"Residue '{r}' requested in --screen_residues was not found in PDB chain '{args.chain}'.")
        target_positions = sorted(set(target_positions))
        
    elif args.screen_residues_except:
        exc_res = [r.strip().upper() for r in args.screen_residues_except.split(',') if r.strip()]
        exc_pos = []
        for r in exc_res:
            if r in pdb_to_seq:
                exc_pos.append(pdb_to_seq[r])
            else:
                raise AssertionError(f"Residue '{r}' requested in --screen_residues_except was not found in PDB chain '{args.chain}'.")
        exc_set = set(exc_pos)
        target_positions = [i+1 for i in range(len(original_seq)) if (i+1) not in exc_set]
        
    else:
        target_positions = [i+1 for i in range(len(original_seq))]

    mut_list = []
    mut_list_pdb = []
    
    AAs = list('ACDEFGHIKLMNPQRSTVWY')
    AA_SET = set(AAs)
    modes = ['singles', 'doubles'] if args.mode == 'singles+doubles' else [args.mode]

    if not args.mutations:
        skipped_nonstd = [
            f"{original_seq[pos - 1]}{seq_to_pdb[pos]}"
            for pos in target_positions
            if original_seq[pos - 1] not in AA_SET
        ]
        if skipped_nonstd:
            logging.warning(
                "Skipping %d non-standard/unknown residue position(s) (e.g. UNK/'X') during mutation generation: %s",
                len(skipped_nonstd),
                ", ".join(skipped_nonstd[:10]) + (" ..." if len(skipped_nonstd) > 10 else ""),
            )
            target_positions = [pos for pos in target_positions if original_seq[pos - 1] in AA_SET]

    if 'singles' in modes and not args.mutations:
        for pos in target_positions:
            wt = original_seq[pos-1]
            for mut in AAs:
                if mut != wt:
                    mut_list.append(f"{wt}{pos}{mut}")
                    mut_list_pdb.append(f"{wt}{seq_to_pdb[pos]}{mut}") 

    if 'doubles' in modes and not args.mutations:
        pairs = list(itertools.combinations(target_positions, 2))
        
        if args.distance_threshold > 0:
            logging.info(f"Extracting coordinates to filter double mutants within {args.distance_threshold}Å...")
            coords_tensor, _, _ = chain_obj.to_structure_encoder_inputs()
            dist_matrix = compute_pairwise_heavy_atom_dist_matrix(coords_tensor)
            
            valid_pairs = []
            dropped_nan = 0
            for pos1, pos2 in pairs:
                dist = dist_matrix[pos1-1, pos2-1].item()
                if not np.isnan(dist) and dist <= args.distance_threshold:
                    valid_pairs.append((pos1, pos2))
                elif np.isnan(dist):
                    dropped_nan += 1
                    
            if dropped_nan > 0:
                logging.warning(f"Silently dropped {dropped_nan} mutation combinations due to unresolved coordinates.")
                
            logging.info(f"Filtered {len(pairs)} theoretical pairs down to {len(valid_pairs)} proximal pairs.")
            pairs = valid_pairs
        
        if len(pairs) > 1000:
            logging.warning(f"This will create {len(pairs)} unique position pairs ({len(pairs) * 19 * 19} double mutations!).")
            
        for pos1, pos2 in pairs:
            wt1 = original_seq[pos1-1]
            wt2 = original_seq[pos2-1]
            for mut1 in AAs:
                if mut1 == wt1: continue
                for mut2 in AAs:
                    if mut2 == wt2: continue
                    mut_list.append(f"{wt1}{pos1}{mut1}:{wt2}{pos2}{mut2}")
                    mut_list_pdb.append(f"{wt1}{seq_to_pdb[pos1]}{mut1}:{wt2}{seq_to_pdb[pos2]}{mut2}")

    if args.mutations:
        raw_mutations = [m.strip() for m in args.mutations.split(',') if m.strip()]
        for m_str in raw_mutations:
            seq_parts = []
            pdb_parts = []
            seen_seq_positions = {}
            for raw_single in m_str.split(':'):
                single_m = raw_single.strip()
                if len(single_m) < 3:
                    raise AssertionError(f"Invalid mutation format: '{single_m}' in '{m_str}'. Expected e.g. A12C or A12C:D15E.")
                wt = single_m[0].upper()
                mt = single_m[-1].upper()
                pdb_pos_str = single_m[1:-1].strip().upper()
                if wt == mt:
                    raise AssertionError(f"Synonymous mutation '{single_m}' has identical wild-type and mutant amino acid '{wt}'.")
                if mt not in AA_SET:
                    raise AssertionError(f"Invalid mutant amino acid '{mt}' in '{single_m}'. Expected one of the 20 standard amino acids.")

                if pdb_pos_str not in pdb_to_seq:
                    raise AssertionError(f"PDB position {pdb_pos_str} from target mutation '{single_m}' not found in PDB chain '{args.chain}'.")

                seq_pos = pdb_to_seq[pdb_pos_str]
                actual_wt = original_seq[seq_pos - 1]
                if actual_wt not in AA_SET:
                    raise AssertionError(
                        f"Wild-type residue at PDB position {pdb_pos_str} is non-standard ('{actual_wt}', e.g. UNK) and cannot be mutated."
                    )
                if wt != actual_wt:
                    raise AssertionError(f"Mismatched wild-type residue for PDB position {pdb_pos_str}. Input says {wt}, but structure has {actual_wt}.")
                if seq_pos in seen_seq_positions:
                    raise AssertionError(
                        f"Duplicate mutation position {pdb_pos_str} (sequence index {seq_pos}) in multi-mutant "
                        f"'{m_str}' (conflicts with '{seen_seq_positions[seq_pos]}'). "
                        "Each residue position may appear at most once per multi-mutant."
                    )
                seen_seq_positions[seq_pos] = single_m

                seq_parts.append(f"{wt}{seq_pos}{mt}")
                pdb_parts.append(f"{wt}{pdb_pos_str}{mt}")

            mut_list.append(":".join(seq_parts))
            mut_list_pdb.append(":".join(pdb_parts))

    if not mut_list:
        raise AssertionError("The generated mutation list is empty. Ensure you selected valid target residues.")

    df = pd.DataFrame({
        'mut_type_renumbered': mut_list,
        'mut_type_pdb': mut_list_pdb
    })
    df['pdb_file'] = args.pdb_file
    df['code'] = args.code
    df['chain'] = args.chain
    
    logging.info(f"Generated {len(df)} mutation strings.")
    return df

def _parse_and_validate_mut_string(m_str, seq, seq_to_pdb, pdb_to_seq, assume_mode):
    """Validate a colon-delimited mutation string under 'renumbered' or 'pdb' indexing and return both forms."""
    renumbered_parts = []
    pdb_parts = []
    seen_seq_positions = set()
    valid_aas = set('ACDEFGHIKLMNPQRSTVWY')

    for raw_single in m_str.split(':'):
        single_m = raw_single.strip()
        if len(single_m) < 3: return False, None, None
        wt, mt = single_m[0].upper(), single_m[-1].upper()
        if wt not in valid_aas or mt not in valid_aas:
            return False, None, None
        pos_str = single_m[1:-1].strip().upper()

        if assume_mode == 'renumbered':
            try:
                pos = int(pos_str)
                if pos < 1 or pos > len(seq) or seq[pos-1] != wt:
                    return False, None, None
                if pos not in seq_to_pdb or pos in seen_seq_positions:
                    return False, None, None
                seen_seq_positions.add(pos)
                renumbered_parts.append(f"{wt}{pos}{mt}")
                pdb_parts.append(f"{wt}{seq_to_pdb[pos]}{mt}")
            except ValueError:
                return False, None, None

        elif assume_mode == 'pdb':
            if pos_str not in pdb_to_seq:
                return False, None, None
            seq_pos = pdb_to_seq[pos_str]
            if seq_pos < 1 or seq_pos > len(seq) or seq[seq_pos-1] != wt:
                return False, None, None
            if seq_pos in seen_seq_positions:
                return False, None, None
            seen_seq_positions.add(seq_pos)
            pdb_parts.append(f"{wt}{pos_str}{mt}")
            renumbered_parts.append(f"{wt}{seq_pos}{mt}")

    return True, ":".join(renumbered_parts), ":".join(pdb_parts)

def standardize_input_df(df: pd.DataFrame, backbone_mutation: str = None, quiet: bool = False) -> pd.DataFrame:
    """Populate canonical ``mut_type_renumbered`` and ``mut_type_pdb`` columns validated against the PDB chain."""
    if df.empty:
        raise AssertionError("Cannot standardize an empty DataFrame.")
        
    has_renum = 'mut_type_renumbered' in df.columns
    has_pdb = 'mut_type_pdb' in df.columns
    has_generic = 'mut_type' in df.columns
    
    if not (has_renum or has_pdb or has_generic):
        raise AssertionError("Input CSV must contain at least one of: 'mut_type', 'mut_type_renumbered', 'mut_type_pdb'")

    unique_structures = df[['pdb_file', 'chain']].drop_duplicates()
    if len(unique_structures) > 1:
        raise AssertionError(f"This script processes a single structure. Found {len(unique_structures)} in CSV.")
    
    if not quiet:
        logging.info("Standardizing mutation mapping columns...")
    df = df.copy()
    
    if 'mut_type_renumbered' not in df.columns: df['mut_type_renumbered'] = None
    if 'mut_type_pdb' not in df.columns: df['mut_type_pdb'] = None
    
    pdb = unique_structures['pdb_file'].iloc[0]
    raw_chain = unique_structures['chain'].iloc[0]
    chain = str(raw_chain).strip() if not isinstance(raw_chain, (list, tuple)) else raw_chain
    if 'chain' in df.columns and not isinstance(raw_chain, (list, tuple)):
        df['chain'] = df['chain'].astype(str).str.strip()
    
    try:
        chain_obj = ProteinChain.from_pdb(pdb, chain)
        original_seq = chain_obj.sequence
        if not original_seq:
            raise AssertionError(f"Chain '{chain}' was not found or contains no amino-acid residues in '{pdb}'.")
        seq_to_pdb, pdb_to_seq = get_pdb_to_seq_mapping(pdb, chain, original_seq, chain_obj=chain_obj)
    except Exception as e:
        raise AssertionError(f"Failed to load structure {pdb} chain {chain} to standardize mutations: {e}")
        
    current_seq = original_seq
    
    if backbone_mutation:
        seq_list = list(current_seq)
        for single_m in backbone_mutation.split(':'):
            wt, mt = single_m[0], single_m[-1]
            try:
                pos = int(single_m[1:-1])
            except ValueError:
                raise AssertionError(f"Could not parse integer position from backbone_mutation string: {single_m}.")
            
            if pos < 1 or pos > len(seq_list):
                raise AssertionError(f"Backbone mutation position {pos} out of bounds for sequence length {len(seq_list)}.")
            if seq_list[pos-1] != wt:
                raise AssertionError(f"Backbone mutation expected {wt} at pos {pos}, but found {seq_list[pos-1]} in PDB sequence.")
            
            seq_list[pos-1] = mt
        current_seq = "".join(seq_list)
        
    for idx, row in df.iterrows():
        r_str, p_str = None, None

        if has_renum and pd.notna(row.get('mut_type_renumbered')):
            valid, r, p = _parse_and_validate_mut_string(str(row['mut_type_renumbered']), current_seq, seq_to_pdb, pdb_to_seq, assume_mode='renumbered')
            if not valid: raise AssertionError(f"Row {idx}: Invalid renumbered mutation '{row['mut_type_renumbered']}' against background (check wild-types and ensure no duplicate residue positions).")
            r_str, p_str = r, p

        elif has_generic and pd.notna(row.get('mut_type')):
            m_str = str(row['mut_type'])
            valid_renum, r_renum, p_renum = _parse_and_validate_mut_string(m_str, current_seq, seq_to_pdb, pdb_to_seq, assume_mode='renumbered')
            valid_pdb, r_pdb, p_pdb = _parse_and_validate_mut_string(m_str, current_seq, seq_to_pdb, pdb_to_seq, assume_mode='pdb')

            if valid_renum:
                r_str, p_str = r_renum, p_renum
            elif valid_pdb:
                r_str, p_str = r_pdb, p_pdb
            elif has_pdb and pd.notna(row.get('mut_type_pdb')):
                valid, r, p = _parse_and_validate_mut_string(str(row['mut_type_pdb']), current_seq, seq_to_pdb, pdb_to_seq, assume_mode='pdb')
                if not valid:
                    raise AssertionError(f"Row {idx}: Mutation '{m_str}' and '{row['mut_type_pdb']}' do not match structure (check wild-types and ensure no duplicate residue positions).")
                r_str, p_str = r, p
            else:
                raise AssertionError(f"Row {idx}: Mutation '{m_str}' matches neither sequence nor PDB numbering (check wild-types and ensure no duplicate residue positions).")

        elif has_pdb and pd.notna(row.get('mut_type_pdb')):
            valid, r, p = _parse_and_validate_mut_string(str(row['mut_type_pdb']), current_seq, seq_to_pdb, pdb_to_seq, assume_mode='pdb')
            if not valid: raise AssertionError(f"Row {idx}: Invalid PDB mutation '{row['mut_type_pdb']}' against background (check wild-types and ensure no duplicate residue positions).")
            r_str, p_str = r, p

        else:
            raise AssertionError(f"Row {idx} is missing a mutation definition.")

        df.at[idx, 'mut_type_renumbered'] = r_str
        df.at[idx, 'mut_type_pdb'] = p_str

    return df

def add_lines(file):
    """Prepend a dummy ``CRYST1`` unit-cell header to a MODELLER-repaired PDB file."""
    text_to_insert = 'CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1           1 '

    with open(file, 'r') as original_file:
        lines = original_file.readlines()

    if 'MODELLER' in lines[0]:
        lines.insert(1, text_to_insert + '\n')
    else:
        lines.insert(0, text_to_insert + '\n')

    with open(file, 'w') as modified_file:
        modified_file.writelines(lines)

def get_seq(pdb_file, chain):
    """Extract the 1-letter amino-acid sequence of ``chain`` from ``pdb_file``."""
    protein_chain = ProteinChain.from_pdb(pdb_file, chain, is_predicted=False)
    return protein_chain.sequence

def has_missing_atoms(model, chain_id='A'):
    """Return True if any residue in ``chain_id`` is missing expected heavy atoms."""
    for chain in model.chains:
        if chain.name == chain_id:
            for res in chain.residues:
                if is_missing_atoms(res):
                    return True
    return False

def is_missing_atoms(residue):
    """Return True if a canonical residue has fewer non-hydrogen atoms than its standard heavy-atom count."""
    expected_atoms = {
        'ALA': 5, 'ARG': 11, 'ASN': 8, 'ASP': 8, 'CYS': 6, 'GLN': 9,
        'GLU': 9, 'GLY': 4, 'HIS': 10, 'ILE': 8, 'LEU': 8, 'LYS': 9,
        'MET': 8, 'PHE': 11, 'PRO': 7, 'SER': 6, 'THR': 7, 'TRP': 14,
        'TYR': 12, 'VAL': 7,
    }
    one_to_three = {
        'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS', 'Q': 'GLN',
        'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'L': 'LEU', 'K': 'LYS',
        'M': 'MET', 'F': 'PHE', 'P': 'PRO', 'S': 'SER', 'T': 'THR', 'W': 'TRP',
        'Y': 'TYR', 'V': 'VAL',
    }
    # In MODELLER, residue.code is 1-letter ('A') while residue.name / pdb_name is 3-letter ('ALA').
    raw = getattr(residue, 'pdb_name', None) or getattr(residue, 'name', None) or getattr(residue, 'code', '')
    resname = str(raw).strip().upper()
    if len(resname) == 1:
        resname = one_to_three.get(resname, resname)
    if resname in expected_atoms:
        heavy_atom_count = sum(
            1 for a in residue.atoms
            if (getattr(a, 'element', None) or '').strip().upper() != 'H'
            and not str(getattr(a, 'name', '')).strip().upper().startswith('H')
        )
        return heavy_atom_count < expected_atoms[resname]

    return False

d = {'CYS': 'C', 'ASP': 'D', 'SER': 'S', 'GLN': 'Q', 'LYS': 'K', 'ILE': 'I', 
    'PRO': 'P', 'THR': 'T', 'PHE': 'F', 'ASN': 'N', 'GLY': 'G', 'HIS': 'H', 
    'LEU': 'L', 'ARG': 'R', 'TRP': 'W', 'ALA': 'A', 'VAL':'V', 'GLU': 'E', 
    'TYR': 'Y', 'MET': 'M', 'MSE': 'Z', 'UNK': '9'} 

def create_residue_mapping(original_pdb, repaired_pdb, chain):
    """Globally align ``original_pdb`` to ``repaired_pdb`` and return ``(orig_id -> repaired_id, aln_orig, aln_rep)``."""
    parser = PDBParser(QUIET=True)
    original = parser.get_structure('original', original_pdb)
    repaired = parser.get_structure('repaired', repaired_pdb)
    
    orig_seq = []
    orig_ids = []
    for residue in original[0][chain]:
        if residue.id[0] == ' ':  
            orig_seq.append(d[residue.resname])
            orig_ids.append(str(residue.id[1])+str(residue.id[2]).strip(' '))
    
    repair_seq = []
    repair_ids = []
    for residue in repaired[0][chain]:
        if residue.id[0] == ' ':
            repair_seq.append(d[residue.resname])
            repair_ids.append(residue.id[1])
    
    alignment = pairwise2.align.globalms(''.join(orig_seq), ''.join(repair_seq), 
                                        2, -1, -0.5, -0.1, one_alignment_only=True)[0]
    
    orig_to_new = {}
    orig_idx = 0
    repair_idx = 0

    i = 0
    while True:
        try:
            if alignment[0][i] != '-' and alignment[1][i] != '-':
                orig_to_new[orig_ids[orig_idx]] = repair_ids[repair_idx]
                orig_idx += 1
                repair_idx += 1
            elif alignment[0][i] != '-':
                orig_idx += 1
            elif alignment[1][i] != '-':
                repair_idx += 1
        except IndexError:
            break
        i += 1
    
    return orig_to_new, alignment[0], alignment[1]

def prepare_single_chain(pdb_file_path, chain_id, output_location):
    """Extract a single chain from ``pdb_file_path`` and write it to ``output_location``."""
    parser = PDB.PDBParser(QUIET=True)
    base_name = os.path.basename(pdb_file_path).split('.')[0]
    
    try:
        structure = parser.get_structure(base_name, pdb_file_path)
    except Exception as e:
        print(f"Error parsing PDB file: {e}")
        return None
    
    new_structure = PDB.Structure.Structure(f"{base_name}_{chain_id}")
    model = structure[0]
    new_model = PDB.Model.Model(0)
    new_structure.add(new_model)
    
    chain_exists = False
    for chain in model:
        if chain.id == chain_id:
            new_model.add(chain.copy())
            chain_exists = True
            break
    
    if not chain_exists:
        print(f"Chain {chain_id} not found in {pdb_file_path}")
        return None
    
    os.makedirs(os.path.dirname(os.path.abspath(output_location)), exist_ok=True)
    io = PDB.PDBIO()
    io.set_structure(new_structure)
    
    try:
        io.save(output_location)
        print(f"Successfully extracted chain {chain_id} to {output_location}")
        return output_location
    except Exception as e:
        print(f"Error writing output file: {e}")
        return None

def reorder_muts(muts):
    """Sort a list of single-mutation strings in ascending residue-position order."""
    try:
        positions = []
        reordered = []
        for mut in muts:
            positions.append(int(mut[1:-1]))
        for position in sorted(positions):
            for mut in muts:
                if mut[1:-1] == str(position):
                    reordered.append(mut)
    except ValueError:
        positions = []
        reordered = []
        for mut in muts:
            positions.append(int(re.match(r'[A-Z]([0-9]*)[A-Z][A-Z]?', mut).group(1)))
        for position in sorted(positions):
            for mut in muts:
                if int(re.match(r'[A-Z]([0-9]*)[A-Z][A-Z]?', mut).group(1)) == int(position):
                    if not mut in reordered:
                        reordered.append(mut)
    return reordered

def _delegate_cli_to_preprocessing():
    """Delegate ``python -m esm_msr.preprocess`` execution to ``preprocessing/preprocess_external.py``."""
    import importlib.util

    ext_path = REPO_ROOT / 'preprocessing' / 'preprocess_external.py'
    spec = importlib.util.spec_from_file_location('preprocess_external', ext_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(args=None):
    """Backwards-compatible wrapper delegating external preprocessing to ``preprocessing/preprocess_external.py``."""
    mod = _delegate_cli_to_preprocessing()
    return mod.run_external_preprocessing(args) if args is not None else mod.main()


if __name__ == "__main__":
    _delegate_cli_to_preprocessing().main()