"""Regression tests for esm_msr.preprocess.is_missing_atoms / has_missing_atoms."""
from types import SimpleNamespace

from esm_msr.preprocess import has_missing_atoms, is_missing_atoms


def _atom(name: str, element: str):
    return SimpleNamespace(name=name, element=element)


def _modeller_res(code: str, name: str, atom_specs: list[tuple[str, str]]):
    return SimpleNamespace(
        code=code,
        name=name,
        pdb_name=name,
        atoms=[_atom(n, el) for n, el in atom_specs],
    )


def test_ca_only_modeller_residue_detected():
    # MODELLER exposes 1-letter .code ('A') and 3-letter .name/.pdb_name ('ALA')
    ca_only_ala = _modeller_res('A', 'ALA', [('CA', 'C')])
    assert is_missing_atoms(ca_only_ala) is True


def test_complete_modeller_residue_not_flagged():
    full_ala = _modeller_res(
        'A', 'ALA',
        [('N', 'N'), ('CA', 'C'), ('C', 'C'), ('O', 'O'), ('CB', 'C'), ('H', 'H')],
    )
    assert is_missing_atoms(full_ala) is False


def test_missing_backbone_atoms_detected_with_one_letter_code_only():
    # Even if only .code ('N' = ASN, expects 8 heavy atoms) is present, 6 heavy atoms must flag
    broken_asn = SimpleNamespace(
        code='N',
        atoms=[_atom(n, n[0]) for n in ('N', 'CA', 'CB', 'CG', 'ND2', 'OD1')],
    )
    assert is_missing_atoms(broken_asn) is True


def test_has_missing_atoms_scans_target_chain():
    full_gly = _modeller_res('G', 'GLY', [('N', 'N'), ('CA', 'C'), ('C', 'C'), ('O', 'O')])
    ca_only_pro = _modeller_res('P', 'PRO', [('CA', 'C')])
    model = SimpleNamespace(
        chains=[
            SimpleNamespace(name='A', residues=[full_gly, ca_only_pro]),
            SimpleNamespace(name='B', residues=[full_gly]),
        ]
    )
    assert has_missing_atoms(model, chain_id='A') is True
    assert has_missing_atoms(model, chain_id='B') is False
