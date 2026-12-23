"""Regressions fixed in 2.1.5."""

import dataclasses

import numpy as np
import pytest

from cif_viewer import parser as P
from cif_viewer.viewer_xrd import make_pymatgen_structure

ATOM_LOOP = """loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
"""

P21C_OPS = ("x,y,z", "-x,y+1/2,-z+1/2", "-x,-y,-z", "x,-y+1/2,z+1/2")
P21N_OPS = ("x,y,z", "-x+1/2,y+1/2,-z+1/2", "-x,-y,-z", "x+1/2,-y+1/2,z+1/2")
# I 41/a with the inversion centre at the origin (origin choice 2).
I41A_OPS = (
    "x,y,z",
    "-x+1/2,-y,z+1/2",
    "-y+3/4,x+1/4,z+1/4",
    "y+3/4,-x+3/4,z+3/4",
    "-x,-y,-z",
    "x+1/2,y,-z+1/2",
    "y+1/4,-x+3/4,-z+3/4",
    "-y+1/4,x+1/4,-z+1/4",
    "x+1/2,y+1/2,z+1/2",
    "-x,-y+1/2,z",
    "-y+1/4,x+3/4,z+3/4",
    "y+1/4,-x+1/4,z+1/4",
    "-x+1/2,-y+1/2,-z+1/2",
    "x,y+1/2,-z",
    "y+3/4,-x+1/4,-z+1/4",
    "-y+3/4,x+3/4,-z+3/4",
)

# Half a centrosymmetric C-C-C-C chain; the other half is its inversion image.
HALF_CHAIN = "C1 C 0.03 0.02 0.01 1\nC2 C 0.10 0.02 0.01 1\n"


def _cif(name=None, ops=(), atoms=HALF_CHAIN, cell=(20.0, 20.0, 40.0), beta=90.0):
    a, b, c = cell
    lines = [
        "data_test",
        f"_cell_length_a {a}",
        f"_cell_length_b {b}",
        f"_cell_length_c {c}",
        "_cell_angle_alpha 90",
        f"_cell_angle_beta {beta}",
        "_cell_angle_gamma 90",
    ]
    if name:
        lines.append(f"_symmetry_space_group_name_H-M '{name}'")
    if ops:
        lines += ["loop_", "_symmetry_equiv_pos_as_xyz"]
        lines += [f"'{op}'" for op in ops]
    return "\n".join(lines) + "\n" + ATOM_LOOP + atoms


def _write(tmp_path, text):
    path = tmp_path / "x.cif"
    path.write_text(text, encoding="utf-8")
    return str(path)


def _as_viewer(structure):
    """What the panel hands to grow_molecules for Whole Molecule."""
    atoms = structure.asymmetric_atoms
    return dataclasses.replace(structure, atoms=atoms, asymmetric_atoms=atoms)


def _same_sites(left, right):
    """True when both lists hold the same positions, in any order."""
    delta = np.asarray(left)[:, None, :] - np.asarray(right)[None, :, :]
    close = np.all(np.abs(delta - np.round(delta)) < 1e-3, axis=2)
    return len(left) == len(right) and all(close.sum(axis=0) == 1)


def _molecule_sizes(num_atoms, bonds):
    group = list(range(num_atoms))
    for i, j in bonds:
        old, new = group[i], group[j]
        group = [new if g == old else g for g in group]
    return sorted(group.count(g) for g in set(group))


@pytest.mark.parametrize(
    "name, ops, beta, molecules",
    [
        ("P 21/c", P21C_OPS, 100.0, 2),
        ("P 21/n", P21N_OPS, 100.0, 2),
        ("I 41/a", I41A_OPS, 90.0, 8),
        (None, P21N_OPS, 100.0, 2),
    ],
)
def test_whole_molecule_uses_the_operations_of_the_file(
    tmp_path, name, ops, beta, molecules
):
    """The name alone gave half molecules, or copies about the wrong origin."""
    text = _cif(name, ops, beta=beta)
    structure = P.parse_cif_file_pymatgen(_write(tmp_path, text))[0]
    atoms, bonds = P.grow_molecules(_as_viewer(structure))

    assert _molecule_sizes(len(atoms), bonds) == [4] * molecules
    # The same sites as Packing, which pymatgen built from the file.
    grown = [atom.position @ np.linalg.inv(structure.lattice) for atom in atoms]
    assert _same_sites(grown, [atom.fract for atom in structure.atoms])


def test_name_is_still_used_without_operations(tmp_path):
    structure = P.parse_cif_file_pymatgen(_write(tmp_path, _cif("P -1")))[0]
    assert structure.symmetry_ops is None
    atoms, bonds = P.grow_molecules(_as_viewer(structure))
    assert _molecule_sizes(len(atoms), bonds) == [4]


def test_a_guessed_name_adds_no_symmetry(tmp_path):
    """All atoms listed, no name and no operations: nothing is to be copied."""
    atoms = "C1 C 0.05 0.02 0.03 1\nC2 C 0.95 0.98 0.97 1\n"
    structure = P.parse_cif_file_pymatgen(_write(tmp_path, _cif(atoms=atoms)))[0]
    grown, _ = P.grow_molecules(_as_viewer(structure))
    assert len(grown) == 2


def test_builtin_parser_keeps_the_operations_of_the_file():
    """The fallback reader: Whole Molecule and the powder pattern."""
    structure = P.parse_cif(_cif("P 21/n", P21N_OPS))
    assert len(structure.symmetry_ops) == 4
    atoms, bonds = P.grow_molecules(_as_viewer(structure))
    assert _molecule_sizes(len(atoms), bonds) == [4, 4]
    assert len(make_pymatgen_structure(structure)) == 8


@pytest.mark.parametrize("bad", ["?", "x,y,q", "0,0,0"])
def test_builtin_parser_ignores_an_unreadable_operation_list(bad):
    structure = P.parse_cif(_cif("P -1", ("x,y,z", bad)))
    assert structure.symmetry_ops is None
    assert len(P.get_space_group_operations(structure)) == 2


def test_packing_export_keeps_mixed_sites_when_molecules_stay_connected(tmp_path):
    """With the default 'Keep molecules connected' the minority element was lost."""
    text = _cif(
        "P 1",
        ("x,y,z",),
        atoms="Fe1 Fe 0 0 0 0.6\nNi1 Ni 0 0 0 0.4\nO1 O 0.5 0.5 0.5 1\n",
        cell=(4.0, 4.0, 4.0),
    )
    structure = P.parse_cif_file_pymatgen(_write(tmp_path, text))[0]
    out = tmp_path / "out.cif"
    P.write_supercell_cif(str(out), structure, (2, 1, 1))

    exported = P.parse_cif_file_pymatgen(str(out))[0]
    composition = make_pymatgen_structure(exported).composition
    assert composition["Fe"] == pytest.approx(1.2)
    assert composition["Ni"] == pytest.approx(0.8)
    assert composition["O"] == pytest.approx(2.0)
