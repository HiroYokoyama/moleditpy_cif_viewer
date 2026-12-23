import os
import tempfile

import pytest

from cif_viewer.parser import (
    disorder_groups,
    parse_cif_file,
    parse_cif_file_pymatgen,
    select_disorder_part,
    write_supercell_cif,
)
from cif_viewer.viewer_xrd import make_pymatgen_structure


def test_parse_cif_file_pymatgen_multi_structure_and_adp():
    cif_content = """
data_struct1
_cell_length_a 5.0
_cell_length_b 5.0
_cell_length_c 5.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90

loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.0 0.0 0.0
C2 C 0.5 0.5 0.5

loop_
_atom_site_aniso_label
_atom_site_aniso_U_11
_atom_site_aniso_U_22
_atom_site_aniso_U_33
_atom_site_aniso_U_23
_atom_site_aniso_U_13
_atom_site_aniso_U_12
C1 0.01 0.02 0.03 0.0 0.0 0.0
C2 0.02 0.02 0.02 0.0 0.0 0.0

data_struct2
_cell_length_a 6.0
_cell_length_b 6.0
_cell_length_c 6.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90

loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
O1 O 0.0 0.0 0.0
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".cif", delete=False) as f:
        f.write(cif_content)
        temp_path = f.name

    try:
        structures = parse_cif_file_pymatgen(temp_path)
        assert len(structures) == 2
        assert structures[0].name == "struct1"
        assert structures[1].name == "struct2"

        # Verify ADPs
        assert structures[0].u_cart is not None
        assert structures[0].u_cart.shape == (2, 3, 3)
        assert structures[1].u_cart is None
    finally:
        os.remove(temp_path)


def test_grow_molecules_adp_rotation():
    import numpy as np

    cif_content = """
data_adp_rot
_cell_length_a 10.0
_cell_length_b 10.0
_cell_length_c 10.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90

_symmetry_space_group_name_h-m 'P -1'
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z'
'-x, -y, -z'

loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.07 0.0 0.0

loop_
_atom_site_aniso_label
_atom_site_aniso_U_11
_atom_site_aniso_U_22
_atom_site_aniso_U_33
_atom_site_aniso_U_23
_atom_site_aniso_U_13
_atom_site_aniso_U_12
C1 0.05 0.01 0.01 0.0 0.0 0.0
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".cif", delete=False) as f:
        f.write(cif_content)
        temp_path = f.name

    try:
        from cif_viewer.parser import grow_molecules

        structures = parse_cif_file_pymatgen(temp_path)
        struct = structures[0]

        # Verify that asymmetric unit atoms have the correct u_cart values
        assert struct.asymmetric_atoms is not None
        assert len(struct.asymmetric_atoms) == 1
        c1_asym = struct.asymmetric_atoms[0]

        assert c1_asym.u_cart is not None
        assert np.allclose(c1_asym.u_cart[0, 0], 0.05)

        # Grow structure
        import dataclasses

        struct_to_grow = dataclasses.replace(
            struct, atoms=struct.asymmetric_atoms, is_asymmetric_unit_only=True
        )
        grown_atoms, grown_bonds = grow_molecules(struct_to_grow)
        assert len(grown_atoms) > 0

        # Find some symmetry generated C1 (where is_original_asym is False)
        c1_syms = [a for a in grown_atoms if a.label == "C1" and not a.is_original_asym]
        assert len(c1_syms) > 0
        for c1_sym in c1_syms:
            assert c1_sym.u_cart is not None
            # Under inversion, R = -I, so R_cart @ U @ R_cart.T = (-I) @ U @ (-I) = U.
            # Thus, the size and shape should be preserved exactly.
            assert np.allclose(c1_sym.u_cart[0, 0], 0.05)
            assert np.allclose(c1_sym.u_cart[1, 1], 0.01)

    finally:
        os.remove(temp_path)


def test_embedded_fcf_data_block_does_not_hide_the_structure():
    """Olex2 puts a whole FCF (with its own ``data_`` line) inside a text field."""
    from cif_viewer.parser import _mask_embedded_data_blocks

    cif_content = """data_expt
_cell_length_a 5.0
_cell_length_b 5.0
_cell_length_c 5.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'

loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
C1 C 0.0 0.0 0.0 1.0
O1 O 0.5 0.5 0.5 1.0

_iucr_refine_fcf_details
;
data_expt
_shelx_refln_list_code 4
loop_
_refln_index_h
_refln_index_k
_refln_index_l
_refln_F_squared_calc
1 0 0 100.00
;
"""

    assert "\n.data_expt" in _mask_embedded_data_blocks(cif_content)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".cif", delete=False, encoding="utf-8"
    ) as fh:
        fh.write(cif_content)
        temp_path = fh.name

    try:
        structures = parse_cif_file_pymatgen(temp_path)
        assert len(structures) == 1
        assert sorted(a.element for a in structures[0].atoms) == ["C", "O"]
    finally:
        os.remove(temp_path)


INVERSION = ("x,y,z", "-x,-y,-z")
P3_OPS = ("x,y,z", "-y,x-y,z", "-x+y,-x,z")


def _write_cif(
    tmp_path, sites, columns=("type_symbol",), ops=(), tags=(), gamma=90, bom=False
):
    """A 10 Angstrom cell; each site is label, x, y, z and the given columns."""
    lines = ["data_test"]
    lines += [f"_cell_length_{axis} 10.0" for axis in "abc"]
    lines += ["_cell_angle_alpha 90", "_cell_angle_beta 90"]
    lines += [f"_cell_angle_gamma {gamma}", *tags]
    if ops:
        lines += ["loop_", "_symmetry_equiv_pos_as_xyz", *(f"'{op}'" for op in ops)]
    lines += ["loop_"]
    names = ("label", "fract_x", "fract_y", "fract_z", *columns)
    lines += [f"_atom_site_{name}" for name in names]
    path = tmp_path / "test.cif"
    path.write_text(
        "\n".join([*lines, *sites]) + "\n", encoding="utf-8-sig" if bom else "utf-8"
    )
    return str(path)


def _read_pymatgen(path):
    return parse_cif_file_pymatgen(path)[0]


BOTH_READERS = pytest.mark.parametrize("read", [_read_pymatgen, parse_cif_file])


@BOTH_READERS
def test_element_without_type_symbol_follows_the_formula(tmp_path, read):
    """HO1 was read as holmium, CD1 as cadmium and CA1 as calcium."""
    sites = ["HO1 .1 .1 .1", "CD1 .3 .3 .3", "CA1 .5 .5 .5", "CL1 .7 .7 .7"]
    tags = ["_chemical_formula_sum 'C2 H1 Cl1'"]
    structure = read(_write_cif(tmp_path, sites, columns=(), tags=tags))
    for atoms in (structure.atoms, structure.asymmetric_atoms):
        found = {atom.label: atom.element for atom in atoms}
        assert found == {"HO1": "H", "CD1": "C", "CA1": "C", "CL1": "Cl"}

    tags = ["_chemical_formula_sum 'Ho Cd Ca Cl'"]
    structure = read(_write_cif(tmp_path, sites, columns=(), tags=tags))
    assert {atom.element for atom in structure.atoms} == {"Ho", "Cd", "Ca", "Cl"}


@BOTH_READERS
@pytest.mark.parametrize("missing", ["?", "."])
def test_sites_without_coordinates_are_left_out_and_counted(tmp_path, read, missing):
    sites = ["C1 .1 .2 .3 C", f"H1 {missing} {missing} {missing} H", "O1 .5 .6 .7 O"]
    structure = read(_write_cif(tmp_path, sites, ops=INVERSION))
    assert sorted(atom.label for atom in structure.atoms) == ["C1", "C1", "O1", "O1"]
    assert [atom.element for atom in structure.asymmetric_atoms] == ["C", "O"]
    assert structure.notes == ("1 atom site(s) without coordinates were left out: H1.",)


@BOTH_READERS
def test_unreadable_symmetry_is_reported_and_not_applied(tmp_path, read):
    """pymatgen flattens the cell with 'x,y,q'; the space-group name is used."""
    path = _write_cif(
        tmp_path,
        ["C1 .1 .2 .3 C"],
        ops=("x,y,z", "x,y,q"),
        tags=["_symmetry_space_group_name_H-M 'P -1'"],
    )
    structure = read(path)
    positions = sorted(tuple(atom.fract.round(3)) for atom in structure.atoms)
    assert positions == [(0.1, 0.2, 0.3), (0.9, 0.8, 0.7)]
    assert "x,y,q" in structure.notes[0]


@BOTH_READERS
def test_images_of_a_rounded_special_position_are_one_atom(tmp_path, read):
    """0.333 for 1/3 gave three atoms 0.01 Angstrom apart in Packing."""
    sites = ["C1 0.333 0.667 0.25 C", "N1 0.1 0.2 0.3 N"]
    path = _write_cif(tmp_path, sites, ops=P3_OPS, gamma=120)
    labels = [atom.label for atom in read(path).atoms]
    assert labels.count("C1") == 1
    assert labels.count("N1") == 3


@pytest.mark.parametrize("bom", [False, True])
def test_builtin_reader_completes_the_unit_cell(tmp_path, bom):
    path = _write_cif(tmp_path, ["C1 .1 .2 .3 C"], ops=INVERSION, bom=bom)
    structure = parse_cif_file(path)
    assert len(structure.atoms) == 2
    assert len(structure.asymmetric_atoms) == 1
    assert not structure.is_asymmetric_unit_only


def test_byte_order_mark_does_not_stop_pymatgen(tmp_path):
    path = _write_cif(tmp_path, ["C1 .1 .2 .3 C"], ops=INVERSION, bom=True)
    assert len(parse_cif_file_pymatgen(path)) == 1


def test_deuterium_is_deuterium_in_the_unit_cell(tmp_path):
    path = _write_cif(tmp_path, ["H1 .3 .3 .3 H", "D1 .1 .2 .3 D"])
    structure = parse_cif_file_pymatgen(path)[0]
    assert {atom.label: atom.element for atom in structure.atoms} == {
        "H1": "H",
        "D1": "D",
    }
    assert len(make_pymatgen_structure(structure)) == 2


SHARED = [
    "C1 .1 .1 .1 C 0.6 1",
    "N1 .2 .1 .1 N 0.6 1",
    "C2 .1 .1 .1 C 0.4 2",
    "O2 .1 .2 .1 O 0.4 2",
    "S1 .5 .5 .5 S 1 .",
]


@pytest.mark.parametrize(
    "part, labels", [("1", ["C1", "N1", "S1"]), ("2", ["C2", "O2", "S1"])]
)
def test_disorder_part_keeps_the_atom_shared_with_another(tmp_path, part, labels):
    """pymatgen merges C1 and C2; Part 1 then had no carbon."""
    columns = ("type_symbol", "occupancy", "disorder_group")
    structure = parse_cif_file_pymatgen(_write_cif(tmp_path, SHARED, columns))[0]
    assert len(structure.atoms) == 4
    assert disorder_groups(structure.atoms) == ["1", "2"]

    selected = select_disorder_part(structure.atoms, part)
    assert sorted(atom.label for atom in selected) == labels
    assert make_pymatgen_structure(structure, part).composition["C"] == 1.0
    assert make_pymatgen_structure(structure).composition["C"] == pytest.approx(1.0)

    out = tmp_path / "out.cif"
    write_supercell_cif(str(out), structure, (1, 1, 1), selected_disorder_key=part)
    exported = parse_cif_file_pymatgen(str(out))[0]
    carbon = [atom for atom in exported.atoms if atom.element == "C"]
    assert [atom.occupancy for atom in carbon] == [0.6 if part == "1" else 0.4]


def test_disorder_part_picks_its_element_of_a_mixed_site(tmp_path):
    sites = ["Fe1 0 0 0 Fe 0.7 1", "Ni1 0 0 0 Ni 0.3 2"]
    columns = ("type_symbol", "occupancy", "disorder_group")
    structure = parse_cif_file_pymatgen(_write_cif(tmp_path, sites, columns))[0]
    assert [atom.element for atom in structure.atoms] == ["Fe"]
    for part, element in (("1", "Fe"), ("2", "Ni")):
        chosen = select_disorder_part(structure.atoms, part)
        assert [atom.element for atom in chosen] == [element]


def test_exported_labels_are_unique_and_keep_the_prime(tmp_path):
    sites = ["C1 .1 .2 .3 C", "C1' .4 .2 .3 C"]
    structure = parse_cif_file_pymatgen(_write_cif(tmp_path, sites, ops=INVERSION))[0]
    out = tmp_path / "out.cif"
    write_supercell_cif(str(out), structure, (2, 1, 1))
    labels = [atom.label for atom in parse_cif_file_pymatgen(str(out))[0].atoms]
    assert len(set(labels)) == len(labels) == 8
    assert sum("'" in label for label in labels) == 4


def test_unreadable_structure_is_returned_as_a_problem(tmp_path):
    good = open(_write_cif(tmp_path, ["C1 .1 .2 .3 C"]), encoding="utf-8").read()
    bad = good.replace("data_test", "data_bad").replace("_a 10.0", "_a x")
    path = tmp_path / "two.cif"
    path.write_text(good + bad, encoding="utf-8")
    problems = []
    assert len(parse_cif_file_pymatgen(str(path), problems)) == 1
    assert len(problems) == 1 and "Structure bad" in problems[0]
