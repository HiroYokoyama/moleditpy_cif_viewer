"""Coverage extras for cif_viewer.rdkit_bridge."""

import numpy as np

from cif_viewer.rdkit_bridge import render_atoms_to_rdkit_mol
from cif_viewer.parser import RenderAtom


def test_render_atoms_to_rdkit_mol_dedups_duplicate_bonds():
    atoms = [
        RenderAtom("C1", "C", 0, (0, 0, 0), np.array([0.0, 0.0, 0.0])),
        RenderAtom("C2", "C", 1, (0, 0, 0), np.array([1.5, 0.0, 0.0])),
    ]
    # (0, 1) and (1, 0) are the same bond -- the second occurrence must be
    # skipped rather than raising a "bond already exists" RDKit error.
    bonds = [(0, 1), (1, 0), (0, 1)]
    mol = render_atoms_to_rdkit_mol(atoms, bonds)
    assert mol.GetNumBonds() == 1


def test_unknown_bond_orders_are_marked():
    """MoleditPy must not optimize bonds that come from the distances alone."""
    from types import SimpleNamespace

    from cif_viewer.viewer import CifViewerWidget

    ethene = [("C", 0.0, 0.0), ("C", 1.33, 0.0), ("H", -0.57, 0.92), ("H", -0.57, -0.92)]
    ethene += [("H", 1.9, 0.92), ("H", 1.9, -0.92)]
    atoms = [
        SimpleNamespace(element=element, position=np.array([x, y, 0.0]))
        for element, x, y in ethene
    ]
    bonds = [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)]
    host = SimpleNamespace(is_xyz_derived=False)
    buttons = []
    context = SimpleNamespace(
        current_molecule=None,
        set_3d_features_enabled=lambda on: buttons.append((on, host.is_xyz_derived)),
    )
    viewer = SimpleNamespace(context=context, _main_window=lambda: host)
    for known in (False, True):
        mol = render_atoms_to_rdkit_mol(atoms, bonds, determine_bond_order=known)
        assert bool(mol.HasProp("_xyz_skip_checks")) is not known
        CifViewerWidget._draw_with_moleditpy(viewer, mol)
        assert viewer.context.current_molecule is mol
        assert host.is_xyz_derived is not known
    assert buttons == [(True, True), (True, False)]
