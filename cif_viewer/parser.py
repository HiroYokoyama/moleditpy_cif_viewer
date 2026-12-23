from __future__ import annotations

from dataclasses import dataclass, replace
import math
import os
import re
import logging
import warnings
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

MAX_CIF_BYTES = 64 * 1024 * 1024
MAX_RENDER_ATOMS = 100_000


def _read_cif_file(path):
    if os.path.getsize(path) > MAX_CIF_BYTES:
        raise ValueError("CIF file exceeds the supported 64 MiB size.")
    with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
        text = handle.read(MAX_CIF_BYTES + 1)
    if len(text) > MAX_CIF_BYTES:
        raise ValueError("CIF file exceeds the supported 64 MiB size.")
    return text


# pymatgen's SpaceGroup (a monty Singleton) emits a UserWarning when a CIF
# uses a non-standard Hermann-Mauguin symbol (e.g. 'I1a1').  The warning is
# cosmetic: pymatgen falls back to the short symbol and parsing continues.
# Suppress it globally so it never reaches the user's console.
warnings.filterwarnings(
    "ignore",
    message="Full symbol not available",
    category=UserWarning,
)


_UNCERTAINTY_RE = re.compile(
    r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)(?:\(\d+\))?$"
)


@dataclass(frozen=True)
class CifAtom:
    label: str
    element: str
    fract: np.ndarray
    cart: np.ndarray
    occupancy: Optional[float] = None
    disorder_group: Optional[str] = None
    disorder_assembly: Optional[str] = None
    u_cart: Optional[np.ndarray] = None
    # Every (element, occupancy) of a mixed site such as Fe0.5Ni0.5; None for
    # a site holding one element.  ``element`` stays the one drawn.
    species: Optional[Tuple[Tuple[str, float], ...]] = None
    # The file's own sites when several disorder parts share this position;
    # disorder_group is then None, because the site belongs to each of them.
    parts: Optional[Tuple["CifAtom", ...]] = None

    @property
    def disorder_key(self) -> Optional[str]:
        if self.disorder_group is None:
            return None
        if self.disorder_assembly is not None:
            return f"{self.disorder_assembly}_{self.disorder_group}"
        return self.disorder_group


@dataclass(frozen=True)
class CifStructure:
    name: str
    cell_lengths: Tuple[float, float, float]
    cell_angles: Tuple[float, float, float]
    lattice: np.ndarray
    atoms: Tuple[CifAtom, ...]
    u_cart: Optional[np.ndarray] = None
    space_group: Optional[str] = None
    space_group_number: Optional[str] = None
    crystal_system: Optional[str] = None
    formula: Optional[str] = None
    r1: Optional[str] = None
    wr2: Optional[str] = None
    goof: Optional[str] = None
    is_asymmetric_unit_only: bool = False
    cell_a_str: Optional[str] = None
    cell_b_str: Optional[str] = None
    cell_c_str: Optional[str] = None
    cell_alpha_str: Optional[str] = None
    cell_beta_str: Optional[str] = None
    cell_gamma_str: Optional[str] = None
    volume: Optional[str] = None
    z: Optional[str] = None
    density: Optional[str] = None
    mu: Optional[str] = None
    f000: Optional[str] = None
    temp: Optional[str] = None
    wavelength: Optional[str] = None
    crystal_size: Optional[str] = None
    theta_range: Optional[str] = None
    hkl_ranges: Optional[str] = None
    reflns_collected: Optional[str] = None
    reflns_unique: Optional[str] = None
    r_int: Optional[str] = None
    completeness: Optional[str] = None
    refinement_method: Optional[str] = None
    num_reflns: Optional[str] = None
    num_params: Optional[str] = None
    num_restraints: Optional[str] = None
    max_shift: Optional[str] = None
    diff_peak_hole: Optional[str] = None
    r1_gt: Optional[str] = None
    wr2_gt: Optional[str] = None
    r1_all: Optional[str] = None
    wr2_all: Optional[str] = None
    z_prime: Optional[str] = None
    flack: Optional[str] = None
    asymmetric_atoms: Optional[Tuple[CifAtom, ...]] = None
    # Symmetry operations of the file (pymatgen SymmOp).  None when it lists
    # none that can be read and only the space-group name is left to go by.
    symmetry_ops: Optional[Tuple] = None
    # What the reader left out or had to assume, in sentences for the user.
    notes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class RenderAtom:
    label: str
    element: str
    base_index: int
    image: Tuple[int, int, int]
    position: np.ndarray
    disorder_group: Optional[str] = None
    disorder_assembly: Optional[str] = None
    is_original_asym: bool = False
    u_cart: Optional[np.ndarray] = None
    occupancy: Optional[float] = None
    species: Optional[Tuple[Tuple[str, float], ...]] = None

    @property
    def disorder_key(self) -> Optional[str]:
        if self.disorder_group is None:
            return None
        if self.disorder_assembly is not None:
            return f"{self.disorder_assembly}_{self.disorder_group}"
        return self.disorder_group


def parse_cif_file(path: str) -> CifStructure:
    """Read the first structure of a file without pymatgen's CIF reader."""
    return _complete_unit_cell(parse_cif(_read_cif_file(path), name=path))


def _complete_unit_cell(structure: CifStructure) -> CifStructure:
    """Apply the symmetry of the file to a structure of its listed sites."""
    symops = structure.symmetry_ops
    if symops:
        note = None
    else:
        symops = _named_operations(structure.space_group)
        note = (
            "The symmetry was taken from the space-group name."
            if symops
            else "No usable symmetry was found: only the atoms listed in the file are shown."
        )
    notes = structure.notes + ((note,) if note else ())
    if not symops:
        return replace(structure, notes=notes)
    structure = replace(structure, symmetry_ops=tuple(symops), notes=notes)
    atoms, _ = _expand_to_unit_cell(structure, structure.atoms)
    return replace(structure, atoms=tuple(atoms), is_asymmetric_unit_only=False)


def select_disorder_part(
    atoms: Iterable[CifAtom], selected_key: Optional[str]
) -> List[CifAtom]:
    """The atoms present when one disorder part is chosen; None keeps all."""
    if selected_key is None:
        return list(atoms)

    def belongs(atom):
        return atom.disorder_group is None or selected_key in (
            atom.disorder_group,
            atom.disorder_key,
        )

    selected = []
    for atom in atoms:
        if not getattr(atom, "parts", None):
            if belongs(atom):
                selected.append(atom)
            continue
        chosen = [part for part in atom.parts if belongs(part)]
        if not chosen:
            continue
        occupancies: Dict[str, float] = {}
        for part in chosen:
            occupancies[part.element] = occupancies.get(part.element, 0.0) + (
                1.0 if part.occupancy is None else part.occupancy
            )
        element = max(occupancies, key=occupancies.get)
        lead = next(part for part in chosen if part.element == element)
        selected.append(
            replace(
                atom,
                label=lead.label,
                element=element,
                occupancy=occupancies[element],
                disorder_group=lead.disorder_group,
                disorder_assembly=lead.disorder_assembly,
                species=tuple(occupancies.items()) if len(occupancies) > 1 else None,
                parts=None,
            )
        )
    return selected


def disorder_groups(atoms: Iterable[CifAtom]) -> List[str]:
    """The disorder groups found among the atoms, sorted."""
    groups = {
        site.disorder_group
        for atom in atoms
        for site in getattr(atom, "parts", None) or (atom,)
    }
    return sorted(groups - {None})


def _get_first_tag_value(block_data, keys: List[str]) -> Optional[str]:
    lower_map = {k.lower(): k for k in block_data.keys()}
    for key in keys:
        key_lower = key.lower()
        if key_lower in lower_map:
            vals = block_data[lower_map[key_lower]]
            if vals is not None:
                val = vals[0] if isinstance(vals, (list, tuple)) else vals
                cleaned = str(val).strip().strip("'\"")
                if cleaned not in {".", "?", ""}:
                    return cleaned
    return None


def _extract_metadata(
    get_val, num_symops: Optional[int] = None
) -> Dict[str, Optional[str]]:
    c_max = get_val(["_exptl_crystal_size_max"])
    c_mid = get_val(["_exptl_crystal_size_mid"])
    c_min = get_val(["_exptl_crystal_size_min"])
    if c_max and c_mid and c_min:
        crystal_size = f"{c_max} x {c_mid} x {c_min}"
    elif c_max:
        crystal_size = c_max
    else:
        crystal_size = None

    t_min = get_val(["_diffrn_reflns_theta_min"])
    t_max = get_val(["_diffrn_reflns_theta_max"])
    if t_min and t_max:
        theta_range = f"{t_min} to {t_max}"
    elif t_max:
        theta_range = f"up to {t_max}"
    else:
        theta_range = None

    h_min = get_val(["_diffrn_reflns_limit_h_min"])
    h_max = get_val(["_diffrn_reflns_limit_h_max"])
    k_min = get_val(["_diffrn_reflns_limit_k_min"])
    k_max = get_val(["_diffrn_reflns_limit_k_max"])
    l_min = get_val(["_diffrn_reflns_limit_l_min"])
    l_max = get_val(["_diffrn_reflns_limit_l_max"])
    if all(v is not None for v in [h_min, h_max, k_min, k_max, l_min, l_max]):
        hkl_ranges = f"h: {h_min}/{h_max}, k: {k_min}/{k_max}, l: {l_min}/{l_max}"
    else:
        hkl_ranges = None

    dp_max = get_val(["_refine_diff_density_max"])
    dp_min = get_val(["_refine_diff_density_min"])
    if dp_max and dp_min:
        diff_peak_hole = f"{dp_max} / {dp_min}"
    elif dp_max:
        diff_peak_hole = dp_max
    else:
        diff_peak_hole = None

    z = get_val(["_cell_formula_units_z"])
    z_prime = get_val(
        [
            "_cell_formula_units_z'",
            "_cell_formula_units_zprime",
            "_cell_formula_units_z_prime",
        ]
    )
    if not z_prime and z and num_symops:
        try:
            z_val = parse_cif_number(z)
            calc_z_prime = z_val / num_symops
            if calc_z_prime.is_integer():
                z_prime = str(int(calc_z_prime))
            else:
                z_prime = f"{calc_z_prime:.4f}".rstrip("0").rstrip(".")
        except Exception as exc:
            logging.debug("Failed to calculate Z' value: %s", exc)

    flack = get_val(
        ["_refine_absolute_configuration_flack", "_refine_ls_abs_structure_Flack"]
    )

    return {
        "cell_a_str": get_val(["_cell_length_a"]),
        "cell_b_str": get_val(["_cell_length_b"]),
        "cell_c_str": get_val(["_cell_length_c"]),
        "cell_alpha_str": get_val(["_cell_angle_alpha"]),
        "cell_beta_str": get_val(["_cell_angle_beta"]),
        "cell_gamma_str": get_val(["_cell_angle_gamma"]),
        "volume": get_val(["_cell_volume"]),
        "z": z,
        "z_prime": z_prime,
        "density": get_val(
            ["_exptl_crystal_density_diffrn", "_exptl_crystal_density_meas"]
        ),
        "mu": get_val(["_exptl_absorpt_coefficient_mu"]),
        "f000": get_val(["_exptl_crystal_f_000"]),
        "temp": get_val(["_diffrn_ambient_temperature", "_diffrn_reflns_temperature"]),
        "wavelength": get_val(["_diffrn_radiation_wavelength"]),
        "crystal_size": crystal_size,
        "theta_range": theta_range,
        "hkl_ranges": hkl_ranges,
        "reflns_collected": get_val(["_diffrn_reflns_number"]),
        "reflns_unique": get_val(["_reflns_number_total"]),
        "r_int": get_val(
            ["_diffrn_reflns_av_r_equivalents", "_diffrn_reflns_av_uneti/neti"]
        ),
        "completeness": get_val(
            [
                "_diffrn_measured_fraction_theta_max",
                "_diffrn_measured_fraction_theta_full",
            ]
        ),
        "refinement_method": get_val(["_refine_ls_structure_factor_coef"]),
        "num_reflns": get_val(["_refine_ls_number_reflns"]),
        "num_params": get_val(["_refine_ls_number_parameters"]),
        "num_restraints": get_val(["_refine_ls_number_restraints"]),
        "max_shift": get_val(["_refine_ls_shift/su_max", "_refine_ls_shift/esd_max"]),
        "diff_peak_hole": diff_peak_hole,
        "flack": flack,
        "r1_gt": get_val(["_refine_ls_r_factor_gt", "_refine_ls_r_factor_obs"]),
        "wr2_gt": get_val(["_refine_ls_wr_factor_gt"]),
        "r1_all": get_val(["_refine_ls_r_factor_all"]),
        "wr2_all": get_val(["_refine_ls_wr_factor_all", "_refine_ls_wr_factor_ref"]),
    }


def _count_symops_from_block_data(block_data_lower) -> int:
    for key in [
        "_space_group_symop_operation_xyz",
        "_space_group_symop.operation_xyz",
        "_symmetry_equiv_pos_as_xyz",
        "_symmetry.equiv_pos_as_xyz",
    ]:
        if key in block_data_lower:
            vals = block_data_lower[key]
            if isinstance(vals, (list, tuple)):
                return len(vals)
            elif vals is not None:
                return 1
    return 0


def _count_symops_from_loops(loops) -> int:
    for headers, rows in loops:
        for h in headers:
            if h.lower() in _SYMOP_TAGS:
                return len(rows)
    return 0


_SYMOP_TAGS = {
    "_space_group_symop_operation_xyz",
    "_space_group_symop.operation_xyz",
    "_symmetry_equiv_pos_as_xyz",
    "_symmetry.equiv_pos_as_xyz",
}


def _symops_from_loops(loops) -> Tuple[Optional[Tuple], Optional[str]]:
    """The operations a CIF lists, or None and the row that cannot be read."""
    for headers, rows in loops:
        for header in headers:
            if header.lower() not in _SYMOP_TAGS or not rows:
                continue
            values = [row[header] for row in rows]
            try:
                ops, bad = _read_symops(values)
            except ImportError as exc:
                return None, str(exc)
            return ops, None if all(map(_is_missing, values)) else bad
    return None, None


def _formula_elements(formula: Optional[str]) -> frozenset:
    """Elements of a ``_chemical_formula_sum`` value, such as 'C12 H10 Cu O2'."""
    tokens = str(formula or "").split()
    elements = set()
    for token in tokens:
        single = re.fullmatch(r"([A-Za-z]{1,2})[\d.]*", token)
        if single and (len(tokens) > 1 or not single.group(1).isupper()):
            elements.add(normalize_element(single.group(1)))
        else:
            elements.update(re.findall(r"[A-Z][a-z]?", token))
    return frozenset(elements & _COVALENT_RADII.keys())


def _element_from_label(label: str, formula: frozenset = frozenset()) -> str:
    """Element a site label stands for: HO1 is H unless the formula holds Ho."""
    letters = re.sub(r"^[^A-Za-z]+", "", str(label))
    if letters.lower().startswith("wat"):
        return "O"
    two = normalize_element(letters)
    candidates = [name for name in (two, two[0]) if name in _COVALENT_RADII]
    for name in candidates:
        if name in formula:
            return name
    return candidates[0] if candidates else two


def _is_missing(value) -> bool:
    return str(value).strip().strip("'\"") in {"?", ".", ""}


def _has_coordinates(values) -> bool:
    try:
        return all(math.isfinite(parse_cif_number(value)) for value in values)
    except ValueError:
        return False


def _left_out_note(labels: Sequence[str]) -> str:
    names = ", ".join(labels[:5]) + (", ..." if len(labels) > 5 else "")
    return f"{len(labels)} atom site(s) without coordinates were left out: {names}."


def _clean_atom_sites(data: dict, loops) -> List[str]:
    """Drop sites without coordinates and settle elements, before pymatgen reads."""
    coord_keys = [f"_atom_site_fract_{axis}" for axis in "xyz"]
    labels = data.get("_atom_site_label")
    if not isinstance(labels, list) or not all(
        isinstance(data.get(key), list) and len(data[key]) == len(labels)
        for key in coord_keys
    ):
        return []
    notes = []
    dropped = {
        index
        for index, row in enumerate(zip(*(data[key] for key in coord_keys)))
        if not _has_coordinates(row)
    }
    if dropped:
        notes.append(_left_out_note([str(labels[i]) for i in sorted(dropped)]))
        elsewhere = {
            key for loop in loops if "_atom_site_label" not in loop for key in loop
        }
        for key, column in list(data.items()):
            if (
                key.startswith("_atom_site_")
                and key not in elsewhere
                and isinstance(column, list)
                and len(column) == len(labels)
            ):
                data[key] = [v for i, v in enumerate(column) if i not in dropped]
        labels = data["_atom_site_label"]

    symbols = data.get("_atom_site_type_symbol")
    if not isinstance(symbols, list) or len(symbols) != len(labels):
        symbols = ["?"] * len(labels)
    formula = _formula_elements(data.get("_chemical_formula_sum"))
    data["_atom_site_type_symbol"] = [
        _element_from_label(label, formula) if _is_missing(symbol) else symbol
        for symbol, label in zip(symbols, labels)
    ]
    return notes


def _read_symops(rows) -> Tuple[Optional[Tuple], Optional[str]]:
    """The operations, or None and the first row that is not one."""
    from pymatgen.core.operations import SymmOp

    ops = []
    for row in rows:
        try:
            op = SymmOp.from_xyz_str(str(row))
        except Exception as exc:
            logging.debug("Failed to read symmetry operation %s: %s", row, exc)
            return None, str(row)
        # Text that is no operation can still parse, to a singular matrix.
        if not np.isclose(abs(np.linalg.det(op.rotation_matrix)), 1.0):
            return None, str(row)
        ops.append(op)
    return tuple(ops), None


def _drop_unreadable_symops(data: dict) -> Optional[str]:
    """Remove operation lists pymatgen would misread; return a bad row, if any.

    pymatgen turns text such as '?' or 'x,y,q' into a singular matrix, which
    puts false atoms on a plane or at the origin.
    """
    bad_row = None
    for key in list(data):
        if key.lower() not in _SYMOP_TAGS:
            continue
        rows = data[key] if isinstance(data[key], list) else [data[key]]
        ops, bad = _read_symops(rows)
        if ops is None:
            del data[key]
            if not all(_is_missing(row) for row in rows):
                bad_row = bad
    return bad_row


def _merge_close_images(struct) -> None:
    """Merge symmetry images of one site that are closer than 0.05 Angstrom.

    A special position written as 0.333 instead of 1/3 has images 0.001 apart,
    and pymatgen merges only below 0.0001.  Whole Molecule uses the same limit.
    """
    kept: Dict[Tuple, List[np.ndarray]] = {}
    duplicates = []
    matrix = struct.lattice.matrix
    for index, site in enumerate(struct):
        fract = np.asarray(site.frac_coords, dtype=float)
        images = kept.setdefault((site.label, str(site.species)), [])
        if images:
            delta = np.asarray(images) - fract
            delta -= np.round(delta)
            if np.any(np.sum((delta @ matrix) ** 2, axis=1) < 0.0025):
                duplicates.append(index)
                continue
        images.append(fract)
    if duplicates:
        struct.remove_sites(duplicates)


def _shared_sites(
    atoms: Sequence[CifAtom], symops: Sequence
) -> Dict[str, Tuple[CifAtom, ...]]:
    """Sites of different disorder parts at one position, by their last label.

    pymatgen merges them into one site and keeps that label.
    """
    if not symops or all(atom.disorder_group is None for atom in atoms):
        return {}
    rotations = np.array([op.rotation_matrix for op in symops])
    shifts = np.array([op.translation_vector for op in symops])
    groups: List[List[CifAtom]] = []
    for atom in atoms:
        images = rotations @ atom.fract + shifts
        for group in groups:
            delta = images - group[0].fract
            if np.any(np.all(np.abs(delta - np.round(delta)) < 2e-4, axis=1)):
                group.append(atom)
                break
        else:
            groups.append([atom])
    labels = [atom.label for atom in atoms]
    return {
        group[-1].label: tuple(group)
        for group in groups
        if len({atom.disorder_key for atom in group}) > 1
        and labels.count(group[-1].label) == 1
    }


def _parse_asymmetric_atoms(
    block_data_lower,
    lattice: np.ndarray,
    label_to_disorder: dict,
    label_to_adp: Optional[dict] = None,
) -> List[CifAtom]:
    atoms = []
    if "_atom_site_label" in block_data_lower:
        labels = block_data_lower["_atom_site_label"]
        fx = block_data_lower.get("_atom_site_fract_x", [])
        fy = block_data_lower.get("_atom_site_fract_y", [])
        fz = block_data_lower.get("_atom_site_fract_z", [])
        elements = block_data_lower.get("_atom_site_type_symbol", [])
        occupancies = block_data_lower.get("_atom_site_occupancy", [])

        # Ensure lists are aligned
        num_labels = len(labels)
        for idx_lbl in range(num_labels):
            try:
                if idx_lbl >= len(fx) or idx_lbl >= len(fy) or idx_lbl >= len(fz):
                    continue
                clean_lbl = str(labels[idx_lbl]).strip().strip("'\"")
                x = parse_cif_number(fx[idx_lbl])
                y = parse_cif_number(fy[idx_lbl])
                z = parse_cif_number(fz[idx_lbl])
                fract = np.array([x, y, z], dtype=float)
                cart = fract @ lattice

                if idx_lbl < len(elements):
                    el = normalize_element(elements[idx_lbl])
                else:
                    el = normalize_element(clean_lbl)

                occ = None
                if idx_lbl < len(occupancies):
                    try:
                        occ = parse_cif_number(occupancies[idx_lbl])
                    except ValueError as exc:
                        logging.debug("Failed to parse occupancy value: %s", exc)

                g, a = label_to_disorder.get(clean_lbl, (None, None))

                u_cart_atom = None
                if label_to_adp and clean_lbl in label_to_adp:
                    try:
                        u_orig_vals = list(label_to_adp[clean_lbl])
                        u11, u22, u33, u23, u13, u12 = u_orig_vals
                        U_frac_orig = np.array(
                            [[u11, u12, u13], [u12, u22, u23], [u13, u23, u33]],
                            dtype=float,
                        )
                        A = lattice.T
                        A_inv = np.linalg.inv(A)
                        N = np.diag([np.linalg.norm(x) for x in A_inv])
                        mat_ustar = N @ U_frac_orig @ N
                        u_cart_atom = A @ mat_ustar @ A.T
                    except Exception as exc:
                        logging.debug(
                            "Failed to compute asymmetric atom U_cart for %s: %s",
                            clean_lbl,
                            exc,
                        )

                atoms.append(
                    CifAtom(
                        label=clean_lbl,
                        element=el,
                        fract=fract,
                        cart=cart,
                        occupancy=occ,
                        disorder_group=g,
                        disorder_assembly=a,
                        u_cart=u_cart_atom,
                    )
                )
            except Exception as exc:
                logging.debug("Failed to parse atom: %s", exc)
    return atoms


def _mask_embedded_data_blocks(text: str) -> str:
    r"""Neutralise ``data_`` lines that live inside a ``;``-delimited text field.

    Olex2 embeds a whole FCF -- which begins with its own ``data_<name>`` line
    -- inside ``_iucr_refine_fcf_details``.  pymatgen splits the raw file on
    ``^\s*data_`` before it interprets semicolon text fields, so the real block
    is cut in half and the reflection-only remainder overwrites it under the
    same header, leaving no ``_atom_site_label``.
    """
    out = text.splitlines(keepends=True)
    in_text_field = False
    changed = False
    for i, line in enumerate(out):
        stripped = line.lstrip()
        if stripped.startswith(";"):
            in_text_field = not in_text_field
            continue
        if in_text_field and stripped.startswith("data_"):
            out[i] = "." + line
            changed = True
    return "".join(out) if changed else text


def parse_cif_file_pymatgen(
    path: str, problems: Optional[List[str]] = None
) -> List[CifStructure]:
    """Read every structure; ``problems`` receives a line per unreadable one."""
    from pymatgen.io.cif import CifParser

    # Suppress pymatgen/monty UserWarning emitted when a CIF uses a
    # non-standard Hermann-Mauguin symbol (e.g. 'I1a1') that is not in
    # pymatgen's full-symbol database.  The SpaceGroup singleton is created
    # lazily inside CifParser, _get_structure, get_symops, and
    # SpacegroupAnalyzer — so the filter must cover the entire function.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Full symbol not available",
            category=UserWarning,
            module="monty",
        )

        raw_text = _read_cif_file(path)
        safe_text = _mask_embedded_data_blocks(raw_text)
        parser = CifParser.from_str(safe_text)
        structures = []

        for name, block in parser._cif.data.items():
            if not any(
                key.lower().startswith(("_atom_site_fract", "_atom_site_cartn"))
                for key in block.data
            ):
                # A publication or global block: no structure, not an error.
                logging.debug("CIF block %s holds no atom sites; skipped", name)
                continue
            try:
                notes = _clean_atom_sites(block.data, block.loops)
                bad_symop = _drop_unreadable_symops(block.data)
                struct = parser._get_structure(
                    block, primitive=False, symmetrized=False
                )
                if struct is None:
                    raise ValueError("it holds no readable atom sites")
                _merge_close_images(struct)
                if bad_symop is not None:
                    notes.append(
                        f"The symmetry operation '{bad_symop}' of the file cannot be "
                        "read, so the list was not used. "
                        f"{len(parser.symmetry_operations)} operation(s) known for the "
                        "space group were applied instead: check the cell contents."
                    )

                block_data_lower = {k.lower(): v for k, v in block.data.items()}

                # Get spacegroup symmetry operations
                symops = []
                try:
                    symops = parser.get_symops(block)
                except Exception as exc:
                    logging.debug("pymatgen get_symops failed: %s", exc)
                if not symops:
                    try:
                        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

                        sga = SpacegroupAnalyzer(struct)
                        symops = sga.get_space_group_operations()
                    except Exception as exc:
                        logging.debug(
                            "SpacegroupAnalyzer get_space_group_operations failed: %s",
                            exc,
                        )

                label_to_adp = {}
                if "_atom_site_aniso_label" in block_data_lower:
                    aniso_loop = None
                    for loop in block.loops:
                        if any("aniso" in c.lower() for c in loop):
                            aniso_loop = loop
                            break

                    if aniso_loop:
                        label_col = None
                        val_cols = {}
                        is_b = False
                        for col in aniso_loop:
                            c_low = col.lower()
                            if "label" in c_low:
                                label_col = col
                            for suffix in ["11", "22", "33", "12", "13", "23"]:
                                if c_low.endswith("u_" + suffix):
                                    val_cols[suffix] = col
                                elif c_low.endswith("b_" + suffix):
                                    val_cols[suffix] = col
                                    is_b = True

                        if label_col and "11" in val_cols:
                            labels_list = block_data_lower[label_col.lower()]
                            num_entries = len(labels_list)

                            for i in range(num_entries):
                                lbl = labels_list[i]
                                try:
                                    u_vals = {}
                                    for suffix in ["11", "22", "33", "12", "13", "23"]:
                                        col = val_cols.get(suffix)
                                        val = 0.0
                                        if col and i < len(
                                            block_data_lower[col.lower()]
                                        ):
                                            val = parse_cif_number(
                                                block_data_lower[col.lower()][i]
                                            )
                                            if is_b:
                                                val = val / (8.0 * math.pi * math.pi)
                                        u_vals[suffix] = val

                                    phonopy_order = [
                                        u_vals.get("11", 0.0),
                                        u_vals.get("22", 0.0),
                                        u_vals.get("33", 0.0),
                                        u_vals.get("23", 0.0),
                                        u_vals.get("13", 0.0),
                                        u_vals.get("12", 0.0),
                                    ]
                                    label_to_adp[lbl] = phonopy_order
                                except Exception as exc:
                                    logging.debug(
                                        "Failed parsing ADP parameters for label %s: %s",
                                        lbl,
                                        exc,
                                    )

                u_cart_data = None
                if label_to_adp:
                    A = struct.lattice.matrix.T
                    A_inv = np.linalg.inv(A)
                    N = np.diag([np.linalg.norm(x) for x in A_inv])

                    # Build mapping of clean labels to their original asymmetric unit fractional coordinates
                    label_to_frac_orig = {}
                    if "_atom_site_label" in block_data_lower:
                        labels = block_data_lower["_atom_site_label"]
                        fx = block_data_lower.get("_atom_site_fract_x", [])
                        fy = block_data_lower.get("_atom_site_fract_y", [])
                        fz = block_data_lower.get("_atom_site_fract_z", [])
                        for idx_lbl, lbl in enumerate(labels):
                            try:
                                clean_lbl = str(lbl).strip().strip("'\"")
                                x = parse_cif_number(fx[idx_lbl])
                                y = parse_cif_number(fy[idx_lbl])
                                z = parse_cif_number(fz[idx_lbl])
                                label_to_frac_orig[clean_lbl] = np.array([x, y, z])
                            except Exception as exc:
                                logging.debug(
                                    "Failed parsing fractional coordinates for label %s: %s",
                                    clean_lbl,
                                    exc,
                                )

                    u_cart_list = []
                    for site in struct:
                        lbl = str(getattr(site, "label", "")).strip().strip("'\"")
                        if lbl in label_to_adp:
                            u_orig_vals = list(label_to_adp[lbl])
                            frac_orig = label_to_frac_orig.get(lbl)

                            u11, u22, u33, u23, u13, u12 = u_orig_vals
                            U_frac_orig = np.array(
                                [[u11, u12, u13], [u12, u22, u23], [u13, u23, u33]],
                                dtype=float,
                            )

                            # Convert original U_frac to Cartesian U_cart
                            mat_ustar = N @ U_frac_orig @ N
                            U_cart_orig = A @ mat_ustar @ A.T

                            if frac_orig is not None and symops:
                                frac_site = site.frac_coords
                                matched_op = None
                                for op in symops:
                                    res = op.operate(frac_orig)
                                    diff = res - frac_site
                                    diff_mod = diff - np.round(diff)
                                    if np.allclose(diff_mod, 0.0, atol=1e-4):
                                        matched_op = op
                                        break

                                if matched_op is not None:
                                    R = matched_op.rotation_matrix
                                    R_cart = A @ R @ A_inv
                                    U_cart_site = R_cart @ U_cart_orig @ R_cart.T
                                else:
                                    U_cart_site = U_cart_orig
                            else:
                                U_cart_site = U_cart_orig
                            u_cart_list.append(U_cart_site)
                        else:
                            u_cart_list.append(np.zeros((3, 3)))

                    if u_cart_list and any(
                        not np.allclose(m, 0.0) for m in u_cart_list
                    ):
                        u_cart_data = np.array(u_cart_list, dtype=float)

                # Build label_to_disorder map
                label_to_disorder = {}
                label_key = None
                group_key = None
                assembly_key = None
                for k in block_data_lower.keys():
                    k_norm = k.lower().lstrip("_")
                    if k_norm == "atom_site_label":
                        label_key = k
                    elif k_norm == "atom_site_disorder_group":
                        group_key = k
                    elif k_norm == "atom_site_disorder_assembly":
                        assembly_key = k

                if label_key is not None:
                    labels = block_data_lower[label_key]
                    groups = (
                        block_data_lower[group_key] if group_key is not None else []
                    )
                    assemblies = (
                        block_data_lower[assembly_key]
                        if assembly_key is not None
                        else []
                    )
                    for idx_lbl, lbl in enumerate(labels):
                        try:
                            clean_lbl = str(lbl).strip().strip("'\"")
                            g = (
                                str(groups[idx_lbl]).strip().strip("'\"")
                                if idx_lbl < len(groups)
                                else None
                            )
                            a = (
                                str(assemblies[idx_lbl]).strip().strip("'\"")
                                if idx_lbl < len(assemblies)
                                else None
                            )
                            if g in {".", "?", ""}:
                                g = None
                            if a in {".", "?", ""}:
                                a = None
                            label_to_disorder[clean_lbl] = (g, a)
                        except Exception as exc:
                            logging.debug(
                                "Failed to parse disorder info for label %s: %s",
                                lbl,
                                exc,
                            )

                # Extract cell metadata and refinement factors
                space_group = _get_first_tag_value(
                    block_data_lower,
                    [
                        "_space_group_name_h-m_alt",
                        "_symmetry_space_group_name_h-m",
                        "_space_group.symmetry_space_group_name_h-m",
                    ],
                )

                # Whole Molecule must use the operations Packing was built
                # with: the name does not tell the origin choice, and pymatgen
                # does not know short names such as 'P 21/c'.  Without a name
                # or operations in the file, pymatgen applied the identity (or
                # the group number); a name guessed below must not add more.
                num_listed = _count_symops_from_block_data(block_data_lower)
                symmetry_ops = None
                if symops and (
                    num_listed == len(symops)
                    or not space_group
                    or bad_symop is not None
                ):
                    # A magnetic CIF has its own list, kept only on the parser.
                    applied = getattr(parser, "symmetry_operations", None)
                    symmetry_ops = tuple(applied or symops)

                if not space_group:
                    try:
                        space_group = struct.get_space_group_info()[0]
                    except Exception as exc:
                        logging.debug(
                            "Failed to get space group info from structure: %s", exc
                        )

                space_group_number = _get_first_tag_value(
                    block_data_lower,
                    [
                        "_space_group_it_number",
                        "_space_group.it_number",
                        "_symmetry_int_tables_number",
                        "_symmetry.int_tables_number",
                    ],
                )
                if not space_group_number:
                    try:
                        space_group_number = str(struct.get_space_group_info()[1])
                    except Exception as exc:
                        logging.debug(
                            "Failed to get space group number info from structure: %s",
                            exc,
                        )
                if not space_group_number:
                    try:
                        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

                        sga = SpacegroupAnalyzer(struct)
                        space_group_number = str(sga.get_space_group_number())
                    except Exception as exc:
                        logging.debug(
                            "SpacegroupAnalyzer get_space_group_number failed: %s", exc
                        )

                crystal_system = _get_first_tag_value(
                    block_data_lower,
                    ["_space_group_crystal_system", "_symmetry_cell_setting"],
                )
                if not crystal_system:
                    try:
                        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

                        sga = SpacegroupAnalyzer(struct)
                        crystal_system = sga.get_crystal_system()
                    except Exception as exc:
                        logging.debug(
                            "SpacegroupAnalyzer get_crystal_system failed: %s", exc
                        )

                formula = _get_first_tag_value(
                    block_data_lower,
                    [
                        "_chemical_formula_sum",
                        "_chemical_formula_structural",
                        "_chemical_formula_moiety",
                    ],
                )
                if not formula:
                    try:
                        formula = struct.formula
                    except Exception as exc:
                        logging.debug("Failed to get formula from structure: %s", exc)

                r1 = _get_first_tag_value(
                    block_data_lower,
                    [
                        "_refine_ls_r_factor_gt",
                        "_refine_ls_r_factor_obs",
                        "_refine_ls_r_factor_all",
                    ],
                )
                wr2 = _get_first_tag_value(
                    block_data_lower,
                    [
                        "_refine_ls_wr_factor_ref",
                        "_refine_ls_wr_factor_gt",
                        "_refine_ls_wr_factor_all",
                    ],
                )
                goof = _get_first_tag_value(
                    block_data_lower,
                    [
                        "_refine_ls_goodness_of_fit_ref",
                        "_refine_ls_goodness_of_fit_all",
                    ],
                )

                num_symops = (
                    len(symops)
                    if symops
                    else _count_symops_from_block_data(block_data_lower)
                )
                if num_symops == 0:
                    num_symops = None

                metadata = _extract_metadata(
                    lambda keys: _get_first_tag_value(block_data_lower, keys),
                    num_symops=num_symops,
                )

                asym_atoms = _parse_asymmetric_atoms(
                    block_data_lower,
                    struct.lattice.matrix,
                    label_to_disorder,
                    label_to_adp,
                )

                cif_struct = _structure_from_pymatgen(
                    struct,
                    name or "Structure",
                    u_cart_data,
                    label_to_disorder=label_to_disorder,
                    space_group=space_group,
                    space_group_number=space_group_number,
                    crystal_system=crystal_system,
                    formula=formula,
                    r1=r1,
                    wr2=wr2,
                    goof=goof,
                    asymmetric_atoms=tuple(asym_atoms) if asym_atoms else None,
                    symmetry_ops=symmetry_ops,
                    shared_sites=_shared_sites(
                        asym_atoms, getattr(parser, "symmetry_operations", None)
                    ),
                    notes=tuple(notes),
                    **metadata,
                )

                structures.append(cif_struct)
            except Exception as exc:
                logging.error("Failed to parse structure block %s: %s", name, exc)
                if problems is not None:
                    problems.append(f"Structure {name} could not be read: {exc}")

        return structures


def _site_species(
    site, label
) -> Tuple[str, float, Optional[Tuple[Tuple[str, float], ...]]]:
    """Element drawn, its occupancy, and the full list for a mixed site.

    pymatgen keeps the occupancy on the site's composition; sites have no
    ``occupancy`` attribute, so reading one always gave 1.0 and a half-occupied
    disorder part or solvent counted in full in the powder pattern.  Two
    elements sharing a position are merged into one site, and only the first
    was kept.
    """
    try:
        items = [
            (normalize_element(getattr(sp, "symbol", str(sp))), float(amount))
            for sp, amount in site.species.items()
        ]
    except Exception as exc:  # pragma: no cover - unusual species objects
        logging.debug("Could not read site composition: %s", exc)
        items = []
    if not items:
        return normalize_element(site.species_string), 1.0, None
    label_element = normalize_element(label)
    # The most occupied element is drawn; on a tie, the one the label names.
    element, occupancy = max(
        items, key=lambda item: (item[1], item[0] == label_element)
    )
    return element, occupancy, (tuple(items) if len(items) > 1 else None)


def _structure_from_pymatgen(
    struct,
    name: str,
    u_cart: Optional[np.ndarray] = None,
    label_to_disorder: Optional[Dict[str, Tuple[Optional[str], Optional[str]]]] = None,
    space_group: Optional[str] = None,
    space_group_number: Optional[str] = None,
    crystal_system: Optional[str] = None,
    formula: Optional[str] = None,
    r1: Optional[str] = None,
    wr2: Optional[str] = None,
    goof: Optional[str] = None,
    asymmetric_atoms: Optional[Tuple[CifAtom, ...]] = None,
    shared_sites: Optional[Dict[str, Tuple[CifAtom, ...]]] = None,
    **kwargs,
) -> CifStructure:
    cell_lengths = struct.lattice.lengths
    cell_angles = struct.lattice.angles
    lattice = struct.lattice.matrix

    if label_to_disorder is None:
        label_to_disorder = {}
    listed_elements = {atom.label: atom.element for atom in asymmetric_atoms or ()}

    atoms = []
    for i, site in enumerate(struct):
        label = getattr(site, "label", f"{site.species_string}{i + 1}")
        fract = site.frac_coords
        cart = site.coords
        element, occupancy, species = _site_species(site, label)

        clean_lbl = str(label).strip().strip("'\"")
        # pymatgen calls deuterium H; the file's own site tells them apart.
        listed = listed_elements.get(clean_lbl)
        if element in _HYDROGENS and listed in _HYDROGENS:
            element = listed
        parts = (shared_sites or {}).get(clean_lbl)
        g, a = (None, None) if parts else label_to_disorder.get(clean_lbl, (None, None))

        u_cart_atom = None
        if u_cart is not None and i < len(u_cart):
            u_cart_atom = u_cart[i]
            if np.allclose(u_cart_atom, 0.0):
                u_cart_atom = None

        atoms.append(
            CifAtom(
                label=label,
                element=element,
                fract=fract,
                cart=cart,
                occupancy=occupancy,
                disorder_group=g,
                disorder_assembly=a,
                u_cart=u_cart_atom,
                species=species,
                parts=parts,
            )
        )

    return CifStructure(
        name=name,
        cell_lengths=(
            float(cell_lengths[0]),
            float(cell_lengths[1]),
            float(cell_lengths[2]),
        ),
        cell_angles=(
            float(cell_angles[0]),
            float(cell_angles[1]),
            float(cell_angles[2]),
        ),
        lattice=lattice,
        atoms=tuple(atoms),
        u_cart=u_cart,
        space_group=space_group,
        space_group_number=space_group_number,
        crystal_system=crystal_system,
        formula=formula,
        r1=r1,
        wr2=wr2,
        goof=goof,
        is_asymmetric_unit_only=False,
        asymmetric_atoms=asymmetric_atoms,
        **kwargs,
    )


def parse_cif(text: str, name: str = "CIF") -> CifStructure:
    if len(text) > MAX_CIF_BYTES:
        raise ValueError("CIF text exceeds the supported 64 MiB size.")
    tags, loops, data_name = _read_cif_tokens(text)
    structure_name = data_name or name

    lengths = (
        _required_float(tags, "_cell_length_a"),
        _required_float(tags, "_cell_length_b"),
        _required_float(tags, "_cell_length_c"),
    )
    angles = (
        _required_float(tags, "_cell_angle_alpha"),
        _required_float(tags, "_cell_angle_beta"),
        _required_float(tags, "_cell_angle_gamma"),
    )
    lattice = cell_vectors(lengths, angles)

    left_out: List[str] = []
    atoms = _atoms_from_loop(
        _find_atom_loop(loops),
        lattice,
        _formula_elements(tags.get("_chemical_formula_sum")),
        left_out,
    )
    if not atoms:
        raise ValueError("CIF does not contain readable atom positions.")

    def _get_tag_value_dict(tags_dict, keys: List[str]) -> Optional[str]:
        for key in keys:
            if key in tags_dict:
                cleaned = str(tags_dict[key]).strip().strip("'\"")
                if cleaned not in {".", "?", ""}:
                    return cleaned
        return None

    space_group = _get_tag_value_dict(
        tags,
        [
            "_space_group_name_h-m_alt",
            "_symmetry_space_group_name_h-m",
            "_space_group.symmetry_space_group_name_h-m",
        ],
    )
    space_group_number = _get_tag_value_dict(
        tags,
        [
            "_space_group_it_number",
            "_space_group.it_number",
            "_symmetry_int_tables_number",
            "_symmetry.int_tables_number",
        ],
    )
    crystal_system = _get_tag_value_dict(
        tags, ["_space_group_crystal_system", "_symmetry_cell_setting"]
    )
    formula = _get_tag_value_dict(
        tags,
        [
            "_chemical_formula_sum",
            "_chemical_formula_structural",
            "_chemical_formula_moiety",
        ],
    )
    r1 = _get_tag_value_dict(
        tags,
        [
            "_refine_ls_r_factor_gt",
            "_refine_ls_r_factor_obs",
            "_refine_ls_r_factor_all",
        ],
    )
    wr2 = _get_tag_value_dict(
        tags,
        [
            "_refine_ls_wr_factor_ref",
            "_refine_ls_wr_factor_gt",
            "_refine_ls_wr_factor_all",
        ],
    )
    goof = _get_tag_value_dict(
        tags, ["_refine_ls_goodness_of_fit_ref", "_refine_ls_goodness_of_fit_all"]
    )

    notes = [_left_out_note(left_out)] if left_out else []
    symmetry_ops, bad_symop = _symops_from_loops(loops)
    if bad_symop is not None:
        notes.append(
            "The symmetry operations of the file cannot be used "
            f"({bad_symop}): check the cell contents."
        )

    num_symops = _count_symops_from_loops(loops)
    if num_symops == 0:
        num_symops = None

    metadata = _extract_metadata(
        lambda keys: _get_tag_value_dict(tags, keys), num_symops=num_symops
    )

    return CifStructure(
        structure_name,
        lengths,
        angles,
        lattice,
        tuple(atoms),
        space_group=space_group,
        space_group_number=space_group_number,
        crystal_system=crystal_system,
        formula=formula,
        r1=r1,
        wr2=wr2,
        goof=goof,
        is_asymmetric_unit_only=True,
        asymmetric_atoms=tuple(atoms),
        symmetry_ops=symmetry_ops,
        notes=tuple(notes),
        **metadata,
    )


def cell_vectors(lengths: Sequence[float], angles_deg: Sequence[float]) -> np.ndarray:
    if (
        len(lengths) != 3
        or len(angles_deg) != 3
        or not np.isfinite(lengths).all()
        or not np.isfinite(angles_deg).all()
        or any(value <= 0 for value in lengths)
        or any(not 0 < value < 180 for value in angles_deg)
    ):
        raise ValueError(
            "Invalid cell: lengths must be positive and angles between 0 and 180 degrees."
        )
    a_len, b_len, c_len = lengths
    alpha, beta, gamma = [math.radians(angle) for angle in angles_deg]

    a_vec = np.array([a_len, 0.0, 0.0], dtype=float)
    b_vec = np.array([b_len * math.cos(gamma), b_len * math.sin(gamma), 0.0])

    sin_gamma = math.sin(gamma)
    if abs(sin_gamma) < 1e-8:
        raise ValueError("Invalid cell: gamma angle makes the cell singular.")

    c_x = c_len * math.cos(beta)
    c_y = c_len * (math.cos(alpha) - math.cos(beta) * math.cos(gamma)) / sin_gamma
    c_z_sq = c_len * c_len - c_x * c_x - c_y * c_y
    if c_z_sq <= 1e-12 * c_len * c_len:
        raise ValueError("Invalid cell: angles and lengths are inconsistent.")
    c_vec = np.array([c_x, c_y, math.sqrt(max(c_z_sq, 0.0))])
    return np.vstack([a_vec, b_vec, c_vec])


def fractional_to_cartesian(fract: Sequence[float], lattice: np.ndarray) -> np.ndarray:
    return np.asarray(fract, dtype=float) @ lattice


def normalize_repeats(repeats: Sequence[float]) -> Tuple[float, float, float]:
    """Clamp supercell repeats to a sane positive range, allowing decimals."""
    values = tuple(float(value) for value in repeats)
    if len(values) != 3 or not np.isfinite(values).all():
        raise ValueError("Supercell repeats must be three finite values.")
    return tuple(min(50.0, max(0.05, value)) for value in values)


def _repeat_cell_counts(repeat_vals: Sequence[float]) -> Tuple[int, int, int]:
    return tuple(max(1, int(math.ceil(value - 1e-9))) for value in repeat_vals)


def _fractional_axes(repeat_vals: Sequence[float]) -> Tuple[int, ...]:
    """Axes where the repeat count is non-integer and needs atom cropping."""
    return tuple(
        axis
        for axis, value in enumerate(repeat_vals)
        if abs(value - round(value)) > 1e-9
    )


def expand_supercell(
    structure: CifStructure,
    repeats: Sequence[float],
    keep_connected: bool = True,
    tolerance: float = 0.45,
) -> Tuple[List[RenderAtom], List[Tuple[int, int]]]:
    repeat_vals = normalize_repeats(repeats)
    repeat_a, repeat_b, repeat_c = _repeat_cell_counts(repeat_vals)
    if len(structure.atoms) * repeat_a * repeat_b * repeat_c > MAX_RENDER_ATOMS:
        raise ValueError("Supercell exceeds the supported 100,000 atom limit.")
    crop_axes = _fractional_axes(repeat_vals)
    atoms: List[RenderAtom] = []
    base_atoms = (
        unwrap_connected_atoms(structure, tolerance)
        if keep_connected
        else list(structure.atoms)
    )

    for ia in range(repeat_a):
        for ib in range(repeat_b):
            for ic in range(repeat_c):
                offset = np.array([ia, ib, ic], dtype=float)
                cart_offset = offset @ structure.lattice
                for base_index, atom in enumerate(base_atoms):
                    if crop_axes:
                        # Geometric slab on the *drawn* (possibly unwrapped)
                        # position: both bounds so a connected chain does not
                        # protrude past either face of a partial cell.
                        fract = np.asarray(atom.fract, dtype=float) + offset
                        if any(
                            fract[axis] < -1e-6
                            or fract[axis] > repeat_vals[axis] + 1e-6
                            for axis in crop_axes
                        ):
                            continue
                    u_cart_atom = getattr(atom, "u_cart", None)

                    atoms.append(
                        RenderAtom(
                            label=atom.label,
                            element=atom.element,
                            base_index=base_index,
                            image=(ia, ib, ic),
                            position=atom.cart + cart_offset,
                            disorder_group=atom.disorder_group,
                            disorder_assembly=atom.disorder_assembly,
                            u_cart=u_cart_atom,
                            occupancy=getattr(atom, "occupancy", None),
                            species=getattr(atom, "species", None),
                        )
                    )

    return atoms, infer_bonds(atoms, tolerance=tolerance)


def _named_operations(space_group: Optional[str]) -> list:
    """Operations of a space-group name, or none when pymatgen does not know it."""
    if not space_group:
        return []
    try:
        from pymatgen.symmetry.groups import SpaceGroup

        return list(SpaceGroup(space_group).symmetry_ops)
    except Exception as exc:
        logging.debug(
            "SpaceGroup instantiation failed for space group %s: %s", space_group, exc
        )
        return []


def get_space_group_operations(structure: CifStructure) -> list:
    """Symmetry operations of the file, else those of the space-group name."""
    file_ops = getattr(structure, "symmetry_ops", None)
    if file_ops:
        return list(file_ops)
    symops = _named_operations(structure.space_group)
    if not symops:
        try:
            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
            from pymatgen.core import Structure

            species = [atom.element for atom in structure.atoms]
            coords = [atom.fract for atom in structure.atoms]
            pm_struct = Structure(structure.lattice, species, coords)
            sga = SpacegroupAnalyzer(pm_struct)
            symops = sga.get_space_group_operations()
        except Exception as exc:
            logging.debug(
                "SpacegroupAnalyzer get_space_group_operations failed: %s", exc
            )
    return symops


def _infer_periodic_adjacency(structure: CifStructure, tolerance: float = 0.45):
    if len(structure.atoms) > 5_000:
        raise ValueError(
            "Periodic connectivity exceeds the 5,000 site limit; use Packing with Keep connected disabled."
        )
    adjacency = {atom_index: [] for atom_index in range(len(structure.atoms))}
    lattice = structure.lattice

    # Precompute 27 shifts in 3x3x3 grid around the minimum image shift
    grid_shifts = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                grid_shifts.append(np.array([dx, dy, dz], dtype=int))

    for left_index in range(len(structure.atoms)):
        left_atom = structure.atoms[left_index]

        for right_index in range(left_index, len(structure.atoms)):
            right_atom = structure.atoms[right_index]
            cutoff = bond_cutoff(left_atom.element, right_atom.element, tolerance)

            if (
                left_atom.disorder_key is not None
                and right_atom.disorder_key is not None
            ):
                if left_atom.disorder_key != right_atom.disorder_key:
                    continue

            delta_frac = np.asarray(right_atom.fract) - np.asarray(left_atom.fract)

            # Minimum image distance check first to fast-prune far-apart atom pairs
            min_image_delta = delta_frac - np.round(delta_frac)
            mdx = (
                min_image_delta[0] * lattice[0, 0]
                + min_image_delta[1] * lattice[1, 0]
                + min_image_delta[2] * lattice[2, 0]
            )
            mdy = (
                min_image_delta[0] * lattice[0, 1]
                + min_image_delta[1] * lattice[1, 1]
                + min_image_delta[2] * lattice[2, 1]
            )
            mdz = (
                min_image_delta[0] * lattice[0, 2]
                + min_image_delta[1] * lattice[1, 2]
                + min_image_delta[2] * lattice[2, 2]
            )
            min_image_dist = math.sqrt(mdx * mdx + mdy * mdy + mdz * mdz)

            if min_image_dist > cutoff:
                continue

            # Find the minimum image shift as the baseline to support un-normalized coordinates
            base_shift = -np.rint(delta_frac).astype(int)

            # Sweep a 3x3x3 grid around the minimum image to catch multi-path boundary bonds
            for grid_shift in grid_shifts:
                shift = base_shift + grid_shift

                # Skip self-comparison at zero net shift
                if (
                    left_index == right_index
                    and shift[0] == 0
                    and shift[1] == 0
                    and shift[2] == 0
                ):
                    continue

                shifted_delta = delta_frac + shift

                # Fast pure-Python fractional to cartesian & norm computation
                dx = (
                    shifted_delta[0] * lattice[0, 0]
                    + shifted_delta[1] * lattice[1, 0]
                    + shifted_delta[2] * lattice[2, 0]
                )
                dy = (
                    shifted_delta[0] * lattice[0, 1]
                    + shifted_delta[1] * lattice[1, 1]
                    + shifted_delta[2] * lattice[2, 1]
                )
                dz = (
                    shifted_delta[0] * lattice[0, 2]
                    + shifted_delta[1] * lattice[1, 2]
                    + shifted_delta[2] * lattice[2, 2]
                )
                distance = math.sqrt(dx * dx + dy * dy + dz * dz)

                if 0.25 <= distance <= cutoff:
                    adjacency[left_index].append((right_index, shift))
                    if left_index != right_index:
                        adjacency[right_index].append((left_index, -shift))

    return adjacency


def is_polymer_structure(structure: CifStructure, tolerance: float = 0.45) -> bool:
    """
    Return True if the asymmetric unit is part of a periodic polymer or
    framework (i.e., at least one covalent bond in the asymmetric-unit graph
    crosses a unit-cell boundary).

    This is used by the viewer to automatically switch away from
    "Whole Molecule" mode for COFs, MOFs, and other framework materials
    where that mode would produce a distorted or empty rendering.
    """
    core_atoms = (
        structure.asymmetric_atoms
        if structure.asymmetric_atoms is not None
        else structure.atoms
    )
    if not core_atoms:
        return False

    exp_atoms, _ = _expand_to_unit_cell(structure, core_atoms)
    if not exp_atoms:
        return False

    tmp = CifStructure(
        structure.name,
        structure.cell_lengths,
        structure.cell_angles,
        structure.lattice,
        tuple(exp_atoms),
    )
    adj = _infer_periodic_adjacency(tmp, tolerance)
    N = len(exp_atoms)
    visited = [False] * N

    for start in range(N):
        if visited[start]:
            continue
        # BFS with first-path-wins offset assignment
        offsets: Dict[int, np.ndarray] = {start: np.zeros(3, dtype=int)}
        queue = [start]
        visited[start] = True
        while queue:
            curr = queue.pop(0)
            for nb, shift in adj[curr]:
                if nb not in offsets:
                    offsets[nb] = offsets[curr] + shift
                    visited[nb] = True
                    queue.append(nb)
                else:
                    # Ring-closing edge: check whether it wraps around the cell.
                    # If offsets[nb] != offsets[curr] + shift, the component
                    # is topologically periodic (a polymer / framework).
                    if not np.array_equal(offsets[nb], offsets[curr] + shift):
                        return True
    return False


def _expand_to_unit_cell(
    structure: CifStructure,
    core_atoms: Sequence[CifAtom],
    selected_disorder_key: Optional[str] = None,
) -> Tuple[List[CifAtom], List[bool]]:
    symops = get_space_group_operations(structure)
    if not symops:
        from pymatgen.core.operations import SymmOp

        symops = [SymmOp.from_xyz_str("x, y, z")]
    if len(core_atoms) * len(symops) > MAX_RENDER_ATOMS:
        raise ValueError("Symmetry expansion exceeds the supported 100,000 atom limit.")

    exp_atoms: List[CifAtom] = []
    is_asym: List[bool] = []

    for atom in core_atoms:
        # Scoped per source atom: the point is to collapse the symmetry images
        # that coincide when an atom sits on a special position.  Sharing one
        # list across atoms also deleted genuine co-located sites -- a mixed
        # Fe/Co position lost the Co entirely.
        seen_fracs: List[np.ndarray] = []
        if selected_disorder_key is not None and atom.disorder_group is not None:
            if (
                atom.disorder_group != selected_disorder_key
                and atom.disorder_key != selected_disorder_key
            ):
                continue

        for op in symops:
            identity = False
            try:
                identity = np.allclose(op.rotation_matrix, np.eye(3)) and np.allclose(
                    op.translation_vector, np.zeros(3)
                )
            except Exception:
                try:
                    t1 = np.array([0.123, 0.456, 0.789])
                    t2 = np.array([0.321, 0.654, 0.987])
                    t3 = np.array([0.111, 0.222, 0.333])
                    identity = (
                        np.allclose(op.operate(t1), t1)
                        and np.allclose(op.operate(t2), t2)
                        and np.allclose(op.operate(t3), t3)
                    )
                except Exception:
                    pass

            u_cart_site = None
            u0 = getattr(atom, "u_cart", None)
            if u0 is not None and not np.allclose(u0, 0.0):
                try:
                    A = structure.lattice.T
                    R_cart = A @ op.rotation_matrix @ np.linalg.inv(A)
                    u_cart_site = R_cart @ u0 @ R_cart.T
                except Exception:
                    u_cart_site = u0

            frac = op.operate(atom.fract) % 1.0

            dup = False
            lattice = structure.lattice
            for p in seen_fracs:
                df0 = frac[0] - p[0]
                df1 = frac[1] - p[1]
                df2 = frac[2] - p[2]

                df0 -= round(df0)
                df1 -= round(df1)
                df2 -= round(df2)

                dx = df0 * lattice[0, 0] + df1 * lattice[1, 0] + df2 * lattice[2, 0]
                dy = df0 * lattice[0, 1] + df1 * lattice[1, 1] + df2 * lattice[2, 1]
                dz = df0 * lattice[0, 2] + df1 * lattice[1, 2] + df2 * lattice[2, 2]

                if dx * dx + dy * dy + dz * dz < 0.0025:
                    dup = True
                    break

            if dup:
                continue
            seen_fracs.append(frac.copy())

            cart = frac @ structure.lattice
            exp_atoms.append(
                CifAtom(
                    atom.label,
                    atom.element,
                    frac,
                    cart,
                    atom.occupancy,
                    disorder_group=atom.disorder_group,
                    disorder_assembly=atom.disorder_assembly,
                    u_cart=u_cart_site,
                )
            )
            is_asym.append(identity)

    return exp_atoms, is_asym


def grow_molecules(
    structure: CifStructure,
    selected_disorder_key: Optional[str] = None,
    tolerance: float = 0.45,
) -> Tuple[List[RenderAtom], List[Tuple[int, int]]]:
    """
    Grow molecules by applying symmetry operations then unwrapping across
    cell boundaries.

    1. Apply all symops to the asymmetric unit, wrap into [0,1) → unique sites.
    2. Call _infer_periodic_adjacency on those sites (reuses existing logic).
    3. BFS with cumulative offset tracking → each molecule is contiguous and
       never split at a cell boundary.  For frameworks/polymers, BFS follows
       bonds across periodic images so the whole connected component is
       returned with consistent geometry.
    4. Keep BFS components that overlap the [0,1)^3 unit-cell region (i.e.,
       at least one atom has fractional coordinates already wrapped into
       [0,1)).  This replaces the old ``is_asym`` filter which silently
       discarded entire polymer components when none of the symmetry-expanded
       atoms happened to be generated by the exact identity operation.
    """
    core_atoms = (
        structure.asymmetric_atoms
        if structure.asymmetric_atoms is not None
        else structure.atoms
    )
    if not core_atoms:
        return [], []

    exp_atoms, is_asym = _expand_to_unit_cell(
        structure, core_atoms, selected_disorder_key
    )

    if not exp_atoms:
        return [], []

    # --- Step 2: periodic bond graph (reuse existing function) ---
    tmp = CifStructure(
        structure.name,
        structure.cell_lengths,
        structure.cell_angles,
        structure.lattice,
        tuple(exp_atoms),
    )
    adj = _infer_periodic_adjacency(tmp, tolerance)

    # --- Step 3: BFS with offset tracking per molecule (= unwrap_connected_atoms) ---
    N = len(exp_atoms)
    visited = [False] * N
    final_atoms: List[RenderAtom] = []
    final_bonds: List[Tuple[int, int]] = []
    atom_base = 0

    for start in range(N):
        if visited[start]:
            continue
        visited[start] = True
        offsets: Dict[int, np.ndarray] = {start: np.zeros(3, dtype=int)}
        queue = [start]
        mol: List[Tuple[int, np.ndarray]] = []

        while queue:
            curr = queue.pop(0)
            mol.append((curr, offsets[curr]))
            for nb, shift in adj[curr]:
                if nb not in offsets:
                    offsets[nb] = offsets[curr] + shift
                    visited[nb] = True
                    queue.append(nb)

        # --- Step 4: keep molecules overlapping the [0,1)^3 unit-cell box ---
        # (ALGORITHMS.md §2 Step 4: at least one unwrapped atom has offset
        # [0,0,0]. exp_atoms are already wrapped into [0,1), so this keeps
        # every symmetry-generated in-cell component instead of silently
        # dropping those with no identity-op atom, which lost real atoms —
        # e.g. only 1 of 2 sites in P-1 — and whole polymer components.)
        if not any(np.all(off == 0) for _, off in mol):
            continue

        local: Dict[int, int] = {i: li for li, (i, _) in enumerate(mol)}
        for li, (i, off) in enumerate(mol):
            a = exp_atoms[i]
            frac = a.fract + off
            final_atoms.append(
                RenderAtom(
                    label=a.label,
                    element=a.element,
                    base_index=i,
                    image=tuple(int(x) for x in off),
                    position=frac @ structure.lattice,
                    disorder_group=a.disorder_group,
                    disorder_assembly=a.disorder_assembly,
                    is_original_asym=is_asym[i],
                    u_cart=a.u_cart,
                    occupancy=a.occupancy,
                    species=a.species,
                )
            )
        for li, (i, _) in enumerate(mol):
            for nb, shift in adj[i]:
                if nb in local and li < local[nb]:
                    if np.all(offsets[nb] - offsets[i] == shift):
                        final_bonds.append((atom_base + li, atom_base + local[nb]))
        atom_base += len(mol)

    return final_atoms, final_bonds


def unwrap_connected_atoms(
    structure: CifStructure, tolerance: float = 0.45
) -> List[CifAtom]:
    adjacency = _infer_periodic_adjacency(structure, tolerance)
    if not adjacency:
        return list(structure.atoms)

    image_offsets: Dict[int, np.ndarray] = {}
    for start_index in range(len(structure.atoms)):
        if start_index in image_offsets:
            continue
        image_offsets[start_index] = np.zeros(3, dtype=int)
        queue = [start_index]
        while queue:
            current_index = queue.pop(0)
            current_offset = image_offsets[current_index]
            for neighbor_index, neighbor_shift in adjacency[current_index]:
                proposed_offset = current_offset + neighbor_shift
                if neighbor_index not in image_offsets:
                    image_offsets[neighbor_index] = proposed_offset
                    queue.append(neighbor_index)

    unwrapped = []
    for atom_index, atom in enumerate(structure.atoms):
        offset = image_offsets.get(atom_index, np.zeros(3, dtype=int))
        fract = np.asarray(atom.fract, dtype=float) + offset
        cart = fractional_to_cartesian(fract, structure.lattice)
        # Only the position moves: a mixed site must keep its species list, or
        # the export writes the majority element alone.
        unwrapped.append(replace(atom, fract=fract, cart=cart))
    return unwrapped


def supercell_edges(
    lattice: np.ndarray, repeats: Sequence[float]
) -> List[Tuple[np.ndarray, np.ndarray]]:
    repeat = np.asarray(normalize_repeats(repeats), dtype=float)
    scaled = lattice * repeat[:, None]
    corners = [
        np.array([ia, ib, ic], dtype=float) @ scaled
        for ia in (0, 1)
        for ib in (0, 1)
        for ic in (0, 1)
    ]
    edges = []
    index = {
        (ia, ib, ic): idx
        for idx, (ia, ib, ic) in enumerate(
            (ia, ib, ic) for ia in (0, 1) for ib in (0, 1) for ic in (0, 1)
        )
    }
    for ia in (0, 1):
        for ib in (0, 1):
            edges.append((corners[index[(ia, ib, 0)]], corners[index[(ia, ib, 1)]]))
    for ia in (0, 1):
        for ic in (0, 1):
            edges.append((corners[index[(ia, 0, ic)]], corners[index[(ia, 1, ic)]]))
    for ib in (0, 1):
        for ic in (0, 1):
            edges.append((corners[index[(0, ib, ic)]], corners[index[(1, ib, ic)]]))
    return edges


def celleditpy_cell_axis_segments(lattice: np.ndarray):
    origin = np.array([0.0, 0.0, 0.0])
    corners = [
        origin,
        origin + lattice[0],
        origin + lattice[1],
        origin + lattice[2],
        origin + lattice[0] + lattice[1],
        origin + lattice[0] + lattice[2],
        origin + lattice[1] + lattice[2],
        origin + lattice[0] + lattice[1] + lattice[2],
    ]
    axis_lines = [
        (corners[0], corners[1], "red", "a"),
        (corners[0], corners[2], "green", "b"),
        (corners[0], corners[3], "blue", "c"),
    ]
    edge_indices = [
        (1, 4),
        (1, 5),
        (2, 4),
        (2, 6),
        (3, 5),
        (3, 6),
        (4, 7),
        (5, 7),
        (6, 7),
    ]
    edges = [(corners[start], corners[end], "white", "") for start, end in edge_indices]
    return axis_lines + edges


def infer_bonds(
    atoms: Sequence[RenderAtom], tolerance: float = 0.45
) -> List[Tuple[int, int]]:
    if not atoms:
        return []

    try:
        from rdkit import Chem
        from rdkit.Chem import rdDetermineBonds
        from rdkit.Geometry import Point3D

        rw_mol = Chem.RWMol()
        for atom in atoms:
            rw_mol.AddAtom(Chem.Atom(atom.element))

        conformer = Chem.Conformer(len(atoms))
        for idx, atom in enumerate(atoms):
            x, y, z = [float(val) for val in atom.position]
            conformer.SetAtomPosition(idx, Point3D(x, y, z))
        rw_mol.AddConformer(conformer, assignId=True)

        cov_factor = 1.0 + (tolerance / 1.5)
        rdDetermineBonds.DetermineConnectivity(
            rw_mol, covFactor=cov_factor, useVdw=True
        )

        rdkit_bonds = []
        for bond in rw_mol.GetBonds():
            u = bond.GetBeginAtomIdx()
            v = bond.GetEndAtomIdx()
            u, v = sorted((u, v))

            left_atom = atoms[u]
            right_atom = atoms[v]
            if (
                left_atom.disorder_key is not None
                and right_atom.disorder_key is not None
            ):
                if left_atom.disorder_key != right_atom.disorder_key:
                    continue

            rdkit_bonds.append((u, v))

        # Sort the bonds to ensure deterministic order matching manual implementation
        rdkit_bonds.sort()
        return rdkit_bonds
    except Exception as exc:
        logging.debug(
            "RDKit DetermineConnectivity failed, falling back to manual bond detection: %s",
            exc,
        )

    bonds: List[Tuple[int, int]] = []
    # Bin size must cover the longest bond any pair here can form, otherwise
    # a bond spanning two bins is never tested.
    max_cutoff = _max_bond_cutoff((atom.element for atom in atoms), tolerance)

    positions = np.array([atom.position for atom in atoms])
    min_coords = np.min(positions, axis=0) - 1.0

    # Voxel grid partitioning with bin size equal to max_cutoff
    bins = {}
    for idx, pos in enumerate(positions):
        bin_idx = tuple(((pos - min_coords) / max_cutoff).astype(int))
        if bin_idx not in bins:
            bins[bin_idx] = []
        bins[bin_idx].append(idx)

    # 26 neighbor offset directions
    neighbor_offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx, dy, dz) != (0, 0, 0)
    ]

    for bin_idx, left_indices in bins.items():
        n_left = len(left_indices)
        # 1. Check pairs in the same bin
        for i in range(n_left):
            left = left_indices[i]
            left_atom = atoms[left]
            for j in range(i + 1, n_left):
                right = left_indices[j]
                right_atom = atoms[right]
                if (
                    left_atom.disorder_key is not None
                    and right_atom.disorder_key is not None
                ):
                    if left_atom.disorder_key != right_atom.disorder_key:
                        continue
                cutoff = bond_cutoff(left_atom.element, right_atom.element, tolerance)
                dist_sq = np.sum((positions[left] - positions[right]) ** 2)
                if 0.25 * 0.25 <= dist_sq <= cutoff * cutoff:
                    bonds.append((left, right))

        # 2. Check pairs with adjacent bins
        bx, by, bz = bin_idx
        for dx, dy, dz in neighbor_offsets:
            neigh_bin = (bx + dx, by + dy, bz + dz)
            if neigh_bin in bins:
                right_indices = bins[neigh_bin]
                for left in left_indices:
                    left_atom = atoms[left]
                    for right in right_indices:
                        if left >= right:
                            continue
                        right_atom = atoms[right]
                        if (
                            left_atom.disorder_key is not None
                            and right_atom.disorder_key is not None
                        ):
                            if left_atom.disorder_key != right_atom.disorder_key:
                                continue
                        cutoff = bond_cutoff(
                            left_atom.element, right_atom.element, tolerance
                        )
                        dist_sq = np.sum((positions[left] - positions[right]) ** 2)
                        if 0.25 * 0.25 <= dist_sq <= cutoff * cutoff:
                            bonds.append((left, right))

    return bonds


def covalent_radius(element: str) -> float:
    return _COVALENT_RADII.get(normalize_element(element), 0.77)


def bond_cutoff(
    left_element: str, right_element: str, tolerance: float = 0.45
) -> float:
    """Maximum distance at which two elements are treated as bonded.

    Deliberately uncapped: an earlier ``min(2.45, ...)`` ceiling silently
    unbonded every heavy-element solid (Pb-I 3.17 A, Cd-Te 2.81 A, I-I
    2.67 A), so a perovskite drew six bonds in supercell mode and none in
    whole-molecule mode.  This matches the RDKit covFactor rule that
    infer_bonds() already applies to the drawn bonds.
    """
    return covalent_radius(left_element) + covalent_radius(right_element) + tolerance


def _max_bond_cutoff(elements: Iterable[str], tolerance: float = 0.45) -> float:
    """Largest cutoff any pair of the given elements can produce.

    Used as the voxel bin size, which must not be smaller than the longest
    bond or neighbouring-bin pairs get missed.
    """
    radii = [covalent_radius(el) for el in elements]
    if not radii:
        return 2.45 + tolerance
    return 2.0 * max(radii) + tolerance


def normalize_element(value: str) -> str:
    match = re.match(r"([A-Za-z]{1,2})", str(value).strip())
    if not match:
        return "X"
    raw = match.group(1)
    return raw[0].upper() + raw[1:].lower()


def parse_cif_number(value: str) -> float:
    cleaned = str(value).strip().strip("'\"")
    if cleaned in {"?", "."}:
        raise ValueError("Missing numeric CIF value.")
    match = _UNCERTAINTY_RE.match(cleaned)
    result = float(match.group(1) if match else cleaned)
    if not math.isfinite(result):
        raise ValueError("CIF numeric values must be finite.")
    return result


def _read_cif_tokens(text: str):
    lines = list(_logical_lines(text))
    tags: Dict[str, str] = {}
    loops = []
    data_name = ""
    index = 0

    while index < len(lines):
        line = lines[index]
        lower = line.lower()
        if lower.startswith("data_"):
            if _find_atom_loop(loops):
                break
            tags, loops = {}, []
            data_name = line[5:].strip() or data_name
            index += 1
            continue
        if lower == "loop_":
            index += 1
            headers = []
            while index < len(lines) and lines[index].startswith("_"):
                header_tokens = _split_cif_line(lines[index])
                headers.append(_normalize_tag(header_tokens[0]))
                index += 1

            values = []
            while index < len(lines):
                current = lines[index]
                current_lower = current.lower()
                if (
                    current_lower == "loop_"
                    or current.startswith("_")
                    or current_lower.startswith("data_")
                ):
                    break
                values.extend(_split_cif_line(current))
                index += 1

            rows = []
            if headers:
                width = len(headers)
                if len(values) % width:
                    raise ValueError("CIF loop contains an incomplete row.")
                for start in range(0, len(values), width):
                    row_values = values[start : start + width]
                    if len(row_values) == width:
                        rows.append(dict(zip(headers, row_values)))
            loops.append((headers, rows))
            continue
        if line.startswith("_"):
            tokens = _split_cif_line(line)
            if len(tokens) >= 2:
                tags[_normalize_tag(tokens[0])] = tokens[1]
            elif len(tokens) == 1 and index + 1 < len(lines):
                tags[_normalize_tag(tokens[0])] = lines[index + 1]
                index += 1
        index += 1

    return tags, loops, data_name


def _logical_lines(text: str) -> Iterable[str]:
    # Standard CIF semicolon text field: a line starting with ';' in column 1
    # opens a (possibly multi-line) value; another line starting with ';'
    # closes it. The joined text is yielded as its own logical line -- the
    # preceding bare tag line (already yielded) is matched to it by
    # _read_cif_tokens' existing "single-token tag takes the next logical
    # line as its value" fallback, so no tag-prefix reconstruction is needed
    # here (and none is attempted, since re-tokenizing a multi-word value
    # with _split_cif_line would only keep its first word).
    in_text_field = False
    value_lines: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if in_text_field:
            if line.startswith(";"):
                yield "\n".join(value_lines).strip()
                in_text_field = False
                value_lines = []
            else:
                value_lines.append(line)
            continue

        stripped = _strip_comment(line).strip()
        if not stripped:
            continue
        if line.startswith(";"):
            in_text_field = True
            value_lines = [line[1:]] if line[1:].strip() else []
            continue
        yield stripped


def _cif_tokens(line: str) -> Tuple[List[str], int]:
    """Split a CIF line into values; also return where a comment starts.

    In CIF a quote only opens a string at the start of a value and only closes
    it when whitespace (or the end of the line) follows.  An apostrophe inside
    a value is an ordinary character, which is how nucleotide and sugar labels
    such as C1' and O5'' are written; a shell-style lexer read it as an
    unterminated string and rejected the whole file.
    """
    tokens: List[str] = []
    index = 0
    length = len(line)
    while index < length:
        char = line[index]
        if char.isspace():
            index += 1
            continue
        if char == "#":
            return tokens, index
        if char in "'\"":
            end = index + 1
            while end < length:
                if line[end] == char and (end + 1 == length or line[end + 1].isspace()):
                    break
                end += 1
            if end < length:
                tokens.append(line[index + 1 : end])
                index = end + 1
                continue
            # No closing quote: CIF 1.1 treats the rest as a bare value.
        end = index
        while end < length and not line[end].isspace():
            end += 1
        tokens.append(line[index:end])
        index = end
    return tokens, length


def _strip_comment(line: str) -> str:
    return line[: _cif_tokens(line)[1]]


def _split_cif_line(line: str) -> List[str]:
    return _cif_tokens(line)[0]


def _normalize_tag(tag: str) -> str:
    lowered = tag.lower()
    if lowered.startswith("_atom_site_"):
        return "_atom_site." + lowered[len("_atom_site_") :]
    return lowered


def _required_float(tags: Dict[str, str], key: str) -> float:
    try:
        return parse_cif_number(tags[key])
    except KeyError as exc:
        raise ValueError(f"CIF is missing required tag {key}.") from exc


def _find_atom_loop(loops):
    """The loop holding atom coordinates.

    Matching any ``_atom_site.`` header is not enough: the anisotropic
    displacement loop (``_atom_site_aniso_*``) shares the prefix, and a CIF
    that lists it first lost every atom.
    """
    fallback = None
    for headers, rows in loops:
        if any(header in _FRACT_KEYS or header in _CART_KEYS for header in headers):
            return rows
        if fallback is None and any(
            header.startswith("_atom_site.")
            and not header.startswith("_atom_site.aniso")
            for header in headers
        ):
            fallback = rows
    return fallback if fallback is not None else []


def _atoms_from_loop(
    rows,
    lattice: np.ndarray,
    formula: frozenset = frozenset(),
    left_out: Optional[List[str]] = None,
) -> List[CifAtom]:
    """Atoms of the site loop; labels without coordinates go to ``left_out``."""
    atoms = []
    for row in rows:
        label = row.get("_atom_site.label") or row.get("_atom_site.id") or "Atom"
        symbol = row.get("_atom_site.type_symbol") or "?"
        element = (
            _element_from_label(label, formula)
            if _is_missing(symbol)
            else normalize_element(symbol)
        )

        keys = next(
            (keys for keys in (_FRACT_KEYS, _CART_KEYS) if all(k in row for k in keys)),
            None,
        )
        if keys is not None and not _has_coordinates(row[key] for key in keys):
            if left_out is not None:
                left_out.append(label)
            continue

        if all(key in row for key in _FRACT_KEYS):
            fract = np.array(
                [parse_cif_number(row[key]) for key in _FRACT_KEYS], dtype=float
            )
            cart = fractional_to_cartesian(fract, lattice)
        elif all(key in row for key in _CART_KEYS):
            cart = np.array(
                [parse_cif_number(row[key]) for key in _CART_KEYS], dtype=float
            )
            fract = np.linalg.solve(lattice.T, cart)
        else:
            continue

        occupancy = None
        if "_atom_site.occupancy" in row:
            try:
                occupancy = parse_cif_number(row["_atom_site.occupancy"])
            except ValueError:
                occupancy = None

        g = row.get("_atom_site.disorder_group")
        a = row.get("_atom_site.disorder_assembly")

        def _normalize_disorder_string(val) -> Optional[str]:
            if val is None:
                return None
            cleaned = str(val).strip().strip("'\"")
            if cleaned in {".", "?", ""}:
                return None
            return cleaned

        g = _normalize_disorder_string(g)
        a = _normalize_disorder_string(a)

        atoms.append(
            CifAtom(
                label=label,
                element=element,
                fract=fract,
                cart=cart,
                occupancy=occupancy,
                disorder_group=g,
                disorder_assembly=a,
            )
        )
    return atoms


_FRACT_KEYS = (
    "_atom_site.fract_x",
    "_atom_site.fract_y",
    "_atom_site.fract_z",
)
_CART_KEYS = (
    "_atom_site.cartn_x",
    "_atom_site.cartn_y",
    "_atom_site.cartn_z",
)

_HYDROGENS = {"H", "D", "T"}

_COVALENT_RADII = {
    "H": 0.31,
    "He": 0.28,
    "Li": 1.28,
    "Be": 0.96,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "Ne": 0.58,
    "Na": 1.66,
    "Mg": 1.41,
    "Al": 1.21,
    "Si": 1.11,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Ar": 1.06,
    "K": 2.03,
    "Ca": 1.76,
    "Sc": 1.70,
    "Ti": 1.60,
    "V": 1.53,
    "Cr": 1.39,
    "Mn": 1.39,
    "Fe": 1.32,
    "Co": 1.26,
    "Ni": 1.24,
    "Cu": 1.32,
    "Zn": 1.22,
    "Ga": 1.22,
    "Ge": 1.20,
    "As": 1.19,
    "Se": 1.20,
    "Br": 1.20,
    "Kr": 1.16,
    "Rb": 2.20,
    "Sr": 1.95,
    "Y": 1.90,
    "Zr": 1.75,
    "Nb": 1.64,
    "Mo": 1.54,
    "Tc": 1.47,
    "Ru": 1.46,
    "Rh": 1.42,
    "Pd": 1.39,
    "Ag": 1.45,
    "Cd": 1.44,
    "In": 1.42,
    "Sn": 1.39,
    "Sb": 1.39,
    "Te": 1.38,
    "I": 1.39,
    "Xe": 1.40,
    "Cs": 2.44,
    "Ba": 2.15,
    "La": 2.07,
    "Ce": 2.04,
    "Pr": 2.03,
    "Nd": 2.01,
    "Pm": 1.99,
    "Sm": 1.98,
    "Eu": 1.98,
    "Gd": 1.96,
    "Tb": 1.94,
    "Dy": 1.92,
    "Ho": 1.92,
    "Er": 1.89,
    "Tm": 1.90,
    "Yb": 1.87,
    "Lu": 1.87,
    "Hf": 1.75,
    "Ta": 1.70,
    "W": 1.62,
    "Re": 1.51,
    "Os": 1.44,
    "Ir": 1.41,
    "Pt": 1.36,
    "Au": 1.36,
    "Hg": 1.32,
    "Tl": 1.45,
    "Pb": 1.46,
    "Bi": 1.48,
    "Po": 1.40,
    "At": 1.50,
    "Rn": 1.50,
    "Fr": 2.60,
    "Ra": 2.21,
    "Ac": 2.15,
    "Th": 2.06,
    "Pa": 2.00,
    "U": 1.96,
    "Np": 1.90,
    "Pu": 1.87,
    "Am": 1.80,
    "Cm": 1.69,
    # Neutron-diffraction CIFs label deuterium "D"; without this it fell
    # through to the 0.77 default and was sized like carbon.
    "D": 0.31,
}


def _exported_label(label: str) -> str:
    """A site label usable as a bare CIF value; C1' keeps its prime."""
    return re.sub(r"[^a-zA-Z0-9'\"]", "", label).lstrip("'\"")


def write_supercell_cif(
    path: str,
    structure: CifStructure,
    repeats: Tuple[float, float, float],
    keep_connected: bool = True,
    selected_disorder_key: Optional[str] = None,
) -> None:
    """Export the expanded supercell crystal structure as a P1 symmetry CIF file."""
    has_cell = (
        structure.cell_lengths is not None
        and not any(val == 0.0 for val in structure.cell_lengths)
        and structure.lattice is not None
    )

    repeat_vals = normalize_repeats(repeats)
    repeat_a, repeat_b, repeat_c = _repeat_cell_counts(repeat_vals)
    if len(structure.atoms) * repeat_a * repeat_b * repeat_c > MAX_RENDER_ATOMS:
        raise ValueError("Supercell export exceeds the supported 100,000 atom limit.")
    crop_axes = _fractional_axes(repeat_vals)
    base_atoms = (
        unwrap_connected_atoms(structure)
        if (keep_connected and has_cell)
        else list(structure.atoms)
    )
    if len(base_atoms) * repeat_a * repeat_b * repeat_c > MAX_RENDER_ATOMS:
        raise ValueError("Supercell export exceeds the supported 100,000 atom limit.")

    base_atoms = select_disorder_part(base_atoms, selected_disorder_key)

    lines = [
        "data_supercell" if has_cell else "data_molecule",
        "_audit_creation_method 'MoleditPy CIF Viewer Plugin Supercell Export'"
        if has_cell
        else "_audit_creation_method 'MoleditPy CIF Viewer Plugin Export'",
    ]

    if has_cell:
        new_a = structure.cell_lengths[0] * repeat_vals[0]
        new_b = structure.cell_lengths[1] * repeat_vals[1]
        new_c = structure.cell_lengths[2] * repeat_vals[2]
        alpha, beta, gamma = structure.cell_angles

        lines.extend(
            [
                f"_cell_length_a {new_a:.6f}",
                f"_cell_length_b {new_b:.6f}",
                f"_cell_length_c {new_c:.6f}",
                f"_cell_angle_alpha {alpha:.6f}",
                f"_cell_angle_beta {beta:.6f}",
                f"_cell_angle_gamma {gamma:.6f}",
                "_symmetry_space_group_name_H-M 'P 1'",
                "_symmetry_Int_Tables_number 1",
                "",
                "loop_",
                "_symmetry_equiv_pos_as_xyz",
                "'x, y, z'",
                "",
                "loop_",
                "_atom_site_label",
                "_atom_site_type_symbol",
                "_atom_site_fract_x",
                "_atom_site_fract_y",
                "_atom_site_fract_z",
                "_atom_site_occupancy",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "loop_",
                "_atom_site_label",
                "_atom_site_type_symbol",
                "_atom_site_Cartn_x",
                "_atom_site_Cartn_y",
                "_atom_site_Cartn_z",
                "_atom_site_occupancy",
            ]
        )

    used_labels = set()
    next_copy: Dict[str, int] = {}
    for ia in range(repeat_a):
        for ib in range(repeat_b):
            for ic in range(repeat_c):
                offset = np.array([ia, ib, ic], dtype=float)
                for base_index, atom in enumerate(base_atoms):
                    if crop_axes and has_cell:
                        fract = np.asarray(atom.fract, dtype=float) + offset
                        if any(
                            fract[axis] < -1e-6
                            or fract[axis] > repeat_vals[axis] + 1e-6
                            for axis in crop_axes
                        ):
                            continue
                    clean_label = _exported_label(atom.label)
                    occ = atom.occupancy if atom.occupancy is not None else 1.0
                    # A mixed site (Fe0.5Ni0.5) is written as one line per
                    # element at the same position, as the source CIF has it.
                    entries = getattr(atom, "species", None) or ((atom.element, occ),)

                    if has_cell:
                        frac_super = (atom.fract + offset) / np.array(
                            repeat_vals, dtype=float
                        )
                        position = f"{frac_super[0]:.6f} {frac_super[1]:.6f} {frac_super[2]:.6f}"
                    else:
                        x, y, z = (
                            atom.cart if atom.cart is not None else (0.0, 0.0, 0.0)
                        )
                        position = f"{x:.6f} {y:.6f} {z:.6f}"
                    for k, (element, element_occ) in enumerate(entries):
                        suffix = "" if k == 0 else element
                        base_label = f"{clean_label}{suffix}_{ia}_{ib}_{ic}"
                        label = base_label
                        while label in used_labels:
                            copy = next_copy.get(base_label, 1) + 1
                            next_copy[base_label] = copy
                            label = f"{base_label}_{copy}"
                        used_labels.add(label)
                        lines.append(
                            f"{label:<12} {element:<3} {position} {element_occ:.4f}"
                        )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
