# Changelog

## 2.1.5 — 2026-12-23

- "Whole Molecule" now applies the symmetry operations listed in the CIF, as
  Packing always did, and uses the space-group name only when the file lists
  none. The name alone went wrong without a message:
  - with a short monoclinic name (`P 21/c`, `P 21/n`, `P 21`, `I 2/a`, ...), a
    molecule on an inversion centre or another symmetry element was shown,
    handed to MoleditPy and exported incomplete, for example as one half;
  - in groups with two origin choices (`I 41/a`, `P 42/n`, `P 4/n`, `F d d d`,
    `P n n n`, `F d -3 m`), symmetry copies could land in wrong places when the
    file uses choice 2, as SHELX does;
  - in files without a name, the operations of a guessed standard setting were
    applied.

  Molecules taken over or exported from "Whole Molecule" for such files should
  be made again. The polymer check uses the same operations, so a framework in
  these groups can now be recognised as one.
- Exporting the Packing view with "Keep molecules connected" on (the default)
  now writes every element of a mixed site with its occupancy. Before, only the
  majority element was written: Fe0.6Ni0.4 became Fe 0.6 and the Ni was gone.
  Exports of alloys, solid solutions and mixed halides made this way should be
  exported again.
- When pymatgen cannot read a file and the built-in reader is used, Whole
  Molecule and the powder pattern also use the operations of the file.

## 2.1.4 — 2026-12-19

- Restructured the plugin entry module; no change in behaviour. The ellipsoid
  meshes were built by two identical 170-line copies (the background worker
  and the in-thread path for small structures); both now call one
  `build_ellipsoid_geometry`. The 665-line `initialize`, with the 529-line
  Thermal Ellipsoids renderer nested inside it, is split into module-level
  functions.

## 2.1.3 — 2026-12-14

- Added `CITATION.cff` naming Hiromichi Yokoyama as the sole author, so the Zenodo record for this release carries correct creator metadata. Metadata only; no functional changes.

