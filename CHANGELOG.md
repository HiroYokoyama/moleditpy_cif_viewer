# Changelog

## 2.1.7 — 2026-12-29

### Fixed

- MoleditPy now knows when a structure has no bond orders, only single bonds from the
  distances: it no longer offers to optimize it with them, and its analysis takes the
  properties from the atoms.

## 2.1.6 — 2026-12-24

### Wrong results

- Powder pattern, "Bragg Peaks" CSV: for hexagonal axes the HKL column listed
  h, k, i instead of h, k, l, so (002) was written as (0,0,0). Export such
  files again; angles, intensities and d-spacings were right.
- An atom on a special position written with three digits (0.333, 0.667) was
  drawn, counted and exported three times in Packing, about 0.01 Å apart. Such
  images are now one atom. Exports, powder patterns and inputs made from the
  panel for these files should be made again.
- Choosing one disorder part removed the atoms it shares with another part
  (SHELX `EXYZ`) from Packing, from its export and from the powder pattern.
  Exports and patterns of a single part should be made again.
- Exporting "Whole Molecule" wrote occupancy 1 for every atom. The occupancies
  of the file are now written, as in the other two views. Exports of disordered
  or mixed structures should be made again.
- In a CIF without `_atom_site_type_symbol`, HO1 was read as holmium, CD1 as
  cadmium and CA1 as calcium. A two-letter element is now used only if
  `_chemical_formula_sum` contains it, when the file gives a formula.
- A site without coordinates given as `. . .` was placed at the origin, and one
  given as `? ? ?` made the reader refuse the file. Such sites are left out, and
  the panel says how many.
- A symmetry operation that cannot be read moved atoms onto a plane or to the
  origin. The list is no longer used in that case; the panel says so, and the
  symmetry comes from the space-group name.
- When pymatgen could not read a file, only the listed atoms were loaded but
  called the complete unit cell. The symmetry is now applied to them, the panel
  says that the built-in reader was used, and a file with a byte order mark no
  longer needs it.

### Changed

- Options for the cell box, the axes and the ellipsoids no longer replace the
  molecule in the main window. If the molecule was changed there, the viewer
  asks before a new view replaces it.
- A structure of the file that cannot be read is named in the panel.
- The powder pattern accepts occupancies that sum to slightly more than 1
  through rounding (up to 1.05) and scales them to 1.
- Deuterium is D in Packing too, as in the other views, and for plugins that
  read the structure from the panel.
- Exported CIFs give every atom its own label, and C1' keeps its prime.
- The wavelength has five decimals, so 1.54184 Å is used as such.
- "Reflns Unique" shows `_reflns_number_total`, not the number of reflections
  used in the refinement.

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

