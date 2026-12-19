# Changelog

## 2.1.4 — 2026-12-19

- Restructured the plugin entry module; no change in behaviour. The ellipsoid
  meshes were built by two identical 170-line copies (the background worker
  and the in-thread path for small structures); both now call one
  `build_ellipsoid_geometry`. The 665-line `initialize`, with the 529-line
  Thermal Ellipsoids renderer nested inside it, is split into module-level
  functions.

## 2.1.3 — 2026-12-14

- Added `CITATION.cff` naming Hiromichi Yokoyama as the sole author, so the Zenodo record for this release carries correct creator metadata. Metadata only; no functional changes.

