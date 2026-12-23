"""CIF Viewer API, version 1.

Other plugins read the structure the CIF Viewer panel holds through one
attribute on MoleditPy's main window, ``mw.moleditpy_cif_viewer``. They use
``getattr`` and import nothing from this package.

The structure is the panel's ``CifStructure``. These fields are the contract:

``name``                    str
``lattice``                 3x3 array, cell vectors in Angstrom as rows
``cell_lengths``            (a, b, c) in Angstrom
``cell_angles``             (alpha, beta, gamma) in degrees
``atoms``                   sequence; each atom has ``label``, ``element``
                            ("D" for deuterium),
                            ``fract`` (fractional coordinates) and
                            ``occupancy`` (float or None)
``space_group``             Hermann-Mauguin symbol, or None
``is_asymmetric_unit_only`` True when ``atoms`` is only the asymmetric unit

Other fields of ``CifStructure`` may change in any release.

The structure is the panel's own object: read it, do not modify it. A new
document (File > New, or the host opening another file) unloads the CIF, after
which ``structure()`` and ``path()`` return None (from CIF Viewer 2.1.1).
"""

from __future__ import annotations

API_VERSION = 1
API_ATTR = "moleditpy_cif_viewer"


class CifViewerApi:
    """``mw.moleditpy_cif_viewer``: ``api_version``, ``structure()``, ``path()``."""

    api_version = API_VERSION

    def __init__(self, context, window_id):
        self._context = context
        self._window_id = window_id

    def _widget(self):
        if self._context is None:
            return None
        dock = self._context.get_window(self._window_id)
        if dock is None:
            return None
        try:
            return dock.widget()
        except RuntimeError:  # the dock's C++ object is already deleted
            return None

    def structure(self):
        """The structure loaded in the panel, or None when nothing is loaded."""
        return getattr(self._widget(), "structure", None)

    def path(self):
        """Absolute path of the loaded CIF file, or None."""
        if self.structure() is None:
            return None
        return getattr(self._widget(), "current_path", None) or None

    def _detach(self) -> None:
        self._context = None


def install(main_window, context, window_id) -> CifViewerApi | None:
    """Publish the API on the main window, replacing a previous load's."""
    if main_window is None:
        return None
    previous = getattr(main_window, API_ATTR, None)
    if isinstance(previous, CifViewerApi) or hasattr(previous, "_detach"):
        previous._detach()
    api = CifViewerApi(context, window_id)
    setattr(main_window, API_ATTR, api)
    return api
