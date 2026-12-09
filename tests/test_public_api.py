"""The public CIF Viewer API other plugins use: mw.moleditpy_cif_viewer."""

import types

from cif_viewer import initialize
from cif_viewer.api import API_ATTR, CifViewerApi, install
from tests.test_init_coverage import _install_fake_viewer_module
from tests.test_plugin_integration import StubContext, _install_fake_qt


class _Dock:
    def __init__(self, widget):
        self._widget = widget

    def widget(self):
        return self._widget


def _context_with_panel(structure, path="C:/data/a.cif"):
    context = StubContext()
    widget = types.SimpleNamespace(structure=structure, current_path=path)
    context.register_window("cif_viewer_panel", _Dock(widget))
    return context


def test_initialize_publishes_version_1(monkeypatch):
    _install_fake_qt(monkeypatch)
    _install_fake_viewer_module(monkeypatch)
    context = StubContext()
    initialize(context)
    api = getattr(context.main_window, API_ATTR)
    assert api.api_version == 1
    assert api.structure() is None
    assert api.path() is None


def test_structure_and_path_of_the_loaded_file():
    structure = object()
    context = _context_with_panel(structure)
    api = install(context.main_window, context, "cif_viewer_panel")
    assert api.structure() is structure
    assert api.path() == "C:/data/a.cif"


def test_no_structure_means_no_path():
    context = _context_with_panel(None)
    api = install(context.main_window, context, "cif_viewer_panel")
    assert api.structure() is None
    assert api.path() is None


def test_a_deleted_dock_reads_as_nothing_loaded():
    class DeadDock:
        def widget(self):
            raise RuntimeError("Internal C++ object already deleted")

    context = StubContext()
    context.register_window("cif_viewer_panel", DeadDock())
    api = install(context.main_window, context, "cif_viewer_panel")
    assert api.structure() is None


def test_reinstalling_replaces_and_disables_the_old_object():
    context = _context_with_panel(object())
    old = install(context.main_window, context, "cif_viewer_panel")
    new = install(context.main_window, context, "cif_viewer_panel")
    assert getattr(context.main_window, API_ATTR) is new
    assert old.structure() is None
    assert isinstance(new, CifViewerApi)


def test_no_main_window_installs_nothing():
    assert install(None, StubContext(), "cif_viewer_panel") is None
