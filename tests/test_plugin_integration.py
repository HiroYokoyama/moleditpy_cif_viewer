import sys
import types

from cif_viewer import initialize
from tests.test_parser import NACL_CIF


class StubContext:
    def __init__(self):
        self.menu_actions = []
        self.file_openers = []
        self.drop_handlers = []
        self.reset_handlers = []
        self.windows = {}
        self.main_window = StubMainWindow()
        self.styles = {}
        self._plotter = None

    @property
    def plotter(self):
        return self._plotter

    @plotter.setter
    def plotter(self, value):
        self._plotter = value

    def get_main_window(self):
        return self.main_window

    def add_menu_action(self, path, callback, text=None, icon=None, shortcut=None):
        self.menu_actions.append((path, callback, text, icon, shortcut))

    def register_file_opener(self, extension, callback, priority=0):
        self.file_openers.append((extension, callback, priority))

    def register_drop_handler(self, callback, priority=0):
        self.drop_handlers.append((callback, priority))

    def register_document_reset_handler(self, callback):
        self.reset_handlers.append(callback)

    def get_window(self, window_id):
        return self.windows.get(window_id)

    def register_window(self, window_id, window):
        self.windows[window_id] = window

    def register_3d_style(self, name, callback):
        self.styles[name] = callback

    def show_status_message(self, msg, duration=0):
        pass

    def mark_project_modified(self):
        pass

    def reset_3d_camera(self):
        pass


def test_initialize_registers_visualization_entry_points():
    context = StubContext()

    initialize(context)

    assert context.menu_actions[0][0] == "View/CIF Viewer Panel"
    assert context.file_openers[0][0] == ".cif"
    assert context.file_openers[0][2] == 20
    assert context.drop_handlers[0][1] == 20
    assert len(context.reset_handlers) == 1


def test_drop_handler_only_claims_cif_files(monkeypatch):
    context = StubContext()

    initialize(context)
    callback = context.drop_handlers[0][0]

    action = context.menu_actions[0][1]
    assert callable(action)

    _install_fake_qt(monkeypatch)
    fake_viewer = types.ModuleType("cif_viewer.viewer")
    fake_viewer.CifViewerWidget = _FakeViewerWidget
    monkeypatch.setitem(sys.modules, "cif_viewer.viewer", fake_viewer)
    _FakeViewerWidget.loaded.clear()

    assert callback("sample.txt") is False
    assert callback("sample.cif") is True
    assert _FakeViewerWidget.loaded == ["sample.cif"]
    assert "cif_viewer_panel" in context.windows
    assert context.main_window.docks[0][0] == 2


class StubMainWindow:
    def __init__(self):
        self.docks = []

    def addDockWidget(self, area, dock):
        self.docks.append((area, dock))


class _FakeViewerWidget:
    loaded = []

    def __init__(self, dock, context):
        self.cleared = False

    def load_cif(self, path):
        self.loaded.append(path)

    def clear_view(self):
        self.cleared = True


class FakeSignal:
    def __init__(self):
        self._callbacks = []

    def connect(self, callback):
        self._callbacks.append(callback)

    def emit(self, *args, **kwargs):
        for cb in self._callbacks:
            cb(*args, **kwargs)


class _FakeDockWidget:
    def __init__(self, title, parent):
        self.title = title
        self.parent = parent
        self._widget = None
        self.shown = False
        self.raised = False
        self.visibilityChanged = FakeSignal()

    def setAllowedAreas(self, areas):
        self.allowed_areas = areas

    def setWidget(self, widget):
        self._widget = widget

    def widget(self):
        return self._widget

    def show(self):
        self.shown = True
        self.visibilityChanged.emit(True)

    def hide(self):
        self.shown = False
        self.visibilityChanged.emit(False)

    def raise_(self):
        self.raised = True

    def isVisible(self):
        return self.shown


def _install_fake_qt(monkeypatch):
    # Keep these synchronous unit doubles separate from native Qt regression tests.
    import cif_viewer

    def connect_double(signal, callback, owner=None, signature=(), cleanup=()):
        signal.connect(callback)
        return callback

    monkeypatch.setattr(cif_viewer, "connect_queued", connect_double)

    qtcore = types.ModuleType("PySide6.QtCore")
    qtwidgets = types.ModuleType("PySide6.QtWidgets")
    qtgui = types.ModuleType("PySide6.QtGui")
    pyside6 = types.ModuleType("PySide6")

    class DockWidgetArea:
        LeftDockWidgetArea = 1
        RightDockWidgetArea = 2

    class Qt:
        pass

    Qt.DockWidgetArea = DockWidgetArea

    class FakeQColor:
        def __init__(self, *args):
            pass

        def redF(self):
            return 0.5

        def greenF(self):
            return 0.5

        def blueF(self):
            return 0.5

    class FakeQTimer:
        @staticmethod
        def singleShot(ms, cb):
            cb()

    qtcore.Qt = Qt
    qtcore.QTimer = FakeQTimer
    qtwidgets.QDockWidget = _FakeDockWidget
    qtgui.QColor = FakeQColor

    class FakeQFont:
        class Weight:
            Bold = 75

        def __init__(self, *args):
            pass

    qtgui.QFont = FakeQFont

    monkeypatch.setitem(sys.modules, "PySide6", pyside6)
    monkeypatch.setitem(sys.modules, "PySide6.QtCore", qtcore)
    monkeypatch.setitem(sys.modules, "PySide6.QtWidgets", qtwidgets)
    monkeypatch.setitem(sys.modules, "PySide6.QtGui", qtgui)


def test_draw_ellipsoid_model(monkeypatch):
    _install_fake_qt(monkeypatch)
    import numpy as np
    from rdkit import Chem
    from cif_viewer import initialize

    # 1. Setup a stub context & register style
    context = StubContext()
    initialize(context)
    assert "Thermal Ellipsoids" in context.styles
    draw_callback = context.styles["Thermal Ellipsoids"]

    # Mock elements / widgets
    class MockAtom:
        def __init__(self, label, element, base_index):
            self.label = label
            self.element = element
            self.base_index = base_index
            self.image = (0, 0, 0)
            self.position = np.array([0.0, 0.0, 0.0])

    class MockStructure:
        def __init__(self):
            # Atom 0: Has ADP data
            # Atom 1: Hydrogen, lacks ADP data (cov is all zeros)
            # Atom 2: Carbon, lacks ADP data
            self.u_cart = np.array(
                [
                    [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],  # ADP data
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],  # No ADP
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],  # No ADP
                ]
            )
            self.lattice = np.eye(3)

    class MockDoubleSpinBox:
        def value(self):
            return 50.0

    class MockCheckBox:
        def __init__(self, checked):
            self._checked = checked

        def isChecked(self):
            return self._checked

    class MockWidget:
        def __init__(self):
            self.structure = MockStructure()
            self.probability_spin = MockDoubleSpinBox()
            self.h_scale_spin = MockDoubleSpinBox()
            self.show_ellipsoid_rings = MockCheckBox(True)

            class MockColorButton:
                def property(self, name):
                    if name == "color_hex":
                        return "#ff00ff"
                    return None

            self.color_ellipsoid_rings = MockColorButton()

            class MockSpinBox:
                def value(self):
                    return 5

            self.ellipsoid_ring_width = MockSpinBox()
            self.last_rendered_atoms = [
                MockAtom("O1", "O", 0),
                MockAtom("H1", "H", 1),
                MockAtom("C1", "C", 2),
            ]

    # Setup MainWindow mock
    class MockSettings:
        def get(self, key, default=None):
            if key == "ball_stick_atom_scale":
                return 1.2
            if key == "ball_stick_resolution":
                return 16
            return default

    class MockInitManager:
        def __init__(self):
            self.settings = MockSettings()

    class MockPlotter:
        def __init__(self):
            self.cleared = False
            self.background = None
            self.lights = []
            self.meshes = []
            self.lines = []
            self.rendered = False

        def clear(self):
            self.cleared = True

        def set_background(self, color):
            self.background = color

        def add_light(self, light):
            self.lights.append(light)

        def add_mesh(self, mesh, *args, **kwargs):
            self.meshes.append((mesh, kwargs))

            # Mock return value (Actor)
            class MockActor:
                def GetProperty(self):
                    class MockProp:
                        def SetEdgeOpacity(self, o):
                            pass

                    return MockProp()

            return MockActor()

        def add_lines(self, points, *args, **kwargs):
            self.lines.append((points, kwargs))

        def render(self):
            self.rendered = True

    class MockView3DManager:
        def __init__(self):
            self.apply_3d_settings_called = False
            self.apply_3d_settings_redraw = None

        def apply_3d_settings(self, redraw=True):
            self.apply_3d_settings_called = True
            self.apply_3d_settings_redraw = redraw

    mw = StubMainWindow()
    mw.plotter = MockPlotter()
    mw.init_manager = MockInitManager()
    mw.view_3d_manager = MockView3DManager()

    widget = MockWidget()
    context.register_window("cif_viewer_panel", _FakeDockWidget("CIF Viewer", None))
    context.get_window("cif_viewer_panel").setWidget(widget)

    # Setup RDKit Molecule with exactly 3 atoms
    editable_mol = Chem.EditableMol(Chem.Mol())
    editable_mol.AddAtom(Chem.Atom(8))  # Oxygen (index 0)
    editable_mol.AddAtom(Chem.Atom(1))  # Hydrogen (index 1)
    editable_mol.AddAtom(Chem.Atom(6))  # Carbon (index 2)
    mol = editable_mol.GetMol()

    # Add coordinates conformer
    conformer = Chem.Conformer(3)
    conformer.SetAtomPosition(0, (0.0, 0.0, 0.0))
    conformer.SetAtomPosition(1, (1.0, 0.0, 0.0))
    conformer.SetAtomPosition(2, (0.0, 1.0, 0.0))
    mol.AddConformer(conformer)
    mol.SetProp("_from_cif_viewer", "1")

    # Call the style handler
    draw_callback(mw, mol)

    # Verify rendering results
    assert mw.plotter.cleared
    # We should have meshes added
    assert len(mw.plotter.meshes) > 0

    # Verify apply_3d_settings was called on view_3d_manager to draw axis widget last
    assert mw.view_3d_manager.apply_3d_settings_called
    assert mw.view_3d_manager.apply_3d_settings_redraw is False

    # Let's inspect the opacity and properties of the added meshes
    ellipsoid_mesh = None
    h_mesh = None
    c_mesh = None
    rings_mesh = None
    for mesh, kwargs in mw.plotter.meshes:
        if kwargs.get("name") == "cif_viewer_ellipsoids":
            ellipsoid_mesh = (mesh, kwargs)
        elif kwargs.get("name") == "cif_viewer_ellipsoid_rings":
            rings_mesh = (mesh, kwargs)
        elif kwargs.get("name") == "cif_viewer_h_atoms":
            h_mesh = (mesh, kwargs)
        elif kwargs.get("name") == "cif_viewer_fallback_atoms":
            c_mesh = (mesh, kwargs)

    assert ellipsoid_mesh is not None
    assert ellipsoid_mesh[1]["opacity"] == 1.0

    assert rings_mesh is not None
    assert rings_mesh[1]["color"] == "#ff00ff"
    assert rings_mesh[1]["line_width"] == 5

    assert h_mesh is not None
    assert h_mesh[1]["opacity"] == 1.0

    assert c_mesh is not None
    assert c_mesh[1]["opacity"] == 1.0


def test_menu_action_toggles_dock_widget(monkeypatch):
    _install_fake_qt(monkeypatch)

    # Mock viewer widget class
    fake_viewer = types.ModuleType("cif_viewer.viewer")
    fake_viewer.CifViewerWidget = _FakeViewerWidget
    monkeypatch.setitem(sys.modules, "cif_viewer.viewer", fake_viewer)

    context = StubContext()
    initialize(context)

    action = context.menu_actions[0][1]  # open_from_menu / show_panel
    assert callable(action)

    # First click: Dock doesn't exist, should create it, show it and register it.
    action()
    assert "cif_viewer_panel" in context.windows
    dock = context.windows["cif_viewer_panel"]
    assert dock.shown is True
    assert dock.raised is True

    # Setup visibility controls on fake dock
    dock._visible = True
    dock.isVisible = lambda: dock._visible

    def hide():
        dock._visible = False

    def show():
        dock._visible = True

    dock.hide = hide
    dock.show = show

    # Second click: Dock exists and is visible -> should hide it
    action()
    assert dock._visible is False

    # Third click: Dock exists and is hidden -> should show it
    action()
    assert dock._visible is True


def test_draw_molecule_3d_hook_and_overlays(monkeypatch):
    _install_fake_qt(monkeypatch)

    # Setup mock viewer widget that registers when render_overlays_only is called
    class MockViewerWidget:
        def __init__(self, dock, context):
            self.dock = dock
            self.context = context
            self.structure = "dummy_structure"
            self.overlays_rendered = False
            self.cleared = False

        def render_overlays_only(self):
            self.overlays_rendered = True

        def clear_view(self):
            self.cleared = True

    fake_viewer = types.ModuleType("cif_viewer.viewer")
    fake_viewer.CifViewerWidget = MockViewerWidget
    monkeypatch.setitem(sys.modules, "cif_viewer.viewer", fake_viewer)

    context = StubContext()

    # Add view_3d_manager to the StubMainWindow
    class FakeView3DManager:
        def __init__(self):
            self.drawn_molecule = None

        def draw_molecule_3d(self, mol):
            self.drawn_molecule = mol

    vm = FakeView3DManager()
    context.main_window.view_3d_manager = vm

    # Initialize the plugin
    initialize(context)

    # Open the panel
    show_panel_action = context.menu_actions[0][1]
    show_panel_action()

    # Verify the hook is installed on view_3d_manager.draw_molecule_3d
    assert vm._cif_viewer_hooked is True
    assert vm.draw_molecule_3d != FakeView3DManager.draw_molecule_3d

    # Get the dock and mock its visibility to True
    dock = context.get_window("cif_viewer_panel")
    dock._visible = True
    dock.isVisible = lambda: dock._visible

    class MockMolecule:
        def HasProp(self, name):
            return name == "_from_cif_viewer"

    mol = MockMolecule()

    # Call the hooked draw_molecule_3d with a valid CIF molecule
    vm.draw_molecule_3d(mol)

    # Verify that the original draw was called
    assert vm.drawn_molecule == mol

    # Verify that render_overlays_only was triggered
    widget = dock.widget()
    assert widget.overlays_rendered is True
    assert widget.cleared is False

    # Call the hooked draw_molecule_3d with a non-CIF molecule (e.g. a string)
    vm.draw_molecule_3d("not_cif_mol")

    # Verify that clear_view was called
    assert widget.cleared is True


def test_draw_molecule_3d_hook_visibility_toggling(monkeypatch):
    _install_fake_qt(monkeypatch)

    class MockViewerWidget:
        def __init__(self, dock, context):
            self.dock = dock
            self.context = context
            self.structure = "dummy_structure"

    fake_viewer = types.ModuleType("cif_viewer.viewer")
    fake_viewer.CifViewerWidget = MockViewerWidget
    monkeypatch.setitem(sys.modules, "cif_viewer.viewer", fake_viewer)

    context = StubContext()

    class FakeView3DManager:
        def __init__(self):
            self.drawn_molecule = None

        def draw_molecule_3d(self, mol):
            self.drawn_molecule = mol

    vm = FakeView3DManager()
    context.main_window.view_3d_manager = vm

    initialize(context)

    # Hook shouldn't be active initially
    assert getattr(vm, "_cif_viewer_hooked", False) is False

    # Open panel (shows dock)
    show_panel_action = context.menu_actions[0][1]
    show_panel_action()

    # Hook should now be active
    assert vm._cif_viewer_hooked is True
    assert vm.draw_molecule_3d != FakeView3DManager.draw_molecule_3d

    # Hide the dock panel
    dock = context.get_window("cif_viewer_panel")
    dock.hide()

    # Hook should be reverted
    assert vm._cif_viewer_hooked is False
    assert vm.draw_molecule_3d == vm._orig_draw_molecule_3d

    # Show the dock panel again
    dock.show()

    # Hook should be active again
    assert vm._cif_viewer_hooked is True
    assert vm.draw_molecule_3d != vm._orig_draw_molecule_3d


def test_cif_viewer_widget_initialization(qtbot):
    from cif_viewer.viewer import CifViewerWidget

    context = StubContext()
    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)

    assert widget.structure is None
    assert widget.repeat_a.value() == 1
    assert widget.show_bonds.isChecked() is True
    assert widget.determine_bond_order.isChecked() is False
    assert widget._get_current_view_mode() == "Whole Molecule"
    assert widget.show_cell.isEnabled() is False
    assert widget.show_axes.isEnabled() is False


def test_cif_viewer_widget_load_cif(qtbot, tmp_path):
    from cif_viewer.viewer import CifViewerWidget

    cif_file = tmp_path / "test.cif"
    cif_file.write_text(NACL_CIF, encoding="utf-8")

    context = StubContext()
    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)

    # Set repetitions to non-1 values
    widget.repeat_a.setValue(3)
    widget.repeat_b.setValue(2)
    widget.repeat_c.setValue(4)

    widget.load_cif(str(cif_file))

    assert widget.structure is not None
    assert widget.structure.name == "NaCl"
    assert widget.file_label.text() == "test.cif"
    assert len(widget.all_structures) == 1

    # Verify that repetitions were reset to 1
    assert widget.repeat_a.value() == 1
    assert widget.repeat_b.value() == 1
    assert widget.repeat_c.value() == 1


def test_cif_viewer_widget_settings_and_ui_actions(qtbot, tmp_path, monkeypatch):
    from cif_viewer.viewer import CifViewerWidget

    context = StubContext()
    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)

    # Test setting path redirection using monkeypatch
    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(widget, "_settings_path", lambda: str(settings_file))

    # Modify some UI elements
    widget.show_bonds.setChecked(False)
    widget.show_hydrogens.setChecked(False)
    widget.keep_connected.setChecked(False)
    widget.fix_h_size.setChecked(False)
    widget.probability_spin.setValue(45.0)
    widget.h_scale_spin.setValue(25.0)
    widget.ellipsoid_ring_width.setValue(4)
    widget._set_button_color(widget.color_ellipsoid_rings, "#123456")

    widget.save_settings()
    assert settings_file.exists()

    # Reset widget state with signals blocked so we don't trigger toggled signals and overwrite settings
    widget.show_bonds.blockSignals(True)
    widget.show_bonds.setChecked(True)
    widget.show_bonds.blockSignals(False)

    widget.load_settings()
    assert widget.show_bonds.isChecked() is False
    assert widget.show_hydrogens.isChecked() is False
    assert widget.keep_connected.isChecked() is False
    assert widget.fix_h_size.isChecked() is False
    assert widget.probability_spin.value() == 45.0
    assert widget.h_scale_spin.value() == 25.0
    assert widget.ellipsoid_ring_width.value() == 4
    assert widget.color_ellipsoid_rings.property("color_hex") == "#123456"


def test_cif_viewer_widget_reset_to_defaults(qtbot, tmp_path, monkeypatch):
    from cif_viewer.viewer import CifViewerWidget

    context = StubContext()
    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)

    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(widget, "_settings_path", lambda: str(settings_file))

    # Modify UI values away from defaults
    widget.show_bonds.setChecked(False)
    widget.determine_bond_order.setChecked(True)
    widget.show_hydrogens.setChecked(False)
    widget.keep_connected.setChecked(False)
    widget.show_cell.setChecked(False)
    widget.show_axes.setChecked(False)
    widget.show_ellipsoid_rings.setChecked(False)
    widget.fix_h_size.setChecked(False)
    widget.probability_spin.setValue(45.0)
    widget.h_scale_spin.setValue(25.0)
    widget.axis_width.setValue(8)
    widget.axis_font_size.setValue(15)
    widget.ellipsoid_ring_width.setValue(5)
    widget._set_button_color(widget.color_ellipsoid_rings, "#ffffff")

    # Trigger reset to defaults
    widget.reset_to_defaults()

    # Verify values are restored to defaults
    assert widget.show_bonds.isChecked() is True
    assert widget.determine_bond_order.isChecked() is False
    assert widget.show_hydrogens.isChecked() is True
    assert widget.keep_connected.isChecked() is True
    assert widget.show_cell.isChecked() is True
    assert widget.show_axes.isChecked() is True
    assert widget.show_ellipsoid_rings.isChecked() is True
    assert widget.fix_h_size.isChecked() is True
    assert widget.show_cell.isEnabled() is False
    assert widget.show_axes.isEnabled() is False
    assert widget.probability_spin.value() == 50.0
    assert widget.h_scale_spin.value() == 20.0
    assert widget.axis_width.value() == 5
    assert widget.axis_font.currentText() == "arial"
    assert widget.axis_font_size.value() == 20
    assert widget.color_axis_a.property("color_hex") == "#ff0000"
    assert widget.color_ellipsoid_rings.property("color_hex") == "#000000"
    assert widget.ellipsoid_ring_width.value() == 2
    assert widget.max_atoms_spin.value() == 300

    # Check that settings file was updated with default values too
    assert settings_file.exists()
    import json

    with open(settings_file, "r") as f:
        data = json.load(f)
    assert data["show_bonds"] is True
    assert data["determine_bond_order"] is False
    assert data["max_atoms_for_bond_order"] == 300
    assert data["show_hydrogens"] is True
    assert data["fix_h_size"] is True
    assert data["probability"] == 50.0
    assert data["color_axis_a"] == "#ff0000"
    assert data["color_ellipsoid_rings"] == "#000000"
    assert data["ellipsoid_ring_width"] == 2


def test_cif_viewer_widget_reset_supercell(qtbot):
    from cif_viewer.viewer import CifViewerWidget

    widget = CifViewerWidget()
    qtbot.addWidget(widget)

    widget.repeat_a.setValue(3)
    widget.repeat_b.setValue(2)
    widget.reset_supercell()
    assert widget.repeat_a.value() == 1
    assert widget.repeat_b.value() == 1

    widget.set_supercell_preset(2)
    assert widget.repeat_a.value() == 2
    assert widget.repeat_b.value() == 2
    assert widget.repeat_c.value() == 2

    widget.set_supercell_preset(3)
    assert widget.repeat_a.value() == 3
    assert widget.repeat_b.value() == 3
    assert widget.repeat_c.value() == 3


def test_cif_viewer_cell_overlay_scales_with_repeats(qtbot):
    import numpy as np
    from cif_viewer.viewer import CifViewerWidget
    from cif_viewer.parser import parse_cif

    widget = CifViewerWidget()
    qtbot.addWidget(widget)
    widget.structure = parse_cif(
        """
data_cubic
_cell_length_a 10
_cell_length_b 10
_cell_length_c 10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0 0 0
"""
    )

    class FakePlotter:
        def __init__(self):
            self.lines = []

        def add_lines(self, points, **kwargs):
            self.lines.append(np.asarray(points))

        def add_point_labels(self, *args, **kwargs):
            pass

    # Default: box always outlines the 1x1x1 unit cell regardless of repeats
    plotter = FakePlotter()
    widget._draw_cell_overlay(plotter, (1.5, 1, 2))
    all_points = np.vstack(plotter.lines)
    np.testing.assert_allclose(all_points.max(axis=0), [10.0, 10.0, 10.0])

    # Opt-in setting scales the box to the decimal supercell
    widget.scale_cell_box.blockSignals(True)
    widget.scale_cell_box.setChecked(True)
    widget.scale_cell_box.blockSignals(False)
    plotter = FakePlotter()
    widget._draw_cell_overlay(plotter, (1.5, 1, 2))
    all_points = np.vstack(plotter.lines)
    np.testing.assert_allclose(all_points.max(axis=0), [15.0, 10.0, 20.0])


def test_cif_viewer_widget_switch_to_ellipsoids(qtbot):
    from cif_viewer.viewer import CifViewerWidget

    context = StubContext()

    class FakeView3DManager:
        def __init__(self):
            self.style = None

        def set_3d_style(self, style):
            self.style = style

    class MockAction:
        def __init__(self, text):
            self._text = text
            self._checked = False

        def text(self):
            return self._text

        def setChecked(self, checked):
            self._checked = checked

        def isChecked(self):
            return self._checked

    class MockMenu:
        def __init__(self, actions):
            self._actions = actions

        def actions(self):
            return self._actions

    class MockStyleButton:
        def __init__(self, menu):
            self._menu = menu

        def menu(self):
            return self._menu

    class MockInitManager:
        def __init__(self, style_button):
            self.style_button = style_button

    action_other = MockAction("Ball and Stick")
    action_ellip = MockAction("Thermal Ellipsoids")
    menu = MockMenu([action_other, action_ellip])
    style_button = MockStyleButton(menu)
    init_manager = MockInitManager(style_button)

    context.main_window.init_manager = init_manager
    context.main_window.view_3d_manager = FakeView3DManager()

    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)

    widget._switch_to_ellipsoids()
    assert context.main_window.view_3d_manager.style == "Thermal Ellipsoids"
    assert action_ellip.isChecked() is True
    assert action_other.isChecked() is False


def test_handle_reset(monkeypatch):
    _install_fake_qt(monkeypatch)
    context = StubContext()
    initialize(context)

    reset_callback = context.reset_handlers[0]

    class FakeWidget:
        def __init__(self):
            self.unloaded = False

        def unload(self):
            self.unloaded = True

    dock = _FakeDockWidget("CIF Viewer", None)
    widget = FakeWidget()
    dock.setWidget(widget)
    context.register_window("cif_viewer_panel", dock)

    reset_callback()
    assert widget.unloaded is True


def test_cif_viewer_widget_clear_view(qtbot):
    from cif_viewer.viewer import CifViewerWidget

    context = StubContext()

    class FakePlotter:
        def __init__(self):
            self.removed = []
            self.rendered = False

        def remove_actor(self, name):
            self.removed.append(name)

        def render(self):
            self.rendered = True

    context.plotter = FakePlotter()
    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)

    widget.overlay_actor_names = ["actor1", "actor2"]
    widget.clear_view()

    assert context.plotter.removed == ["actor1", "actor2"]
    assert len(widget.overlay_actor_names) == 0
    assert context.plotter.rendered is True


def test_cif_viewer_widget_show_hydrogens_filter(qtbot, tmp_path):
    from cif_viewer.viewer import CifViewerWidget

    cif_file = tmp_path / "test_h.cif"
    # A simple CIF containing H and C
    h_cif = """data_H_test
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
H1 H 0.1 0.1 0.1
"""
    cif_file.write_text(h_cif, encoding="utf-8")

    context = StubContext()

    class FakePlotter:
        def __init__(self):
            self.cleared = False

        def clear(self):
            self.cleared = True

        def add_lines(self, *args, **kwargs):
            pass

        def add_point_labels(self, *args, **kwargs):
            pass

        def render(self):
            pass

        def reset_camera(self):
            pass

    context.plotter = FakePlotter()

    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)
    widget.load_cif(str(cif_file))
    widget.radio_asym.setChecked(True)

    # Run _render_now with show_hydrogens = True (default)
    widget.show_hydrogens.setChecked(True)
    widget._render_now()
    assert len(widget.last_rendered_atoms) == 2

    # Run _render_now with show_hydrogens = False
    widget.show_hydrogens.setChecked(False)
    widget._render_now()
    assert len(widget.last_rendered_atoms) == 1
    assert widget.last_rendered_atoms[0].element == "C"


def test_draw_ellipsoid_model_fix_h_size(monkeypatch):
    _install_fake_qt(monkeypatch)
    import numpy as np
    from rdkit import Chem
    from cif_viewer import initialize

    context = StubContext()
    initialize(context)
    draw_callback = context.styles["Thermal Ellipsoids"]

    class MockAtom:
        def __init__(self, label, element, base_index):
            self.label = label
            self.element = element
            self.base_index = base_index
            self.image = (0, 0, 0)
            self.position = np.array([0.0, 0.0, 0.0])

    class MockStructure:
        def __init__(self):
            # Both Carbon (0) and Hydrogen (1) have ADP covariance matrices
            self.u_cart = np.array(
                [
                    [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],  # C0 ADP
                    [[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]],  # H1 ADP
                ]
            )
            self.lattice = np.eye(3)

    class MockDoubleSpinBox:
        def value(self):
            return 50.0

    class MockCheckBox:
        def __init__(self, checked):
            self._checked = checked

        def isChecked(self):
            return self._checked

    class MockWidget:
        def __init__(self, fix_h_size):
            self.structure = MockStructure()
            self.probability_spin = MockDoubleSpinBox()
            self.h_scale_spin = MockDoubleSpinBox()
            self.show_ellipsoid_rings = MockCheckBox(True)
            self.fix_h_size = MockCheckBox(fix_h_size)
            self.last_rendered_atoms = [
                MockAtom("C1", "C", 0),
                MockAtom("H1", "H", 1),
            ]

    class MockSettings:
        def get(self, key, default=None):
            return default

    class MockInitManager:
        def __init__(self):
            self.settings = MockSettings()

    class MockPlotter:
        def __init__(self):
            self.cleared = False
            self.meshes = []
            self.background = None
            self.lights = []

        def clear(self):
            self.cleared = True

        def set_background(self, color):
            self.background = color

        def add_light(self, light):
            self.lights.append(light)

        def render(self):
            pass

        def add_mesh(self, mesh, *args, **kwargs):
            self.meshes.append((mesh, kwargs))

            class MockActor:
                def GetProperty(self):
                    class MockProp:
                        def SetEdgeOpacity(self, o):
                            pass

                    return MockProp()

            return MockActor()

    mw = StubMainWindow()
    mw.plotter = MockPlotter()
    mw.init_manager = MockInitManager()

    # Create editable mol with Carbon and Hydrogen
    editable_mol = Chem.EditableMol(Chem.Mol())
    editable_mol.AddAtom(Chem.Atom(6))
    editable_mol.AddAtom(Chem.Atom(1))
    mol = editable_mol.GetMol()
    conformer = Chem.Conformer(2)
    conformer.SetAtomPosition(0, (0.0, 0.0, 0.0))
    conformer.SetAtomPosition(1, (1.0, 0.0, 0.0))
    mol.AddConformer(conformer)
    mol.SetProp("_from_cif_viewer", "1")

    # Case 1: fix_h_size = True
    widget_fixed = MockWidget(fix_h_size=True)
    context.register_window("cif_viewer_panel", _FakeDockWidget("CIF Viewer", None))
    context.get_window("cif_viewer_panel").setWidget(widget_fixed)

    draw_callback(mw, mol)

    # Let's see the added meshes. Since fix_h_size=True, hydrogen must fall back to fixed sphere:
    # "cif_viewer_h_atoms" should exist, and "cif_viewer_ellipsoids" should only contain the carbon.
    h_mesh_fixed = any(
        kw.get("name") == "cif_viewer_h_atoms" for mesh, kw in mw.plotter.meshes
    )
    assert h_mesh_fixed is True

    # Case 2: fix_h_size = False
    mw.plotter = MockPlotter()  # Reset plotter
    widget_ellipsoid = MockWidget(fix_h_size=False)
    context.get_window("cif_viewer_panel").setWidget(widget_ellipsoid)

    draw_callback(mw, mol)

    # Since fix_h_size=False, hydrogen must NOT fall back to fixed sphere, it should be drawn as an ellipsoid.
    # So "cif_viewer_h_atoms" should NOT exist.
    h_mesh_fixed = any(
        kw.get("name") == "cif_viewer_h_atoms" for mesh, kw in mw.plotter.meshes
    )
    assert h_mesh_fixed is False


def test_cif_viewer_widget_view_from_axis(qtbot):
    from cif_viewer.viewer import CifViewerWidget
    import numpy as np

    class MockCamera:
        def __init__(self):
            self.position = [0, 0, 0]
            self.focal_point = [0, 0, 0]
            self.up = [0, 0, 1]

    class MockPlotter:
        def __init__(self):
            self.camera = MockCamera()
            self._camera_position = None
            self.rendered = False
            self.camera_reset = False

        @property
        def camera_position(self):
            return self._camera_position

        @camera_position.setter
        def camera_position(self, value):
            self._camera_position = value
            self.camera.position = value[0]
            self.camera.focal_point = value[1]
            self.camera.up = value[2]

        def reset_camera(self):
            self.camera_reset = True

        def render(self):
            self.rendered = True

    plotter = MockPlotter()
    context = StubContext()
    context.plotter = plotter

    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)

    class FakeStructure:
        def __init__(self):
            self.lattice = np.eye(3)
            self.atoms = []

    widget.structure = FakeStructure()

    # Test a axis
    widget.view_from_axis("a")
    assert plotter.camera_position is not None
    pos, focal, up = plotter.camera_position
    assert np.allclose(focal, [0.5, 0.5, 0.5])
    # direction from focal point to camera is +a (which is [1, 0, 0])
    assert np.allclose(pos - focal, [2.0, 0.0, 0.0])
    assert np.allclose(up, [0.0, 0.0, 1.0])
    assert plotter.camera_reset is True
    assert plotter.rendered is True
    assert widget._reset_camera_on_next_render is False

    # Test b axis
    widget.view_from_axis("b")
    pos, focal, up = plotter.camera_position
    assert np.allclose(pos - focal, [0.0, 2.0, 0.0])
    assert np.allclose(up, [0.0, 0.0, 1.0])

    # Test c axis
    widget.view_from_axis("c")
    pos, focal, up = plotter.camera_position
    assert np.allclose(pos - focal, [0.0, 0.0, 2.0])
    assert np.allclose(up, [0.0, 1.0, 0.0])

    # Test -a axis
    widget.view_from_axis("-a")
    pos, focal, up = plotter.camera_position
    assert np.allclose(pos - focal, [-2.0, 0.0, 0.0])
    assert np.allclose(up, [0.0, 0.0, 1.0])


def test_cif_viewer_widget_disorder_and_info(qtbot, tmp_path):
    from cif_viewer.viewer import CifViewerWidget

    cif_content = """data_disorder_info
_space_group_name_h-m_alt 'P 21/c'
_space_group_it_number 14
_space_group_crystal_system monoclinic
_chemical_formula_sum 'C10 H15 N O'
_cell_length_a 10.0
_cell_length_b 10.0
_cell_length_c 10.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_cell_volume 1000.0
_cell_formula_units_z 4
_cell_formula_units_zprime 1.5
_refine_absolute_configuration_flack 0.02(5)
_exptl_crystal_density_diffrn 1.25
_exptl_absorpt_coefficient_mu 0.12
_exptl_crystal_f_000 240
_diffrn_ambient_temperature 293
_diffrn_radiation_wavelength 0.71073
_exptl_crystal_size_max 0.3
_exptl_crystal_size_mid 0.2
_exptl_crystal_size_min 0.1
_diffrn_reflns_theta_min 2.5
_diffrn_reflns_theta_max 27.5
_diffrn_reflns_limit_h_min -12
_diffrn_reflns_limit_h_max 12
_diffrn_reflns_limit_k_min -12
_diffrn_reflns_limit_k_max 12
_diffrn_reflns_limit_l_min -12
_diffrn_reflns_limit_l_max 12
_diffrn_reflns_number 5000
_reflns_number_total 4520
_refine_ls_number_reflns 4500
_diffrn_reflns_av_r_equivalents 0.032
_diffrn_measured_fraction_theta_max 0.99
_refine_ls_structure_factor_coef Fsqd
_refine_ls_number_parameters 150
_refine_ls_number_restraints 0
_refine_ls_shift/su_max 0.002
_refine_diff_density_max 0.25
_refine_diff_density_min -0.25
_refine_ls_r_factor_gt 0.045
_refine_ls_wr_factor_ref 0.120
_refine_ls_r_factor_all 0.055
_refine_ls_wr_factor_all 0.130
_refine_ls_goodness_of_fit_ref 1.05
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_disorder_group
_atom_site_disorder_assembly
C1 C 0.1 0.1 0.1 1 A
C2 C 0.2 0.2 0.2 2 A
C3 C 0.3 0.3 0.3 . .
"""
    cif_file = tmp_path / "disorder_info.cif"
    cif_file.write_text(cif_content, encoding="utf-8")

    context = StubContext()

    class FakePlotter:
        def __init__(self):
            self.cleared = False

        def clear(self):
            self.cleared = True

        def add_lines(self, *args, **kwargs):
            pass

        def add_point_labels(self, *args, **kwargs):
            pass

        def render(self):
            pass

        def reset_camera(self):
            pass

    context.plotter = FakePlotter()

    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)
    widget.show()
    widget.load_cif(str(cif_file))
    widget.radio_asym.setChecked(True)

    # 1. Verify Info Tab Labels
    assert widget.info_formula.text() == "C10 H15 N O"
    assert widget.info_space_group.text() == "P 21/c"
    assert widget.info_space_group_number.text() == "14"
    assert widget.info_crystal_system.text() == "monoclinic"
    assert widget.info_cell_a.text() == "10.0"
    assert widget.info_cell_b.text() == "10.0"
    assert widget.info_cell_c.text() == "10.0"
    assert widget.info_cell_alpha.text() == "90"
    assert widget.info_cell_beta.text() == "90"
    assert widget.info_cell_gamma.text() == "90"
    assert widget.info_volume.text() == "1000.0"
    assert widget.info_z.text() == "4"
    assert widget.info_z_prime.text() == "1.5"
    assert widget.info_density.text() == "1.25"
    assert widget.info_mu.text() == "0.12"
    assert widget.info_f000.text() == "240"

    assert widget.info_temp.text() == "293"
    assert widget.info_wavelength.text() == "0.71073"
    assert widget.info_crystal_size.text() == "0.3 x 0.2 x 0.1"
    assert widget.info_theta_range.text() == "2.5 to 27.5"
    assert widget.info_hkl_ranges.text() == "h: -12/12, k: -12/12, l: -12/12"
    assert widget.info_reflns_collected.text() == "5000"
    assert widget.info_reflns_unique.text() == "4520"
    assert widget.info_r_int.text() == "0.032"
    assert widget.info_completeness.text() == "0.99"

    assert widget.info_refinement_method.text() == "Fsqd"
    assert widget.info_num_reflns.text() == "4500"
    assert widget.info_num_params.text() == "150"
    assert widget.info_num_restraints.text() == "0"
    assert widget.info_goof.text() == "1.05"
    assert widget.info_r1.text() == "0.045"
    # No _refine_ls_wr_factor_gt in this CIF; _refine_ls_wr_factor_ref is all-data
    # wR2 and appears in wr2_all, so [I>2σ] field shows N/A.
    assert widget.info_wr2.text() == "N/A"
    assert widget.info_r1_all.text() == "0.055"
    assert widget.info_wr2_all.text() == "0.130"
    assert widget.info_max_shift.text() == "0.002"
    assert widget.info_flack.text() == "0.02(5)"
    assert widget.info_diff_peak_hole.text() == "0.25 / -0.25"

    assert widget.simulate_xrd_btn.isEnabled() is True

    # 2. Verify Disorder Dropdown UI visibility and items
    assert widget.disorder_label.isVisible() is True
    assert widget.disorder_combo.isVisible() is True
    assert widget.disorder_combo.count() == 3
    assert widget.disorder_combo.itemText(0) == "All Parts"
    assert widget.disorder_combo.itemText(1) == "Part 1"
    assert widget.disorder_combo.itemText(2) == "Part 2"

    # 3. Verify render filtering
    # Index 0: All parts
    widget.disorder_combo.setCurrentIndex(0)
    widget._render_now()
    assert len(widget.last_rendered_atoms) == 3

    # Index 1: Part A_1 (C1 and C3, C2 should be filtered out)
    widget.disorder_combo.setCurrentIndex(1)
    widget._render_now()
    assert len(widget.last_rendered_atoms) == 2
    atoms_map = {a.label: a for a in widget.last_rendered_atoms}
    assert "C1" in atoms_map
    assert "C3" in atoms_map
    assert "C2" not in atoms_map

    # Index 2: Part A_2 (C2 and C3, C1 should be filtered out)
    widget.disorder_combo.setCurrentIndex(2)
    widget._render_now()
    assert len(widget.last_rendered_atoms) == 2
    atoms_map = {a.label: a for a in widget.last_rendered_atoms}
    assert "C2" in atoms_map
    assert "C3" in atoms_map
    assert "C1" not in atoms_map


def test_cif_viewer_widget_export_with_disorder(qtbot, tmp_path, monkeypatch):
    from cif_viewer.viewer import CifViewerWidget

    cif_content = """data_export
_cell_length_a 10.0
_cell_length_b 10.0
_cell_length_c 10.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_disorder_group
_atom_site_disorder_assembly
C1 C 0.1 0.1 0.1 1 A
C2 C 0.2 0.2 0.2 2 A
C3 C 0.3 0.3 0.3 . .
"""
    cif_file = tmp_path / "export_disorder.cif"
    cif_file.write_text(cif_content, encoding="utf-8")

    context = StubContext()

    class FakePlotter:
        def __init__(self):
            self.cleared = False

        def clear(self):
            self.cleared = True

        def add_lines(self, *args, **kwargs):
            pass

        def add_point_labels(self, *args, **kwargs):
            pass

        def render(self):
            pass

        def reset_camera(self):
            pass

    context.plotter = FakePlotter()

    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)
    widget.show()
    widget.load_cif(str(cif_file))

    # Select Part A_1 (index 1)
    widget.disorder_combo.setCurrentIndex(1)

    # Mock QFileDialog.getSaveFileName to return our target export path
    export_path = tmp_path / "exported_supercell.cif"
    monkeypatch.setattr(
        "PySide6.QtWidgets.QFileDialog.getSaveFileName",
        lambda *args, **kwargs: (
            str(export_path),
            "Crystallographic Information Files (*.cif)",
        ),
    )

    # Mock QMessageBox.information
    info_calls = []
    monkeypatch.setattr(
        "PySide6.QtWidgets.QMessageBox.information",
        lambda *args, **kwargs: info_calls.append(args),
    )

    widget._export_supercell()
    assert export_path.exists()

    # Read the exported CIF and check atoms.
    # C2 (disorder Part A_2) should not be exported since we selected Part A_1.
    from cif_viewer.parser import parse_cif

    exported_struct = parse_cif(export_path.read_text(encoding="utf-8"))
    exported_labels = {a.label.split("_")[0] for a in exported_struct.atoms}
    assert "C1" in exported_labels
    assert "C3" in exported_labels
    assert "C2" not in exported_labels


def test_powder_pattern_dialog(qtbot):
    from cif_viewer.viewer_xrd import PowderPatternDialog, make_pymatgen_structure
    from cif_viewer.parser import parse_cif
    import numpy as np

    cif_content = """data_xrd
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
_atom_site_disorder_group
_atom_site_disorder_assembly
C1 C 0.1 0.1 0.1 1 A
C2 C 0.2 0.2 0.2 2 A
C3 C 0.3 0.3 0.3 . .
"""
    structure = parse_cif(cif_content)

    # Test make_pymatgen_structure helper
    pm_struct_all = make_pymatgen_structure(structure, selected_disorder_key=None)
    assert len(pm_struct_all) == 3
    # Check partial occupancies (since disorder key is None, they keep their values, defaulting to 1.0 here)
    assert pm_struct_all[0].species.num_atoms == 1.0

    pm_struct_part1 = make_pymatgen_structure(structure, selected_disorder_key="A_1")
    assert len(pm_struct_part1) == 2
    # Disordered atoms in the selected group should have their occupancy normalized to 1.0
    assert pm_struct_part1[0].species.num_atoms == 1.0

    # Test symmetry expansion helper
    from cif_viewer.parser import CifStructure, CifAtom

    lattice = np.eye(3) * 5.0
    cif_atom = CifAtom(
        label="C1",
        element="C",
        fract=np.array([0.1, 0.2, 0.3]),
        cart=np.array([0.5, 1.0, 1.5]),
        occupancy=0.8,
        disorder_group="1",
        disorder_assembly="A",
    )
    asym_struct = CifStructure(
        name="test_sym",
        cell_lengths=(5.0, 5.0, 5.0),
        cell_angles=(90.0, 90.0, 90.0),
        lattice=lattice,
        atoms=(cif_atom,),
        space_group="P -1",  # P-1 has inversion symmetry: (x,y,z) and (-x,-y,-z)
        is_asymmetric_unit_only=True,
    )
    pm_struct_sym = make_pymatgen_structure(asym_struct)
    # P-1 should expand 1 atom to 2 atoms
    assert len(pm_struct_sym) == 2
    assert pm_struct_sym[0].species.num_atoms == 0.8

    dialog = PowderPatternDialog(structure, selected_disorder_key="A_1")
    qtbot.addWidget(dialog)

    # Verify defaults
    assert dialog.source_combo.currentText() == "CuKa"
    assert np.isclose(dialog.wavelength_spin.value(), 1.54184)
    assert dialog.wavelength_spin.isEnabled() is False

    # Verify new pattern style controls
    assert dialog.pattern_type_combo.currentText() == "Profile (Gaussian)"
    assert dialog.fwhm_spin.isEnabled() is True
    assert dialog.show_sticks_chk.isEnabled() is True

    # Test change source to MoKa
    dialog.source_combo.setCurrentText("MoKa")
    assert np.isclose(dialog.wavelength_spin.value(), 0.71073)
    assert dialog.wavelength_spin.isEnabled() is False

    # Test change source to Custom
    dialog.source_combo.setCurrentText("Custom")
    assert dialog.wavelength_spin.isEnabled() is True
    dialog.wavelength_spin.setValue(1.8)

    # Test changing min/max 2-theta
    dialog.min_theta_spin.setValue(10.0)
    dialog.max_theta_spin.setValue(80.0)

    # Test changing pattern style to Sticks Only
    dialog.pattern_type_combo.setCurrentText("Sticks Only")
    assert dialog.fwhm_spin.isEnabled() is False
    assert dialog.show_sticks_chk.isEnabled() is False

    # Test changing pattern style to Profile (Lorentzian)
    dialog.pattern_type_combo.setCurrentText("Profile (Lorentzian)")
    assert dialog.fwhm_spin.isEnabled() is True
    dialog.fwhm_spin.setValue(0.15)

    # Test toggle peak labels and show sticks
    dialog.label_peaks_chk.setChecked(False)
    dialog.show_sticks_chk.setChecked(False)

    # Verify that the calculation ran and updated the plot without errors
    assert len(dialog.fig.axes) == 1


def test_cif_viewer_widget_simulate_powder_pattern_trigger(
    qtbot, tmp_path, monkeypatch
):
    from cif_viewer.viewer import CifViewerWidget

    cif_content = """data_xrd_trig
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
C1 C 0.1 0.1 0.1
"""
    cif_file = tmp_path / "xrd_trig.cif"
    cif_file.write_text(cif_content, encoding="utf-8")

    context = StubContext()

    class FakePlotter:
        def __init__(self):
            self.cleared = False

        def clear(self):
            self.cleared = True

        def add_lines(self, *args, **kwargs):
            pass

        def add_point_labels(self, *args, **kwargs):
            pass

        def render(self):
            pass

        def reset_camera(self):
            pass

    context.plotter = FakePlotter()

    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)
    widget.load_cif(str(cif_file))

    dialog_instantiated = []
    dialog_exec_called = []

    from cif_viewer.viewer_xrd import PowderPatternDialog

    orig_init = PowderPatternDialog.__init__

    def mock_init(self, cif_structure, selected_disorder_key=None, parent=None):
        orig_init(self, cif_structure, selected_disorder_key, parent)
        dialog_instantiated.append((cif_structure, selected_disorder_key))

    def mock_exec(self):
        dialog_exec_called.append(True)
        return 1

    monkeypatch.setattr(PowderPatternDialog, "__init__", mock_init)
    monkeypatch.setattr(PowderPatternDialog, "exec", mock_exec)

    # Click the simulate XRD button
    widget.simulate_xrd_btn.click()

    assert len(dialog_instantiated) == 1
    assert dialog_instantiated[0][0].name == "xrd_trig"
    assert dialog_instantiated[0][1] is None
    assert len(dialog_exec_called) == 1


def test_powder_pattern_dialog_export_csv(qtbot, tmp_path, monkeypatch):
    from cif_viewer.viewer_xrd import PowderPatternDialog
    from cif_viewer.parser import parse_cif
    from PySide6.QtWidgets import QMessageBox

    cif_content = """data_xrd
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
C1 C 0.1 0.1 0.1
C2 C 0.2 0.2 0.2
"""
    structure = parse_cif(cif_content)
    dialog = PowderPatternDialog(structure)
    qtbot.addWidget(dialog)

    # Verify calculation has completed and populated xrd & profile properties
    assert dialog.last_xrd is not None
    assert len(dialog.last_xrd.x) > 0
    assert dialog.last_profile_x is not None
    assert dialog.last_profile_y is not None

    # Mock QMessageBox to intercept the choice box
    class MockQMessageBox:
        StandardButton = QMessageBox.StandardButton
        ButtonRole = QMessageBox.ButtonRole

        simulated_clicked_button_name = "Simulated Profile (Curve)"
        simulated_cancel = False

        def __init__(self, parent=None):
            self._buttons = []
            self._clicked_btn = None

        def setWindowTitle(self, title):
            pass

        def setText(self, text):
            pass

        def addButton(self, arg1, role=None):
            self._buttons.append(arg1)
            return arg1

        def exec(self):
            if MockQMessageBox.simulated_cancel:
                for btn in self._buttons:
                    if btn == QMessageBox.StandardButton.Cancel:
                        self._clicked_btn = btn
                        return
            else:
                for btn in self._buttons:
                    if btn == MockQMessageBox.simulated_clicked_button_name:
                        self._clicked_btn = btn
                        return
            self._clicked_btn = None

        def clickedButton(self):
            return self._clicked_btn

        @staticmethod
        def warning(parent, title, text):
            pass

        @staticmethod
        def information(parent, title, text):
            pass

        @staticmethod
        def critical(parent, title, text):
            pass

    # Override QMessageBox class reference
    monkeypatch.setattr("cif_viewer.viewer_xrd.QMessageBox", MockQMessageBox)

    # 1. Export as Simulated Profile (Curve)
    export_path_profile = tmp_path / "profile_out.csv"
    monkeypatch.setattr(
        "PySide6.QtWidgets.QFileDialog.getSaveFileName",
        lambda *args, **kwargs: (str(export_path_profile), "CSV Files (*.csv)"),
    )

    MockQMessageBox.simulated_clicked_button_name = "Simulated Profile (Curve)"
    MockQMessageBox.simulated_cancel = False

    dialog._export_csv()

    # Verify profile file is written
    assert export_path_profile.exists()
    content = export_path_profile.read_text(encoding="utf-8")
    assert "2-Theta (deg),Intensity" in content
    # Verify we have float pairs
    lines = content.strip().split("\n")
    assert len(lines) > 2

    first_data = lines[1].split(",")
    float(first_data[0])
    float(first_data[1])

    # 2. Export as Bragg Peaks (Sticks)
    export_path_sticks = tmp_path / "sticks_out.csv"
    monkeypatch.setattr(
        "PySide6.QtWidgets.QFileDialog.getSaveFileName",
        lambda *args, **kwargs: (str(export_path_sticks), "CSV Files (*.csv)"),
    )

    MockQMessageBox.simulated_clicked_button_name = "Bragg Peaks (Sticks)"
    MockQMessageBox.simulated_cancel = False

    dialog._export_csv()

    # Verify sticks file is written
    assert export_path_sticks.exists()
    content_sticks = export_path_sticks.read_text(encoding="utf-8")
    assert "2-Theta (deg),Intensity,d-spacing (A),HKL" in content_sticks
    lines_sticks = content_sticks.strip().split("\n")
    assert len(lines_sticks) > 1
    # Check HKL layout: e.g. contains parentheses
    assert "(" in lines_sticks[1] and ")" in lines_sticks[1]

    # 3. Cancel Choice Dialog
    export_path_cancelled = tmp_path / "cancelled_out.csv"
    monkeypatch.setattr(
        "PySide6.QtWidgets.QFileDialog.getSaveFileName",
        lambda *args, **kwargs: (str(export_path_cancelled), "CSV Files (*.csv)"),
    )

    MockQMessageBox.simulated_cancel = True

    dialog._export_csv()
    assert not export_path_cancelled.exists()

    # 4. Cancel File Dialog (Choose Profile but cancel file dialog)
    monkeypatch.setattr(
        "PySide6.QtWidgets.QFileDialog.getSaveFileName",
        lambda *args, **kwargs: ("", ""),
    )
    MockQMessageBox.simulated_clicked_button_name = "Simulated Profile (Curve)"
    MockQMessageBox.simulated_cancel = False

    # This shouldn't raise any exception, and should just return
    dialog._export_csv()


def test_cif_viewer_widget_camera_reset_flag_on_toggles(qtbot):
    from cif_viewer.viewer import CifViewerWidget

    context = StubContext()
    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)

    # Initially, _reset_camera_on_next_render is True (from __init__)
    assert widget._reset_camera_on_next_render is True

    # Clear it
    widget._reset_camera_on_next_render = False

    # 1. Toggle view mode
    widget.radio_pack.setChecked(True)
    assert widget._reset_camera_on_next_render is True

    widget._reset_camera_on_next_render = False
    widget.radio_mol.setChecked(True)
    assert widget._reset_camera_on_next_render is True

    widget._reset_camera_on_next_render = False

    # 2. Toggle disorder
    widget._on_disorder_changed()
    assert widget._reset_camera_on_next_render is True

    widget._reset_camera_on_next_render = False

    # 3. Reset defaults
    widget.reset_to_defaults()
    assert widget._reset_camera_on_next_render is True


def test_cif_viewer_auto_determine_bond_order_based_on_atom_count(qtbot, monkeypatch):
    from cif_viewer.viewer import CifViewerWidget
    import numpy as np

    context = StubContext()
    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)

    # Mock plotter so _render_now doesn't return early
    class FakePlotter:
        def clear(self):
            pass

        def render(self):
            pass

        def reset_camera(self):
            pass

    context.plotter = FakePlotter()

    # Track arguments passed to render_atoms_to_rdkit_mol
    captured_kwargs = {}
    from rdkit import Chem

    def mock_render_atoms_to_rdkit_mol(*args, **kwargs):
        captured_kwargs.update(kwargs)
        return Chem.Mol()

    monkeypatch.setattr(
        "cif_viewer.viewer.render_atoms_to_rdkit_mol",
        mock_render_atoms_to_rdkit_mol,
    )
    monkeypatch.setattr(widget, "_draw_with_moleditpy", lambda *args, **kwargs: None)

    class DummyAtom:
        def __init__(self):
            self.element = "C"
            self.label = "C1"
            self.position = np.array([0.0, 0.0, 0.0])
            self.fract = np.array([0.0, 0.0, 0.0])
            self.cart = np.array([0.0, 0.0, 0.0])
            self.occupancy = 1.0
            self.disorder_group = None
            self.disorder_assembly = None
            self.disorder_key = None

    import dataclasses
    from typing import Optional

    @dataclasses.dataclass
    class DummyStructure:
        atoms: list
        asymmetric_atoms: list
        lattice: np.ndarray = dataclasses.field(default_factory=lambda: np.eye(3))
        space_group: Optional[str] = None
        name: str = "Dummy"
        cell_lengths: tuple = (10.0, 10.0, 10.0)
        cell_angles: tuple = (90.0, 90.0, 90.0)

    widget.radio_mol.setChecked(True)

    # Case 1: determine_bond_order unchecked -> determine_bond_order should be False even for 100 atoms
    widget.determine_bond_order.setChecked(False)
    monkeypatch.setattr(
        "cif_viewer.parser.grow_molecules",
        lambda *args, **kwargs: ([DummyAtom() for _ in range(100)], []),
    )
    widget.structure = DummyStructure(
        atoms=[DummyAtom() for _ in range(100)],
        asymmetric_atoms=[DummyAtom() for _ in range(100)],
    )
    widget._render_now()
    assert captured_kwargs.get("determine_bond_order") is False

    # Case 2: determine_bond_order checked and <= max_atoms (e.g. 100 atoms with default limit 300) -> determine_bond_order should be True
    captured_kwargs.clear()
    widget.determine_bond_order.setChecked(True)
    widget._render_now()
    assert captured_kwargs.get("determine_bond_order") is True
    assert "skipped" not in widget.summary_label.text()

    # Case 3: determine_bond_order checked and > max_atoms (e.g. 201 atoms with limit 200) -> determine_bond_order should be False and warning shown
    widget.max_atoms_spin.setValue(200)
    captured_kwargs.clear()
    monkeypatch.setattr(
        "cif_viewer.parser.grow_molecules",
        lambda *args, **kwargs: ([DummyAtom() for _ in range(201)], []),
    )
    widget.structure = DummyStructure(
        atoms=[DummyAtom() for _ in range(201)],
        asymmetric_atoms=[DummyAtom() for _ in range(201)],
    )
    widget._render_now()
    assert captured_kwargs.get("determine_bond_order") is False
    # Checkbox itself should NOT be disabled or unchecked
    assert widget.determine_bond_order.isChecked() is True
    assert widget.determine_bond_order.isEnabled() is True
    assert "skipped: over 200 atoms limit" in widget.summary_label.text()


def test_cif_viewer_widget_is_asymmetric_unit_only_passed_to_grow_molecules(
    qtbot, monkeypatch
):
    from cif_viewer.viewer import CifViewerWidget
    from cif_viewer.parser import CifStructure, CifAtom
    import numpy as np
    from tests.test_plugin_integration import StubContext

    # Setup a stub context
    context = StubContext()
    dock = None

    # Mock plotter so _render_now doesn't return early
    class FakePlotter:
        def __init__(self):
            self.rendered = False

        def render(self):
            self.rendered = True

        def remove_actor(self, name):
            pass

    context.plotter = FakePlotter()

    widget = CifViewerWidget(dock, context)
    qtbot.addWidget(widget)

    # Create a dummy structure
    atom = CifAtom(
        label="C1",
        element="C",
        fract=np.array([0.0, 0.0, 0.0]),
        cart=np.array([0.0, 0.0, 0.0]),
    )
    struct = CifStructure(
        name="Dummy",
        lattice=np.eye(3),
        atoms=(atom,),
        asymmetric_atoms=(atom,),
        cell_lengths=(10.0, 10.0, 10.0),
        cell_angles=(90.0, 90.0, 90.0),
    )
    widget.structure = struct

    from cif_viewer.parser import RenderAtom

    r_atom = RenderAtom(
        label="C1",
        element="C",
        base_index=0,
        image=(0, 0, 0),
        position=np.array([0.0, 0.0, 0.0]),
        is_original_asym=True,
    )

    # Mock grow_molecules to capture the passed structure
    captured_struct = []

    def mock_grow_molecules(structure, *args, **kwargs):
        captured_struct.append(structure)
        return ([r_atom], [])

    monkeypatch.setattr("cif_viewer.parser.grow_molecules", mock_grow_molecules)
    monkeypatch.setattr(
        "cif_viewer.viewer.is_polymer_structure", lambda *a, **kw: False
    )

    # Trigger render with Whole Molecule view mode
    widget._set_current_view_mode("Whole Molecule")
    widget._render_now()

    # Assert grow_molecules was called
    assert len(captured_struct) > 0
    # Assert that is_asymmetric_unit_only flag was set to True
    assert hasattr(captured_struct[0], "is_asymmetric_unit_only")
    assert captured_struct[0].is_asymmetric_unit_only is True


def test_cif_viewer_widget_render_thread_asynchronous(qtbot, monkeypatch):
    import os
    from cif_viewer.viewer import CifViewerWidget
    from cif_viewer.parser import CifStructure, CifAtom
    import numpy as np
    from rdkit import Chem

    # Mock render_atoms_to_rdkit_mol to return a dummy molecule instantly
    monkeypatch.setattr(
        "cif_viewer.viewer.render_atoms_to_rdkit_mol",
        lambda *args, **kwargs: Chem.Mol(),
    )

    context = StubContext()
    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)

    # Use a small structure with 10 atoms
    lattice = np.eye(3) * 10.0
    atoms = [
        CifAtom(
            f"C{i}",
            "C",
            np.array([i / 10.0, 0.0, 0.0]),
            np.array([i, 0.0, 0.0]),
        )
        for i in range(10)
    ]
    struct = CifStructure(
        "large_struct",
        (10.0, 10.0, 10.0),
        (90.0, 90.0, 90.0),
        lattice,
        tuple(atoms),
    )
    widget.structure = struct

    # Set view mode to Packing and repeats to 3x3x3 to trigger >250 atoms (10 * 27 = 270)
    widget.radio_pack.blockSignals(True)
    widget.radio_pack.setChecked(True)
    widget.radio_pack.blockSignals(False)

    for spin in (widget.repeat_a, widget.repeat_b, widget.repeat_c):
        spin.blockSignals(True)
        spin.setValue(3)
        spin.blockSignals(False)

    # Mock plotter and draw methods to avoid GUI drawing overhead
    class MockPlotter:
        def render(self):
            pass

        def reset_camera(self):
            pass

    plotter = MockPlotter()
    monkeypatch.setattr(widget, "_plotter", lambda: plotter)
    monkeypatch.setattr(widget, "_draw_with_moleditpy", lambda mol: None)

    # Force asynchronous execution by removing headless/test environment indicators
    monkeypatch.setenv("MOLEDITPY_HEADLESS", "0")
    monkeypatch.setenv("QT_QPA_PLATFORM", "windows")
    if "PYTEST_CURRENT_TEST" in os.environ:
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    # Mock QProgressDialog show/close methods to prevent headless GUI hanging
    from PySide6.QtWidgets import QProgressDialog

    monkeypatch.setattr(QProgressDialog, "show", lambda self_dialog: None)
    monkeypatch.setattr(QProgressDialog, "close", lambda self_dialog: None)

    # Track QProgressDialog creation
    dialogs_created = []
    original_init = QProgressDialog.__init__

    def mock_init(self_dialog, *args, **kwargs):
        original_init(self_dialog, *args, **kwargs)
        dialogs_created.append(self_dialog)

    monkeypatch.setattr(QProgressDialog, "__init__", mock_init)

    # Trigger render
    widget._render_now()

    # Wait for the async worker thread to finish and update the atoms
    qtbot.waitUntil(
        lambda: getattr(widget, "last_rendered_atoms", None) is not None,
        timeout=5000,
    )

    # Assert progress dialog was created
    assert len(dialogs_created) == 1
    # Verify the thread completed successfully and updated the atoms to 270 (10 * 3 * 3 * 3)
    assert len(widget.last_rendered_atoms) == 270


def test_cif_viewer_widget_render_thread_cancellation(qtbot, monkeypatch):
    import os
    import time
    from cif_viewer.viewer import CifViewerWidget
    from cif_viewer.parser import CifStructure, CifAtom
    import numpy as np
    from rdkit import Chem

    # Mock _run_render_calculation to sleep, simulating a slow/long computation cooperatively
    from cif_viewer import viewer

    stop_event = False

    def slow_run_calc(*args, **kwargs):
        for _ in range(40):
            if stop_event:
                break
            time.sleep(0.05)
        return [], [], Chem.Mol()

    monkeypatch.setattr(viewer, "_run_render_calculation", slow_run_calc)

    monkeypatch.setattr(
        "cif_viewer.viewer.render_atoms_to_rdkit_mol",
        lambda *args, **kwargs: Chem.Mol(),
    )

    context = StubContext()
    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)

    # Mock structure with 10 atoms
    lattice = np.eye(3) * 10.0
    atoms = [
        CifAtom(
            f"C{i}",
            "C",
            np.array([i / 10.0, 0.0, 0.0]),
            np.array([i, 0.0, 0.0]),
        )
        for i in range(10)
    ]
    struct = CifStructure(
        "large_struct",
        (10.0, 10.0, 10.0),
        (90.0, 90.0, 90.0),
        lattice,
        tuple(atoms),
    )
    widget.structure = struct

    # Set view mode to Packing and repeats to 3x3x3 to trigger >250 atoms
    widget.radio_pack.blockSignals(True)
    widget.radio_pack.setChecked(True)
    widget.radio_pack.blockSignals(False)

    for spin in (widget.repeat_a, widget.repeat_b, widget.repeat_c):
        spin.blockSignals(True)
        spin.setValue(3)
        spin.blockSignals(False)

    class MockPlotter:
        def render(self):
            pass

        def reset_camera(self):
            pass

    plotter = MockPlotter()
    monkeypatch.setattr(widget, "_plotter", lambda: plotter)
    monkeypatch.setattr(widget, "_draw_with_moleditpy", lambda mol: None)

    monkeypatch.setenv("MOLEDITPY_HEADLESS", "0")
    monkeypatch.setenv("QT_QPA_PLATFORM", "windows")
    if "PYTEST_CURRENT_TEST" in os.environ:
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    from PySide6.QtWidgets import QProgressDialog

    monkeypatch.setattr(QProgressDialog, "show", lambda self_dialog: None)
    monkeypatch.setattr(QProgressDialog, "close", lambda self_dialog: None)

    dialogs_created = []
    original_init = QProgressDialog.__init__

    def mock_init(self_dialog, *args, **kwargs):
        original_init(self_dialog, *args, **kwargs)
        dialogs_created.append(self_dialog)

    monkeypatch.setattr(QProgressDialog, "__init__", mock_init)

    # Trigger render
    widget._render_now()

    # Wait until the thread starts and is running
    qtbot.waitUntil(
        lambda: (
            widget._render_thread is not None
            and widget._render_thread.isRunning()
            and len(dialogs_created) == 1
        ),
        timeout=2000,
    )

    # Mock terminate to cooperatively stop the loop instead of hard killing the thread
    def mock_terminate():
        nonlocal stop_event
        stop_event = True

    monkeypatch.setattr(widget._render_thread, "terminate", mock_terminate)

    # Cancel the dialog
    dialog = dialogs_created[0]
    dialog.canceled.emit()

    # Wait for the thread to be terminated
    qtbot.waitUntil(
        lambda: widget._render_thread is None,
        timeout=3000,
    )

    # Verify widget.last_rendered_atoms was NOT updated
    assert getattr(widget, "last_rendered_atoms", None) is None


def test_asymmetric_unit_ignores_repeats(monkeypatch):
    from cif_viewer.viewer import _run_render_calculation
    from cif_viewer.parser import CifStructure, CifAtom
    import numpy as np
    from rdkit import Chem

    # Mock render_atoms_to_rdkit_mol
    monkeypatch.setattr(
        "cif_viewer.viewer.render_atoms_to_rdkit_mol",
        lambda atoms, bonds, determine_bond_order=False: Chem.Mol(),
    )

    # 1. Setup a simple structure
    lattice = np.eye(3) * 10.0
    atoms = [CifAtom("C1", "C", np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]))]
    struct = CifStructure(
        "simple_struct",
        (10.0, 10.0, 10.0),
        (90.0, 90.0, 90.0),
        lattice,
        tuple(atoms),
    )

    # 2. Run render calculation for "Asymmetric Unit" mode with repeats (2, 2, 2)
    last_rendered, bonds, mol = _run_render_calculation(
        struct,
        "Asymmetric Unit",
        selected_key=None,
        repeats=(2, 2, 2),
        keep_connected=True,
        tolerance=0.45,
        determine_bo=False,
        max_atoms=100,
        show_hydrogens=True,
        show_bonds=True,
    )

    # 3. Assert repeats were ignored and it only rendered 1 atom (the 1x1x1 original)
    assert len(last_rendered) == 1
    assert last_rendered[0].label == "C1"


def test_draw_with_moleditpy_updates_current_molecule(qtbot):
    """_draw_with_moleditpy must set context.current_molecule so style switches work."""
    from cif_viewer.viewer import CifViewerWidget
    from rdkit import Chem

    class TrackingContext(StubContext):
        def __init__(self):
            super().__init__()
            self._current_molecule = None

        @property
        def current_molecule(self):
            return self._current_molecule

        @current_molecule.setter
        def current_molecule(self, mol):
            self._current_molecule = mol
            # Mirror V4 setter: propagates to view_3d_manager so style switches
            # can call draw_molecule_3d(current_mol) with the right molecule.
            vm = getattr(self.main_window, "view_3d_manager", None)
            if vm is not None:
                vm.draw_molecule_3d(mol)

    class FakeView3DManager:
        def __init__(self):
            self.current_mol = None

        def draw_molecule_3d(self, mol):
            self.current_mol = mol

    context = TrackingContext()
    context.main_window.view_3d_manager = FakeView3DManager()

    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)

    mol = Chem.Mol()
    mol.SetProp("_from_cif_viewer", "1")
    widget._draw_with_moleditpy(mol)

    # current_molecule must be set so subsequent style switches use the CIF mol
    assert context.current_molecule is mol
    assert context.main_window.view_3d_manager.current_mol is mol


def test_style_switch_triggers_overlay_render_when_cif_active(monkeypatch):
    """Switching any 3D style while the CIF panel is open must re-render overlays."""
    _install_fake_qt(monkeypatch)

    class MockViewerWidget:
        def __init__(self, dock, context):
            self.structure = "dummy"
            self.overlay_renders = 0
            self.cleared = False

        def render_overlays_only(self):
            self.overlay_renders += 1

        def clear_view(self):
            self.cleared = True

    fake_viewer = types.ModuleType("cif_viewer.viewer")
    fake_viewer.CifViewerWidget = MockViewerWidget
    monkeypatch.setitem(sys.modules, "cif_viewer.viewer", fake_viewer)

    class FakeView3DManager:
        def __init__(self):
            self.current_mol = None

        def draw_molecule_3d(self, mol):
            self.current_mol = mol

        def set_3d_style(self, _name):
            # Built-in styles call draw_molecule_3d(current_mol); Thermal Ellipsoids
            # calls draw_ellipsoid_model(mw, current_mol) separately — both require
            # current_mol to be the CIF mol for the hook / callback to fire correctly.
            self.draw_molecule_3d(self.current_mol)

    vm = FakeView3DManager()
    context = StubContext()
    context.main_window.view_3d_manager = vm

    initialize(context)

    show_panel = context.menu_actions[0][1]
    show_panel()
    dock = context.get_window("cif_viewer_panel")
    dock._visible = True
    dock.isVisible = lambda: dock._visible

    assert vm._cif_viewer_hooked is True

    class CifMol:
        def HasProp(self, name):
            return name == "_from_cif_viewer"

    cif_mol = CifMol()

    # Simulate what context.current_molecule setter does in V4: calls draw_molecule_3d
    vm.draw_molecule_3d(cif_mol)
    widget = dock.widget()
    assert widget.overlay_renders == 1
    assert vm.current_mol is cif_mol

    # Style switch: set_3d_style calls draw_molecule_3d(current_mol) — hook must fire
    vm.set_3d_style("ball_and_stick")
    assert widget.overlay_renders == 2
    assert widget.cleared is False

    # A second style switch also works (hook stays active while panel is visible)
    vm.set_3d_style("stick")
    assert widget.overlay_renders == 3


# ---------------------------------------------------------------------------
# Info tab correctness
# ---------------------------------------------------------------------------

_MINIMAL_CELL = """\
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
"""


def _make_cif_widget(qtbot, tmp_path, extra_tags: str):
    """Helper: write a CIF with extra_tags, load it, return the widget."""
    from cif_viewer.viewer import CifViewerWidget

    context = StubContext()

    class FakePlotter:
        def clear(self):
            pass

        def add_lines(self, *a, **kw):
            pass

        def add_point_labels(self, *a, **kw):
            pass

        def render(self):
            pass

        def reset_camera(self):
            pass

    context.plotter = FakePlotter()
    widget = CifViewerWidget(context=context)
    qtbot.addWidget(widget)

    cif_text = f"data_test\n{extra_tags}\n{_MINIMAL_CELL}"
    cif_file = tmp_path / "test.cif"
    cif_file.write_text(cif_text, encoding="utf-8")
    widget.load_cif(str(cif_file))
    return widget


def test_info_r1_shows_na_when_only_all_data_r1_present(qtbot, tmp_path):
    """R1 [I>2σ] label must not fall back to the all-data R1 value."""
    widget = _make_cif_widget(
        qtbot,
        tmp_path,
        "_refine_ls_r_factor_all 0.055\n",
    )
    # No _refine_ls_r_factor_gt → [I>2σ] R1 is unknown, must show N/A
    assert widget.info_r1.text() == "N/A"
    # All-data R1 must still be visible in its own field
    assert widget.info_r1_all.text() == "0.055"


def test_info_wr2_all_captures_wr_factor_ref(qtbot, tmp_path):
    """_refine_ls_wr_factor_ref is the all-data wR2 (SHELX convention).
    When no _refine_ls_wr_factor_gt is present the [I>2σ] field shows N/A and
    the all-data field shows the wr_factor_ref value."""
    widget = _make_cif_widget(
        qtbot,
        tmp_path,
        "_refine_ls_wr_factor_ref 0.120\n",
    )
    # No _refine_ls_wr_factor_gt → [I>2σ] wR2 is genuinely unknown
    assert widget.info_wr2.text() == "N/A"
    # _refine_ls_wr_factor_ref is all-data wR2 → appears in all-data field
    assert widget.info_wr2_all.text() == "0.120"


def test_info_wr2_differentiates_gt_from_all(qtbot, tmp_path):
    """When both _refine_ls_wr_factor_gt ([I>2σ]) and _refine_ls_wr_factor_ref (all data)
    are present they appear in the correct labels."""
    widget = _make_cif_widget(
        qtbot,
        tmp_path,
        "_refine_ls_wr_factor_gt 0.1760\n_refine_ls_wr_factor_ref 0.1798\n",
    )
    assert widget.info_wr2.text() == "0.1760"
    assert widget.info_wr2_all.text() == "0.1798"


def test_powder_pattern_sym_label_shows_space_group(qtbot):
    """PowderPatternDialog.sym_label must display the structure's space group."""
    from cif_viewer.viewer_xrd import PowderPatternDialog
    from cif_viewer.parser import parse_cif

    cif_content = """\
data_sym_test
_space_group_name_h-m_alt 'P -1'
_space_group_it_number 2
_cell_length_a 5.0
_cell_length_b 6.0
_cell_length_c 7.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.1 0.1 0.1
"""
    structure = parse_cif(cif_content)
    dialog = PowderPatternDialog(structure)
    qtbot.addWidget(dialog)

    label_text = dialog.sym_label.text()
    assert "P -1" in label_text
    assert "2" in label_text  # space group number
