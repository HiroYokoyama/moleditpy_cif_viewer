from ._qt_callbacks import connect_queued
import math
import os
import logging
import re
import traceback
import types

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QApplication, QProgressDialog, QWidget

PLUGIN_NAME = "CIF Viewer"
PLUGIN_VERSION = "2.1.6"
PLUGIN_AUTHOR = "HiroYokoyama"

PLUGIN_DESCRIPTION = (
    "Visualization-only CIF crystal structure viewer with unit-cell and "
    "supercell rendering for MoleditPy."
)
PLUGIN_DEPENDENCIES = ["numpy", "pymatgen", "PySide6-Essentials", "pyvista", "rdkit"]
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"

WINDOW_ID = "cif_viewer_panel"

_NO_ATTR = object()


def atom_covariance(atom, structure):
    """The displacement tensor drawn for one rendered atom, or None.

    A rendered atom always carries its own ``u_cart`` (None when the atom was
    refined isotropically).  Looking it up again in ``structure.u_cart`` by
    ``base_index`` is only meaningful for objects that carry no ``u_cart`` at
    all: in the Whole Molecule and Asymmetric Unit views ``base_index`` counts
    symmetry-expanded asymmetric-unit atoms, not the unit-cell sites that
    ``structure.u_cart`` is indexed by, so an isotropic atom used to borrow
    the ellipsoid of an unrelated atom.
    """
    cov = getattr(atom, "u_cart", _NO_ATTR)
    if cov is not _NO_ATTR:
        return cov
    u_cart = getattr(structure, "u_cart", None)
    base_idx = getattr(atom, "base_index", None)
    if u_cart is not None and base_idx is not None and base_idx < len(u_cart):
        return u_cart[base_idx]
    return None


DEFAULT_SCALE_FACTOR = 1.5382


def _vdw_radii():
    try:
        from moleditpy.constants import VDW_RADII
    except ImportError:
        try:
            from moleditpy.utils.constants import VDW_RADII
        except ImportError:
            VDW_RADII = {}
    return VDW_RADII


def _cpk_colors():
    try:
        from moleditpy.constants import CPK_COLORS_PV as CPK_COLORS
    except ImportError:
        try:
            from moleditpy.utils.constants import CPK_COLORS_PV as CPK_COLORS
        except ImportError:
            CPK_COLORS = {}
    return CPK_COLORS


def _sphere_glyphs(pv, positions, colors, radii, resolution):
    """Merged sphere glyphs for atoms drawn without an ellipsoid, or None."""
    if not positions:
        return None
    source = pv.PolyData(np.array(positions))
    source["colors"] = np.array(colors)
    source["radii"] = np.array(radii)
    return source.glyph(
        scale="radii",
        geom=pv.Sphere(
            radius=1.0,
            theta_resolution=resolution,
            phi_resolution=resolution,
        ),
        orient=False,
    )


def _principal_rings(pv, circles, interrupted):
    """Three principal-axis rings per ellipsoid as one line mesh, or None if interrupted."""
    all_ring_points = []
    all_ring_lines = []
    current_pt_idx = 0

    for _index, radii, eigenvectors, pos in circles:
        if interrupted():
            return None
        theta = np.linspace(0, 2 * np.pi, 37)
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        zero_t = np.zeros_like(theta)

        circle_xy = np.column_stack((cos_t, sin_t, zero_t))
        circle_yz = np.column_stack((zero_t, cos_t, sin_t))
        circle_zx = np.column_stack((sin_t, zero_t, cos_t))

        ring_radii = radii * 1.01

        for base_circle in [circle_xy, circle_yz, circle_zx]:
            pts = np.dot(base_circle * ring_radii, eigenvectors.T) + pos
            all_ring_points.append(pts)

            line_cells = np.empty(38, dtype=np.int32)
            line_cells[0] = 37
            line_cells[1:] = np.arange(
                current_pt_idx, current_pt_idx + 37, dtype=np.int32
            )
            all_ring_lines.append(line_cells)

            current_pt_idx += 37

    points_arr = np.concatenate(all_ring_points, axis=0)
    lines_arr = np.concatenate(all_ring_lines, axis=0)
    return pv.PolyData(points_arr, lines=lines_arr)


def build_ellipsoid_geometry(
    atoms_data,
    col,
    resolution,
    scale_factor,
    h_scale,
    atom_scale,
    show_rings,
    interrupted=lambda: False,
):
    """Build the thermal-ellipsoid meshes for prepared atoms.

    Returns ``(merged_ellipsoids, fallback_glyphs, h_glyphs, rings_mesh)``, any
    of which may be None, or None as a whole when ``interrupted()`` became true.
    """
    import pyvista as pv

    fallback_positions = []
    fallback_colors = []
    fallback_radii = []

    h_positions = []
    h_colors = []
    h_radii = []

    ellipsoid_meshes = []
    ellipsoid_circles_to_draw = []

    try:
        from rdkit import Chem

        pt = Chem.GetPeriodicTable()
    except ImportError:
        pt = None

    VDW_RADII = _vdw_radii()

    for index, atom_info in enumerate(atoms_data):
        if interrupted():
            return None
        color_rgb = col[index] if index < len(col) else [0.5, 0.5, 0.5]
        pos = atom_info["pos"]
        symbol = atom_info["element"]
        cov = atom_info["cov"]
        has_cov = atom_info["has_cov"]

        if has_cov:
            try:
                eigenvalues, eigenvectors = np.linalg.eigh(cov)
                eigenvalues = np.maximum(eigenvalues, 1e-5)
                radii = np.sqrt(eigenvalues) * scale_factor

                if np.linalg.det(eigenvectors) < 0:
                    eigenvectors = eigenvectors.copy()
                    eigenvectors[:, 0] = -eigenvectors[:, 0]

                ellipsoid = pv.Sphere(
                    radius=1.0,
                    theta_resolution=resolution,
                    phi_resolution=resolution,
                )
                ellipsoid.scale([radii[0], radii[1], radii[2]], inplace=True)

                rotation_matrix = np.eye(4)
                rotation_matrix[:3, :3] = eigenvectors
                ellipsoid.transform(rotation_matrix, inplace=True)
                ellipsoid.translate(pos, inplace=True)

                ellipsoid.compute_normals(auto_orient_normals=True, inplace=True)
                ellipsoid.point_data["colors"] = np.tile(
                    color_rgb, (ellipsoid.n_points, 1)
                )
                ellipsoid_meshes.append(ellipsoid)

                ellipsoid_circles_to_draw.append((index, radii, eigenvectors, pos))
            except Exception as exc:
                logging.warning("draw ellipsoid for %s: %s", symbol, exc)
        elif symbol == "H":
            h_vdw = 1.2
            if pt is not None:
                try:
                    h_vdw = pt.GetRvdw("H")
                except Exception:
                    pass
            h_positions.append(pos)
            h_colors.append(color_rgb)
            h_radii.append(h_vdw * h_scale * atom_scale)
        else:
            fallback_positions.append(pos)
            fallback_colors.append(color_rgb)
            fallback_radii.append(VDW_RADII.get(symbol, 0.4) * atom_scale)

    if interrupted():
        return None
    merged_ellipsoids = pv.merge(ellipsoid_meshes) if ellipsoid_meshes else None
    fallback_glyphs = _sphere_glyphs(
        pv, fallback_positions, fallback_colors, fallback_radii, resolution
    )
    h_glyphs = _sphere_glyphs(pv, h_positions, h_colors, h_radii, resolution)

    rings_mesh = None
    if show_rings and ellipsoid_circles_to_draw:
        rings_mesh = _principal_rings(pv, ellipsoid_circles_to_draw, interrupted)
        if rings_mesh is None:
            return None
    return merged_ellipsoids, fallback_glyphs, h_glyphs, rings_mesh


class EllipsoidWorkerThread(QThread):
    result_ready = Signal(object, object, object, object, str)

    def __init__(
        self,
        atoms_data,
        resolution,
        scale_factor,
        h_scale,
        atom_scale,
        col,
        show_rings,
        circle_color,
        circle_width,
    ):
        super().__init__()
        self.atoms_data = atoms_data
        self.resolution = resolution
        self.scale_factor = scale_factor
        self.h_scale = h_scale
        self.atom_scale = atom_scale
        self.col = col
        self.show_rings = show_rings
        self.circle_color = circle_color
        self.circle_width = circle_width

    def run(self):
        try:
            if self.isInterruptionRequested():
                return
            geometry = build_ellipsoid_geometry(
                self.atoms_data,
                self.col,
                self.resolution,
                self.scale_factor,
                self.h_scale,
                self.atom_scale,
                self.show_rings,
                interrupted=self.isInterruptionRequested,
            )
            if geometry is None or self.isInterruptionRequested():
                return
            self.result_ready.emit(*geometry, "")
        except Exception as exc:
            err_trace = traceback.format_exc()
            self.result_ready.emit(None, None, None, None, f"{exc}\n{err_trace}")


def probability_scale_factor(p_percent):
    """Ellipsoid scale factor enclosing ``p_percent`` probability (3D Gaussian)."""
    p = p_percent / 100.0
    if p <= 0 or p >= 1:
        return DEFAULT_SCALE_FACTOR

    def cdf(c):
        return math.erf(c / math.sqrt(2)) - math.sqrt(2 / math.pi) * c * math.exp(
            -(c**2) / 2
        )

    low, high = 0.0, 10.0
    for _ in range(50):
        mid = (low + high) / 2
        if cdf(mid) < p:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def _widget_scale_factor(widget):
    """Scale factor from the panel's probability spin box or legacy combo."""
    if widget is None:
        return DEFAULT_SCALE_FACTOR
    if hasattr(widget, "probability_spin"):
        return probability_scale_factor(widget.probability_spin.value())
    if hasattr(widget, "probability_combo"):
        prob_text = widget.probability_combo.currentText()
        try:
            match = re.search(r"\(([\d\.]+)\)", prob_text)
            if match:
                return float(match.group(1))
            match = re.search(r"([\d\.]+)", prob_text)
            return float(match.group(1)) if match else DEFAULT_SCALE_FACTOR
        except Exception:
            return DEFAULT_SCALE_FACTOR
    return DEFAULT_SCALE_FACTOR


def _fall_back_to_ball_and_stick(context, mw, message):
    context.show_status_message(message, 4000)
    if hasattr(mw, "view_3d_manager") and hasattr(mw.view_3d_manager, "set_3d_style"):
        mw.view_3d_manager.set_3d_style("ball_and_stick")


def _scene_settings(mw):
    """Background, lighting and ball-and-stick settings from the host."""
    settings = {}
    if hasattr(mw, "init_manager") and hasattr(mw.init_manager, "settings"):
        settings = mw.init_manager.settings
    return {
        "bg_color": settings.get("background_color", "#919191"),
        "lighting": settings.get("lighting_enabled", True),
        "light_intensity": settings.get("light_intensity", 1.2),
        "specular": settings.get("specular", 0.2),
        "specular_power": settings.get("specular_power", 20),
        "atom_scale": settings.get("ball_stick_atom_scale", 1.0),
        "resolution": settings.get("ball_stick_resolution", 16),
    }


def _collect_atoms_data(widget, mol):
    """Position, element and displacement tensor of each drawn atom."""
    atoms_data = []
    for index, atom in enumerate(widget.last_rendered_atoms):
        if index >= mol.GetNumAtoms():
            continue
        symbol = atom.element
        cov = atom_covariance(atom, widget.structure)

        has_cov = cov is not None and not np.allclose(cov, 0.0)
        if (
            has_cov
            and symbol == "H"
            and widget is not None
            and hasattr(widget, "fix_h_size")
            and widget.fix_h_size.isChecked()
        ):
            has_cov = False

        pos = list(mol.GetConformer().GetAtomPosition(index))
        atoms_data.append(
            {
                "element": symbol,
                "pos": pos,
                "cov": cov,
                "has_cov": has_cov,
            }
        )
    return atoms_data


def _ring_options(widget):
    """(show_rings, circle_color, circle_width) from the panel."""
    show_rings = True
    if widget is not None and hasattr(widget, "show_ellipsoid_rings"):
        show_rings = widget.show_ellipsoid_rings.isChecked()

    circle_color = "black"
    if widget is not None and hasattr(widget, "color_ellipsoid_rings"):
        circle_color = widget.color_ellipsoid_rings.property("color_hex")

    circle_width = 2
    if widget is not None and hasattr(widget, "ellipsoid_ring_width"):
        circle_width = widget.ellipsoid_ring_width.value()
    return show_rings, circle_color, circle_width


def _retire_previous_worker(mw):
    # Let native geometry operations unwind normally. The application's
    # finished receiver retains each superseded worker until run() returns.
    if hasattr(mw, "_ellipsoid_thread") and mw._ellipsoid_thread is not None:
        previous = mw._ellipsoid_thread
        mw._ellipsoid_thread = None
        try:
            previous.result_ready.disconnect()
        except Exception:
            pass
        previous.requestInterruption()
        previous_progress = getattr(previous, "_progress", None)
        if previous_progress is not None:
            try:
                previous_progress.close()
            except RuntimeError:
                pass


class _EllipsoidScene:
    """Everything needed to put finished ellipsoid meshes into the 3D view."""

    def __init__(self, mw, mol, widget, plotter, settings, col, rings, camera_state):
        self.mw = mw
        self.mol = mol
        self.widget = widget
        self.plotter = plotter
        self.settings = settings
        self.col = col
        _show_rings, self.circle_color, self.circle_width = rings
        self.camera_state = camera_state
        self.mesh_props = dict(
            smooth_shading=True,
            specular=settings["specular"],
            specular_power=settings["specular_power"],
            lighting=settings["lighting"],
        )

    def render_axes(self):
        mw = self.mw
        if hasattr(mw, "view_3d_manager") and hasattr(
            mw.view_3d_manager, "apply_3d_settings"
        ):
            try:
                mw.view_3d_manager.apply_3d_settings(redraw=False)
            except Exception:
                self.plotter.render()
        else:
            self.plotter.render()

    def apply_camera(self):
        if self.camera_state is not None:
            try:
                self.plotter.camera_position = self.camera_state
            except Exception as e:
                logging.debug("Failed to restore camera position: %s", e)
        else:
            try:
                self.plotter.reset_camera()
                if self.widget is not None:
                    self.widget._reset_camera_on_next_render = False
            except Exception as e:
                logging.debug("Failed to reset camera: %s", e)

    def _add_atom_mesh(self, mesh, name):
        if mesh is not None:
            self.plotter.add_mesh(
                mesh,
                scalars="colors",
                rgb=True,
                style="surface",
                opacity=1.0,
                name=name,
                **self.mesh_props,
            )

    def finalize(self, merged_ellipsoids, fallback_glyphs, h_glyphs, rings_mesh):
        plotter = self.plotter
        mw = self.mw
        plotter.clear()
        plotter.set_background(self.settings["bg_color"])
        if self.settings["lighting"]:
            import pyvista as pv

            light = pv.Light(
                position=(1, 1, 2),
                light_type="cameralight",
                intensity=self.settings["light_intensity"],
            )
            plotter.add_light(light)

        if hasattr(mw, "view_3d_manager"):
            vm = mw.view_3d_manager
            if not hasattr(vm, "_3d_color_map"):
                vm._3d_color_map = {}
            vm._3d_color_map.clear()
            for i, atom_color in enumerate(self.col):
                atom_rgb = [int(c * 255) for c in atom_color]
                vm._3d_color_map[f"atom_{i}"] = atom_rgb

            conf = self.mol.GetConformer()
            if hasattr(vm, "_add_3d_bond_cylinders"):
                vm._add_3d_bond_cylinders(
                    self.mol, conf, self.col, "ball_and_stick", self.mesh_props
                )

        self._add_atom_mesh(merged_ellipsoids, "cif_viewer_ellipsoids")
        self._add_atom_mesh(fallback_glyphs, "cif_viewer_fallback_atoms")
        self._add_atom_mesh(h_glyphs, "cif_viewer_h_atoms")

        if rings_mesh is not None:
            plotter.add_mesh(
                rings_mesh,
                color=self.circle_color,
                line_width=self.circle_width,
                name="cif_viewer_ellipsoid_rings",
                **self.mesh_props,
            )

        self.apply_camera()

        widget = self.widget
        if widget is not None and hasattr(widget, "render_overlays_only"):
            try:
                widget.render_overlays_only()
            except Exception as e:
                logging.debug("Failed to call render_overlays_only: %s", e)

        is_testing = "PYTEST_CURRENT_TEST" in os.environ
        if is_testing:
            self.render_axes()
        else:
            try:
                from PySide6.QtCore import QTimer

                QTimer.singleShot(50, self.render_axes)
            except Exception:
                self.render_axes()


def _start_ellipsoid_worker(mw, widget, scene, worker_args):
    progress = None
    if isinstance(widget, QWidget):
        try:
            progress = QProgressDialog(
                "Drawing thermal ellipsoids, please wait...", None, 0, 0, widget
            )
            progress.setWindowTitle("Drawing")
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.show()
            QApplication.processEvents()
        except Exception:
            progress = None

    def on_ready(merged_ellipsoids, fallback_glyphs, h_glyphs, rings_mesh, err_msg):
        # Disconnect cannot retract a result already queued for the GUI.
        if getattr(mw, "_ellipsoid_thread", None) is not worker:
            return
        if progress is not None:
            try:
                progress.close()
            except Exception:
                pass
        if err_msg:
            logging.error("Failed to generate ellipsoids in thread: %s", err_msg)
            return
        scene.finalize(merged_ellipsoids, fallback_glyphs, h_glyphs, rings_mesh)

    worker = EllipsoidWorkerThread(*worker_args)
    worker._progress = progress

    def on_finished():
        # result_ready is emitted before run() returns. Retain the
        # QThread until finished so its native thread is never deleted
        # while still running, including on the error-result path.
        if getattr(mw, "_ellipsoid_thread", None) is worker:
            mw._ellipsoid_thread = None
        worker.deleteLater()

    mw._ellipsoid_thread = worker
    connect_queued(
        worker.result_ready,
        on_ready,
        widget,
        (object, object, object, object, str),
        cleanup=(worker.finished,),
    )
    connect_queued(worker.finished, on_finished, cleanup=(worker.finished,))
    worker.start()


def draw_ellipsoid_model(context, mw, mol):
    """The "Thermal Ellipsoids" 3D style: ADP ellipsoids for a CIF Viewer structure."""
    if (
        mol is None
        or not hasattr(mol, "HasProp")
        or not mol.HasProp("_from_cif_viewer")
    ):
        _fall_back_to_ball_and_stick(
            context,
            mw,
            "Thermal Ellipsoids style is only available for CIF files opened via CIF Viewer.",
        )
        return

    plotter = getattr(mw, "plotter", None)
    if plotter is None and hasattr(mw, "view_3d_manager"):
        plotter = mw.view_3d_manager.plotter
    if plotter is None:
        return

    dock = context.get_window(WINDOW_ID)
    widget = dock.widget() if dock is not None else None

    has_adp = (
        widget is not None
        and getattr(widget, "structure", None) is not None
        and widget.structure.u_cart is not None
        and bool(getattr(widget, "last_rendered_atoms", None))
    )
    if not has_adp:
        _fall_back_to_ball_and_stick(
            context, mw, "No ADP data in current CIF. Falling back to Ball & Stick."
        )
        return

    is_headless = (
        os.environ.get("MOLEDITPY_HEADLESS") == "1"
        or os.environ.get("QT_QPA_PLATFORM") == "offscreen"
        or "PYTEST_CURRENT_TEST" in os.environ
    )
    use_threading = not is_headless and len(widget.last_rendered_atoms) > 100

    _retire_previous_worker(mw)

    should_restore_camera = not getattr(widget, "_reset_camera_on_next_render", False)
    camera_state = (
        getattr(plotter, "camera_position", None) if should_restore_camera else None
    )

    settings = _scene_settings(mw)
    scale_factor = _widget_scale_factor(widget)
    h_scale = 0.2
    if hasattr(widget, "h_scale_spin"):
        h_scale = widget.h_scale_spin.value() / 100.0

    CPK_COLORS = _cpk_colors()
    col = np.array(
        [CPK_COLORS.get(a.GetSymbol(), [0.5, 0.5, 0.5]) for a in mol.GetAtoms()]
    )
    atoms_data = _collect_atoms_data(widget, mol)
    rings = _ring_options(widget)
    show_rings, circle_color, circle_width = rings
    scene = _EllipsoidScene(
        mw, mol, widget, plotter, settings, col, rings, camera_state
    )

    if not use_threading:
        geometry = build_ellipsoid_geometry(
            atoms_data,
            col,
            settings["resolution"],
            scale_factor,
            h_scale,
            settings["atom_scale"],
            show_rings,
        )
        scene.finalize(*geometry)
        return

    _start_ellipsoid_worker(
        mw,
        widget,
        scene,
        (
            atoms_data,
            settings["resolution"],
            scale_factor,
            h_scale,
            settings["atom_scale"],
            col,
            show_rings,
            circle_color,
            circle_width,
        ),
    )


def _apply_hook(context, vm, orig_draw):
    if getattr(vm, "_cif_viewer_hooked", False):
        return

    def hooked_draw(self_vm, mol, *args, **kwargs):
        orig_draw(mol, *args, **kwargs)
        dock_widget = context.get_window(WINDOW_ID)
        if dock_widget is None or dock_widget.widget() is None:
            return
        w = dock_widget.widget()
        if (
            mol is None
            or not hasattr(mol, "HasProp")
            or not mol.HasProp("_from_cif_viewer")
        ):
            w.clear_view()
            return
        if getattr(w, "structure", None) is None or not dock_widget.isVisible():
            return
        if getattr(w, "_reset_camera_on_next_render", False):
            try:
                context.reset_3d_camera()
                w._reset_camera_on_next_render = False
            except Exception as e:
                logging.debug("Failed to reset camera in hooked_draw: %s", e)

        try:
            from PySide6.QtCore import QTimer

            QTimer.singleShot(50, w.render_overlays_only)
        except Exception as e:
            logging.debug("Failed to schedule render_overlays_only: %s", e)
            w.render_overlays_only()

    vm.draw_molecule_3d = types.MethodType(hooked_draw, vm)
    vm._cif_viewer_hooked = True


def _revert_hook(vm, orig_draw):
    if not getattr(vm, "_cif_viewer_hooked", False):
        return
    vm.draw_molecule_3d = orig_draw
    vm._cif_viewer_hooked = False


def _show_panel(context, file_path=None):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDockWidget

    from .viewer import CifViewerWidget

    main_window = context.get_main_window()

    def update_hook_state(visible):
        if main_window is not None and hasattr(main_window, "view_3d_manager"):
            vm = main_window.view_3d_manager
            if not hasattr(vm, "_orig_draw_molecule_3d"):
                vm._orig_draw_molecule_3d = vm.draw_molecule_3d
            if visible:
                _apply_hook(context, vm, vm._orig_draw_molecule_3d)
            else:
                _revert_hook(vm, vm._orig_draw_molecule_3d)

    dock = context.get_window(WINDOW_ID)
    if dock is None:
        dock = QDockWidget(f"CIF Viewer v{PLUGIN_VERSION}", main_window)
        dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        widget = CifViewerWidget(dock, context)
        dock.setWidget(widget)
        dock.visibilityChanged.connect(update_hook_state)

        if main_window is not None and hasattr(main_window, "addDockWidget"):
            main_window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        context.register_window(WINDOW_ID, dock)

        dock.show()
        dock.raise_()
        update_hook_state(dock.isVisible())
    else:
        widget = dock.widget()
        if file_path is None and dock.isVisible():
            dock.hide()
        else:
            dock.show()
            dock.raise_()
        update_hook_state(dock.isVisible())

    if file_path:
        widget.load_cif(file_path)


def _open_file(context, file_path):
    try:
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, lambda path=file_path: _show_panel(context, path))
    except Exception as e:
        logging.debug("Failed to schedule show_panel: %s", e)
        _show_panel(context, file_path)
    return True


def _handle_drop(context, file_path):
    if str(file_path).lower().endswith(".cif"):
        _open_file(context, file_path)
        return True
    return False


def _handle_reset(context):
    # File > New, or the host loading another file: the CIF is no longer
    # the document, so the panel and mw.moleditpy_cif_viewer let it go.
    dock = context.get_window(WINDOW_ID)
    if dock is not None and dock.widget() is not None:
        dock.widget().unload()


def initialize(context):
    context.add_menu_action("View/CIF Viewer Panel", lambda: _show_panel(context))

    context.register_file_opener(
        ".cif", lambda file_path: _open_file(context, file_path), priority=20
    )
    context.register_drop_handler(
        lambda file_path: _handle_drop(context, file_path), priority=20
    )
    context.register_document_reset_handler(lambda: _handle_reset(context))
    context.register_3d_style(
        "Thermal Ellipsoids", lambda mw, mol: draw_ellipsoid_model(context, mw, mol)
    )

    from .api import install as install_api

    install_api(context.get_main_window(), context, WINDOW_ID)
