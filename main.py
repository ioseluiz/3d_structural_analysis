import sys
import numpy as np
import math
import json
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QDockWidget, QPushButton, QLabel, 
                             QCheckBox, QTabWidget, QTableWidget, QTableWidgetItem,
                             QHeaderView, QMessageBox, QLineEdit, QFormLayout, QGroupBox, 
                             QFrame, QComboBox, QDialog, QStackedWidget, QFileDialog, 
                             QSplitter, QAction, QMenu, QDoubleSpinBox)
from PyQt5.QtCore import Qt, QBuffer, QIODevice
from PyQt5.QtGui import QTextDocument, QImage, QPainter, QIcon
from PyQt5.QtPrintSupport import QPrinter

from view_gl import StructuralGLWidget

# --- ESTILOS VISUALES (CSS) ---
STYLE_SHEET = """
QMainWindow {
    background-color: #f5f5f5;
}
QGroupBox {
    font-weight: bold;
    border: 1px solid #dcdcdc;
    border-radius: 5px;
    margin-top: 10px;
    background-color: white;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top center;
    padding: 0 5px;
    color: #1976D2; /* Azul Acento */
}
QPushButton {
    background-color: #e0e0e0;
    border: 1px solid #ccc;
    border-radius: 4px;
    padding: 6px 12px;
    font-weight: bold;
    color: #333;
}
QPushButton:hover {
    background-color: #d5d5d5;
    border-color: #bbb;
}
QPushButton:pressed {
    background-color: #cccccc;
}
/* Botón de Acción Principal */
QPushButton[class="action"] {
    background-color: #2196F3;
    color: white;
    border: none;
}
QPushButton[class="action"]:hover {
    background-color: #1976D2;
}
QLineEdit, QComboBox, QDoubleSpinBox {
    padding: 5px;
    border: 1px solid #ccc;
    border-radius: 3px;
    background-color: white;
}
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #2196F3;
}
QTableWidget {
    border: 1px solid #ccc;
    gridline-color: #f0f0f0;
    background-color: white;
    alternate-background-color: #f9f9f9;
}
QHeaderView::section {
    background-color: #2196F3;
    color: white;
    padding: 5px;
    border: none;
    border-right: 1px solid #1976D2;
}
QTabBar::tab {
    background: #e0e0e0;
    padding: 8px 16px;
    margin-right: 2px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    color: #555;
}
QTabBar::tab:selected {
    background: white;
    border-bottom: 3px solid #2196F3;
    color: #1976D2;
}
QStatusBar {
    background-color: #333;
    color: white;
}
"""

try:
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    from model import StructuralModel
    OPENSEES_AVAILABLE = True
except ImportError:
    OPENSEES_AVAILABLE = False
    class StructuralModel:
        def __init__(self): self.nodes={}; self.elements={}; self.load_cases={"DEAD":None}; self.combinations={}; self.sections={}; self.units="US"; self.raw_results={}
        def reset(self): pass
        def set_units(self, u): self.units=u
        def add_node(self, *args): pass
        def remove_node(self, *args): pass
        def add_element(self, *args): pass
        def remove_element(self, *args): pass
        def set_restraint(self, *args): pass
        def add_nodal_load(self, *args): pass
        def add_distributed_load(self, *args): pass
        def add_section(self, *args): pass
        def remove_section(self, *args): pass
        def add_load_case(self, *args): pass
        def remove_load_case(self, *args): pass
        def add_combination(self, *args): pass
        def set_active_result(self, *args): pass
        def get_element_distributed_load(self, *args): return [0,0,0]

class DetailDialog(QDialog):
    def __init__(self, element, model, result_name, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Detalle Elemento ID: {element.id} ({result_name})")
        self.resize(1000, 900)
        layout = QVBoxLayout()
        self.setLayout(layout)
        if not MATPLOTLIB_AVAILABLE:
            layout.addWidget(QLabel("Matplotlib no instalado."))
            return
        self.figure = plt.figure()
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)
        self.plot_diagrams(element, model, result_name)

    def get_local_displacements(self, el):
        # Obtener vectores geométricos (similares a view_gl)
        ni, nj = el.node_i, el.node_j
        p1 = np.array([ni.x, ni.y, ni.z])
        p2 = np.array([nj.x, nj.y, nj.z])
        vec_x = p2 - p1
        L = np.linalg.norm(vec_x)
        if L < 1e-6: return np.zeros(6), np.zeros(6), L, 1.0, 1e-4
        vec_x /= L
        
        # Referencia para vector Z local (Coincidente con model.py)
        if abs(vec_x[0]) < 1e-4 and abs(vec_x[2]) < 1e-4: ref = np.array([1.0, 0.0, 0.0]) # Vertical
        else: ref = np.array([0.0, 0.0, 1.0]) # Horizontal/Otro
        
        vec_z = np.cross(vec_x, ref); norm_z = np.linalg.norm(vec_z)
        if norm_z > 1e-6: vec_z /= norm_z
        else: vec_z = np.array([0.0, 1.0, 0.0])
        vec_y = np.cross(vec_z, vec_x)
        
        # Matriz de Transformación T (Global a Local)
        # T es 3x3 para vectores. R_g = T^T * R_l? No, U_l = T * U_g
        # T = [vx, vy, vz] (filas)
        T = np.vstack([vec_x, vec_y, vec_z])
        
        # Desplazamientos Globales
        u_g_i = np.array(ni.disp[:3]); r_g_i = np.array(ni.disp[3:])
        u_g_j = np.array(nj.disp[:3]); r_g_j = np.array(nj.disp[3:])
        
        # Locales
        u_l_i = T @ u_g_i; r_l_i = T @ r_g_i
        u_l_j = T @ u_g_j; r_l_j = T @ r_g_j
        
        # Concatenar [dx, dy, dz, rx, ry, rz] local
        d_local_i = np.concatenate((u_l_i, r_l_i))
        d_local_j = np.concatenate((u_l_j, r_l_j))
        
        return d_local_i, d_local_j, L

    def plot_diagrams(self, el, model, result_name):
        w = model.get_element_distributed_load(el.id, result_name)
        wx, wy, wz = w[0], w[1], w[2]
        
        # Datos Geométricos y Desplazamientos
        d_i, d_j, L = self.get_local_displacements(el)
        
        # Propiedades Sección para deformación (Rigidez)
        sect = model.sections.get(el.section_name)
        # Unidades para E, I
        fact_E = 10000.0 if model.units == "SI" else 144.0 # kg/cm2->kg/m2 o ksi->ksf
        fact_I = 1e-8 if model.units == "SI" else 1.0/20736.0 # cm4->m4 o in4->ft4
        E = (sect.E * fact_E) if sect else 1e9
        Iz = (sect.Iz * fact_I) if sect else 1e-4

        x = np.linspace(0, L, 100)
        f = el.forces # [Px_i, Vy_i, Vz_i, Tx_i, My_i, Mz_i, ...]

        # --- CÁLCULOS ---
        
        # 1. Axial
        P_i = f[0]; axial = P_i + wx * x
        
        # 2. Cortante Vy
        Vy_i = f[1]; shear_y = Vy_i + wy * x
        
        # 3. Momento Mz
        Mz_i = f[5]; moment_z = Mz_i + Vy_i * x + (wy * x**2) / 2.0
        
        # 4. Deformación (Deflexión v en eje Y local)
        # Interpolación Hermite para v (usa v_i, v_j, theta_z_i, theta_z_j)
        # v local es índice 1, theta_z local es índice 5
        v_i = d_i[1]; v_j = d_j[1]
        th_i = d_i[5]; th_j = d_j[5]
        
        xi = x / L
        N1 = 1 - 3*xi**2 + 2*xi**3
        N2 = L * (xi - 2*xi**2 + xi**3)
        N3 = 3*xi**2 - 2*xi**3
        N4 = L * (-xi**2 + xi**3)
        
        v_hermite = N1*v_i + N2*th_i + N3*v_j + N4*th_j
        
        # Solución particular para carga distribuida uniforme (viga bi-empotrada)
        # v_p = (w * x^2 * (L-x)^2) / (24 * EI)
        # Signo w: Si wy es positivo (hacia +y), deflexión es positiva.
        v_part = (wy * x**2 * (L-x)**2) / (24 * E * Iz)
        deflection = v_hermite + v_part
        
        # --- UNIDADES PARA ETIQUETAS ---
        if model.units == "SI":
            u_len = "m"; u_force = "kg"; u_mom = "kg-m"; u_def = "cm"
            def_factor = 100.0 # m -> cm
        else:
            u_len = "ft"; u_force = "kips"; u_mom = "k-ft"; u_def = "in"
            def_factor = 12.0 # ft -> in
        
        deflection_plot = deflection * def_factor

        # --- ESTADÍSTICAS ---
        def get_stats(arr):
            mx, mn = np.max(arr), np.min(arr)
            def fmt(v):
                if abs(v) > 0 and abs(v) < 0.001: return f"{v:.4e}"
                return f"{v:.4f}"
            return f"Max(+): {fmt(mx)} | Max(-): {fmt(mn)}"

        # --- GRAFICAR ---
        # 1. Axial
        ax1 = self.figure.add_subplot(411)
        ax1.plot(x, axial, 'b-')
        ax1.fill_between(x, axial, alpha=0.1, color='b')
        ax1.set_ylabel(f"Axial ({u_force})")
        ax1.set_title(f"Axial - {get_stats(axial)}")
        ax1.grid(True)
        
        # 2. Cortante
        ax2 = self.figure.add_subplot(412)
        ax2.plot(x, shear_y, 'g-')
        ax2.fill_between(x, shear_y, alpha=0.1, color='g')
        ax2.set_ylabel(f"Cortante ({u_force})")
        ax2.set_title(f"Cortante - {get_stats(shear_y)}")
        ax2.grid(True)

        # 3. Momento
        ax3 = self.figure.add_subplot(413)
        ax3.plot(x, moment_z, 'r-')
        ax3.fill_between(x, moment_z, alpha=0.1, color='r')
        ax3.set_ylabel(f"Momento ({u_mom})")
        ax3.set_title(f"Momento - {get_stats(moment_z)}")
        ax3.grid(True); ax3.invert_yaxis()
        
        # 4. Deformación
        ax4 = self.figure.add_subplot(414)
        ax4.plot(x, deflection_plot, 'm-') # Magenta
        ax4.fill_between(x, deflection_plot, alpha=0.1, color='m')
        ax4.set_ylabel(f"Deflexión ({u_def})")
        ax4.set_xlabel(f"Longitud ({u_len})")
        ax4.set_title(f"Deformada - {get_stats(deflection_plot)}")
        ax4.grid(True)

        self.figure.tight_layout()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PyStruct3D - Análisis Estructural (Modo Edición)")
        self.resize(1400, 900)
        self.setStyleSheet(STYLE_SHEET)
        
        self.aisc_db = {
            "W14X90": {"A": 26.5, "Iy": 362.0, "Iz": 999.0, "J": 4.06},
            "W18X50": {"A": 14.7, "Iy": 40.1, "Iz": 800.0, "J": 1.24},
            "W24X55": {"A": 16.2, "Iy": 29.1, "Iz": 1350.0, "J": 1.35},
            "W12X65": {"A": 19.1, "Iy": 174.0, "Iz": 533.0, "J": 2.18},
            "W10X49": {"A": 14.4, "Iy": 93.4, "Iz": 272.0, "J": 1.39},
            "W8X31":  {"A": 9.13, "Iy": 37.1, "Iz": 110.0, "J": 0.53}
        }

        self.model = StructuralModel()
        self.gl_widget = StructuralGLWidget()
        if OPENSEES_AVAILABLE: self.gl_widget.set_model(self.model)
        self.setCentralWidget(self.gl_widget)
        
        self.create_menu_bar()
        self.create_input_dock()
        self.create_view_dock()
        self.create_status_bar()
        
        # Inicializar encabezados correctos
        self.update_table_headers()
        
        if not OPENSEES_AVAILABLE: QMessageBox.critical(self, "Error", "OpenSees no detectado.")

    def create_menu_bar(self):
        menubar = self.menuBar()
        file_menu = menubar.addMenu('&Archivo')
        save_action = QAction('Guardar Proyecto...', self); save_action.setShortcut('Ctrl+S'); save_action.triggered.connect(self.save_project_dialog); file_menu.addAction(save_action)
        load_action = QAction('Cargar Proyecto...', self); load_action.setShortcut('Ctrl+O'); load_action.triggered.connect(self.load_project_dialog); file_menu.addAction(load_action)
        file_menu.addSeparator()
        test_action = QAction('Cargar Caso Prueba (Voladizo)', self); test_action.triggered.connect(self.load_test_case_cantilever); file_menu.addAction(test_action)
        file_menu.addSeparator()
        exit_action = QAction('Salir', self); exit_action.triggered.connect(self.close); file_menu.addAction(exit_action)

    def create_status_bar(self):
        self.status_bar = self.statusBar()
        self.status_msg = QLabel("Listo")
        # Copyright Multilínea y Centrado
        self.copyright_msg = QLabel("© Ing. José Luis Muñoz 2025\nTodos los derechos reservados")
        self.copyright_msg.setAlignment(Qt.AlignCenter)
        self.copyright_msg.setStyleSheet("color: #ffffff; font-size: 11px; padding: 5px; font-weight: bold;")
        
        # Opción B: Centrado en el status bar (Usando widgets vacíos a los lados)
        dummy = QWidget(); dummy.setSizePolicy(1|4, 1|4) # Expand
        self.status_bar.addWidget(self.status_msg)
        self.status_bar.addWidget(dummy, 1) # Espaciador
        self.status_bar.addWidget(self.copyright_msg, 2) # Centro (aprox)
        self.status_bar.addWidget(QWidget(), 1) # Espaciador

    def create_view_dock(self):
        dock = QDockWidget("Vista", self); dock.setAllowedAreas(Qt.RightDockWidgetArea); w = QWidget(); l = QVBoxLayout()
        l.addWidget(QLabel("<b>Unidades:</b>")); self.combo_units = QComboBox(); self.combo_units.addItems(["US (ft, kips, in, ksi)", "SI (m, kg, cm, kg/cm2)"]); self.combo_units.currentIndexChanged.connect(self.change_units); l.addWidget(self.combo_units)
        l.addSpacing(10); l.addWidget(QLabel("<b>Modo de Cámara:</b>")); self.combo_view = QComboBox(); self.combo_view.addItems(["3D Perspectiva", "Planta (XY)", "Elevación Frontal (XZ)", "Elevación Lateral (YZ)"]); self.combo_view.currentIndexChanged.connect(self.change_view_mode); l.addWidget(self.combo_view)
        l.addSpacing(10); l.addWidget(QLabel("<b>Visualización:</b>"))
        def add_chk(text, attr, default=False):
            chk = QCheckBox(text); chk.setChecked(default); chk.toggled.connect(lambda c: setattr(self.gl_widget, attr, c) or self.gl_widget.update()); l.addWidget(chk); return chk
        add_chk("Mostrar Deformada", 'show_deformed', False)
        
        # --- NUEVO CONTROL DE ESCALA (10000 por defecto) ---
        hb_scale = QHBoxLayout()
        hb_scale.addWidget(QLabel("Escala Deformada:"))
        self.spin_def_scale = QDoubleSpinBox()
        self.spin_def_scale.setRange(0.0, 1000000.0)
        self.spin_def_scale.setValue(10000.0) # <--- CAMBIO A 10000
        self.spin_def_scale.valueChanged.connect(self.update_deform_scale)
        hb_scale.addWidget(self.spin_def_scale)
        l.addLayout(hb_scale)
        
        add_chk("Mostrar IDs Nodos", 'show_node_ids', True); add_chk("Mostrar IDs Elementos", 'show_frame_ids', True); add_chk("Mostrar Cargas", 'show_loads', True); add_chk("Mostrar Ejes Globales", 'show_global_axes', True) 
        l.addSpacing(10); l.addWidget(QLabel("<b>Diagramas:</b>"))
        add_chk("Momento Mz (Rojo)", 'show_moment_mz', False); add_chk("Momento My (Cyan)", 'show_moment_my', False); add_chk("Cortante Vy (Verde)", 'show_shear_vy', False); add_chk("Axial P (Azul)", 'show_axial', False)
        l.addSpacing(10); btn_reset = QPushButton("Resetear Cámara"); btn_reset.clicked.connect(self.reset_camera); l.addWidget(btn_reset); l.addStretch(); w.setLayout(l); dock.setWidget(w); self.addDockWidget(Qt.RightDockWidgetArea, dock)

    def change_units(self, index):
        unit_sys = "US" if index == 0 else "SI"; self.model.set_units(unit_sys); self.update_section_labels(unit_sys)
        # Actualizar headers de todas las tablas
        self.update_table_headers()
        self.status_msg.setText(f"Unidades cambiadas a {unit_sys}")
        QMessageBox.information(self, "Unidades Cambiadas", f"Sistema: {unit_sys}\nNota: Los valores existentes no se convierten automáticamente.")

    def update_table_headers(self):
        """Actualiza los encabezados de las tablas con las unidades actuales"""
        is_si = (self.model.units == "SI")
        # Unidades Strings
        u_len = "m" if is_si else "ft"
        u_f = "kg" if is_si else "kips"
        u_m = "kg-m" if is_si else "k-ft"
        u_sec_dim = "cm" if is_si else "in"
        u_sec_area = "cm2" if is_si else "in2"
        u_sec_iner = "cm4" if is_si else "in4"
        u_sec_mod = "kg/cm2" if is_si else "ksi"
        u_dist = "kg/m" if is_si else "k/ft"
        
        # 1. Nodos
        self.t_nodes.setHorizontalHeaderLabels(["ID", f"X ({u_len})", f"Y ({u_len})", f"Z ({u_len})"])
        
        # 2. Secciones
        self.t_sects.setHorizontalHeaderLabels(["Nom", f"E ({u_sec_mod})", f"G ({u_sec_mod})", 
                                                f"A ({u_sec_area})", f"J ({u_sec_iner})", 
                                                f"Iy ({u_sec_iner})", f"Iz ({u_sec_iner})"])
        
        # 3. Cargas Nodales
        self.t_nloads.setHorizontalHeaderLabels(["N", f"Fx ({u_f})", f"Fy ({u_f})", f"Fz ({u_f})"])
        
        # 4. Cargas Distribuidas
        self.t_dloads.setHorizontalHeaderLabels(["E", f"Wy ({u_dist})", f"Wz ({u_dist})", f"Wx ({u_dist})"])
        
        # 5. Resultados
        self.t_res.setHorizontalHeaderLabels(["Nodo", f"Dx ({u_len})", f"Dy ({u_len})", f"Dz ({u_len})"])
        self.t_reac.setHorizontalHeaderLabels(["Nodo", f"Rx ({u_f})", f"Ry ({u_f})", f"Rz ({u_f})", 
                                               f"Mx ({u_m})", f"My ({u_m})", f"Mz ({u_m})"])
        self.t_forces.setHorizontalHeaderLabels(["Elem", f"P_i ({u_f})", f"Vy_i ({u_f})", f"Mz_i ({u_m})", 
                                                 f"P_j ({u_f})", f"Vy_j ({u_f})", f"Mz_j ({u_m})"])

    def change_view_mode(self, index):
        modes = ['3D', 'XY', 'XZ', 'YZ']; self.gl_widget.set_view_mode(modes[index]) if index < len(modes) else None
    def reset_camera(self): self.gl_widget.set_view_mode(self.gl_widget.view_mode)
    
    def update_deform_scale(self, val):
        self.gl_widget.set_deform_scale(val)

    def create_input_dock(self):
        self.dock_input = QDockWidget("Datos del Modelo", self); self.dock_input.setAllowedAreas(Qt.LeftDockWidgetArea); self.dock_input.setMinimumWidth(500); self.tabs = QTabWidget()
        self.tab_nodes = QWidget(); self.setup_nodes_tab()
        self.tab_sections = QWidget(); self.setup_sections_tab() 
        self.tab_elems = QWidget(); self.setup_elems_tab()
        self.tab_supp = QWidget(); self.setup_supports_tab()
        self.tab_cases = QWidget(); self.setup_cases_combos_tab()
        self.tab_loads = QWidget(); self.setup_loads_tab() 
        self.tab_results = QWidget(); self.setup_results_tab()
        self.tabs.addTab(self.tab_nodes, "Nodos"); self.tabs.addTab(self.tab_sections, "Secciones"); self.tabs.addTab(self.tab_elems, "Elems"); self.tabs.addTab(self.tab_supp, "Apoyos"); self.tabs.addTab(self.tab_cases, "Casos/Combos"); self.tabs.addTab(self.tab_loads, "Cargas"); self.tabs.addTab(self.tab_results, "Resultados")
        self.dock_input.setWidget(self.tabs); self.addDockWidget(Qt.LeftDockWidgetArea, self.dock_input)
    
    def save_project_dialog(self):
        filename, _ = QFileDialog.getSaveFileName(self, "Guardar Proyecto", "", "JSON Files (*.json)")
        if not filename: return
        try:
            data = {"units": self.model.units, "nodes": {nid: {"x": n.x, "y": n.y, "z": n.z, "restraints": n.restraints} for nid, n in self.model.nodes.items()}, "sections": {name: {"E": s.E, "G": s.G, "A": s.A, "J": s.J, "Iy": s.Iy, "Iz": s.Iz} for name, s in self.model.sections.items()}, "elements": {eid: {"i": el.node_i.id, "j": el.node_j.id, "sec": el.section_name} for eid, el in self.model.elements.items()}, "load_cases": {}, "combinations": self.model.combinations}
            for name, case in self.model.load_cases.items():
                nl = [{"id": l.node_id, "fx": l.fx, "fy": l.fy, "fz": l.fz, "mx": l.mx, "my": l.my, "mz": l.mz} for l in case.nodal_loads]
                dl = [{"id": l.element_id, "wx": l.wx, "wy": l.wy, "wz": l.wz} for l in case.distributed_loads]
                data["load_cases"][name] = {"nodal": nl, "dist": dl}
            with open(filename, 'w') as f: json.dump(data, f, indent=4)
            self.status_msg.setText(f"Proyecto guardado: {filename}"); QMessageBox.information(self, "Guardar", "Proyecto guardado exitosamente.")
        except Exception as e: QMessageBox.critical(self, "Error al Guardar", str(e))

    def load_project_dialog(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Cargar Proyecto", "", "JSON Files (*.json)")
        if not filename: return
        try:
            with open(filename, 'r') as f: data = json.load(f)
            self.model.reset(); self.model.set_units(data.get("units", "US"))
            for nid, n in data["nodes"].items(): self.model.add_node(int(nid), n["x"], n["y"], n["z"]); self.model.set_restraint(int(nid), n["restraints"])
            for name, s in data["sections"].items(): self.model.add_section(name, s["E"], s["G"], s["A"], s["J"], s["Iy"], s["Iz"])
            for eid, el in data["elements"].items(): self.model.add_element(int(eid), el["i"], el["j"], el["sec"])
            for name, content in data["load_cases"].items():
                self.model.add_load_case(name)
                for l in content["nodal"]: self.model.add_nodal_load(name, l["id"], l["fx"], l["fy"], l["fz"], l["mx"], l["my"], l["mz"])
                for l in content["dist"]: self.model.add_distributed_load(name, l["id"], l["wx"], l["wy"], l["wz"])
            for name, factors in data["combinations"].items(): self.model.add_combination(name, factors)
            self.refresh_all_ui(); self.status_msg.setText(f"Proyecto cargado: {filename}")
        except Exception as e: QMessageBox.critical(self, "Error al Cargar", f"Archivo corrupto o incompatible.\n{e}")

    def load_test_case_cantilever(self):
        try:
            self.model.reset(); self.model.set_units("SI")
            self.model.add_section("VigaTest", 250000, 100000, 1500, 100000, 112500, 312500)
            self.model.add_node(1, 0, 0, 0); self.model.add_node(2, 4, 0, 0)
            self.model.add_element(1, 1, 2, "VigaTest"); self.model.set_restraint(1, [1, 1, 1, 1, 1, 1])
            self.model.add_load_case("TEST"); self.model.add_nodal_load("TEST", 2, 0, -1000, 0, 0, 0, 0)
            self.refresh_all_ui()
            QMessageBox.information(self, "Caso de Prueba Cargado", "Viga en Voladizo cargada.\nL=4m, P=-1000kg (Vertical).")
        except Exception as e: QMessageBox.critical(self, "Error", f"No se pudo cargar: {e}")

    def refresh_all_ui(self):
        idx_unit = 0 if self.model.units == "US" else 1; self.combo_units.setCurrentIndex(idx_unit); self.update_section_labels(self.model.units)
        # Update headers immediately
        self.update_table_headers()
        self.update_node_tbl(); self.update_section_tbl(); self.update_elem_tbl(); self.update_elem_combo(); self.update_supp_tbl()
        self.refresh_cases_combos_ui(); self.update_load_case_combo(); self.on_load_case_changed()
        self.t_res.setRowCount(0); self.t_reac.setRowCount(0); self.t_forces.setRowCount(0); self.gl_widget.update()

    # --- PESTAÑAS ---
    def setup_nodes_tab(self):
        l = QVBoxLayout(); f = QHBoxLayout(); self.n_id = QLineEdit(); self.n_id.setPlaceholderText("ID"); self.n_x = QLineEdit(); self.n_x.setPlaceholderText("X"); self.n_y = QLineEdit(); self.n_y.setPlaceholderText("Y"); self.n_z = QLineEdit(); self.n_z.setPlaceholderText("Z"); b1 = QPushButton("+"); b1.clicked.connect(self.add_node); b2 = QPushButton("Del"); b2.clicked.connect(self.delete_node); f.addWidget(self.n_id); f.addWidget(self.n_x); f.addWidget(self.n_y); f.addWidget(self.n_z); f.addWidget(b1); f.addWidget(b2); l.addLayout(f); self.t_nodes = QTableWidget(0,4); l.addWidget(self.t_nodes); self.tab_nodes.setLayout(l)
    def add_node(self): 
        try: self.model.add_node(int(self.n_id.text()), float(self.n_x.text()), float(self.n_y.text()), float(self.n_z.text())); self.update_node_tbl(); self.gl_widget.update()
        except: pass
    def delete_node(self): 
        try: self.model.remove_node(int(self.n_id.text())); self.update_node_tbl(); self.update_elem_tbl(); self.gl_widget.update() 
        except: pass
    def update_node_tbl(self):
        self.t_nodes.setRowCount(0); 
        for nid, n in self.model.nodes.items(): r=self.t_nodes.rowCount(); self.t_nodes.insertRow(r); self.t_nodes.setItem(r,0,QTableWidgetItem(str(nid))); self.t_nodes.setItem(r,1,QTableWidgetItem(str(n.x))); self.t_nodes.setItem(r,2,QTableWidgetItem(str(n.y))); self.t_nodes.setItem(r,3,QTableWidgetItem(str(n.z)))

    def setup_sections_tab(self):
        l=QVBoxLayout(); ft=QFormLayout(); self.sec_name=QLineEdit(); self.sec_type=QComboBox(); self.sec_type.addItems(["General", "Concreto", "AISC"]); self.sec_type.currentIndexChanged.connect(self.on_sect_type_changed); ft.addRow("Nombre", self.sec_name); ft.addRow("Tipo", self.sec_type); l.addLayout(ft)
        self.stack_sect = QStackedWidget(); p1=QWidget(); f1=QFormLayout(); self.gen_E=QLineEdit("29000"); self.gen_G=QLineEdit("11200"); self.gen_A=QLineEdit("10"); self.gen_J=QLineEdit("100"); self.gen_Iy=QLineEdit("100"); self.gen_Iz=QLineEdit("100"); self.lbl_E=QLabel("E"); self.lbl_G=QLabel("G"); self.lbl_A=QLabel("A"); self.lbl_J=QLabel("J"); self.lbl_Iy=QLabel("Iy"); self.lbl_Iz=QLabel("Iz"); f1.addRow(self.lbl_E, self.gen_E); f1.addRow(self.lbl_G, self.gen_G); f1.addRow(self.lbl_A, self.gen_A); f1.addRow(self.lbl_J, self.gen_J); f1.addRow(self.lbl_Iy, self.gen_Iy); f1.addRow(self.lbl_Iz, self.gen_Iz); p1.setLayout(f1); self.stack_sect.addWidget(p1)
        p2=QWidget(); f2=QFormLayout(); self.conc_b=QLineEdit("12"); self.conc_h=QLineEdit("18"); self.conc_E=QLineEdit("3600"); self.conc_nu=QLineEdit("0.2"); self.lbl_conc_dim=QLabel("Dims"); self.lbl_conc_E=QLabel("E"); f2.addRow("b", self.conc_b); f2.addRow("h", self.conc_h); f2.addRow(self.lbl_conc_E, self.conc_E); f2.addRow("v", self.conc_nu); p2.setLayout(f2); self.stack_sect.addWidget(p2)
        p3=QWidget(); f3=QFormLayout(); self.aisc_combo=QComboBox(); self.aisc_combo.addItems(list(self.aisc_db.keys())); f3.addRow("Perfil", self.aisc_combo); p3.setLayout(f3); self.stack_sect.addWidget(p3); l.addWidget(self.stack_sect)
        b=QHBoxLayout(); b1=QPushButton("Agregar"); b1.clicked.connect(self.add_section_smart); b2=QPushButton("Borrar"); b2.clicked.connect(self.delete_section); b.addWidget(b1); b.addWidget(b2); l.addLayout(b)
        self.t_sects=QTableWidget(0,7); l.addWidget(self.t_sects); self.tab_sections.setLayout(l); self.update_section_tbl()
    def update_section_labels(self, u): pass 
    def on_sect_type_changed(self, i): self.stack_sect.setCurrentIndex(i)
    def add_section_smart(self):
        try: 
            nm=self.sec_name.text(); idx=self.stack_sect.currentIndex(); issi=(self.model.units=="SI")
            if not nm and idx!=2: return
            if idx==0: self.model.add_section(nm, float(self.gen_E.text()), float(self.gen_G.text()), float(self.gen_A.text()), float(self.gen_J.text()), float(self.gen_Iy.text()), float(self.gen_Iz.text()))
            elif idx==1: 
                b,h,E,v=float(self.conc_b.text()), float(self.conc_h.text()), float(self.conc_E.text()), float(self.conc_nu.text())
                self.model.add_section(nm, E, E/(2*(1+v)), b*h, 0.1*b*h**3, h*b**3/12, b*h**3/12) # J aprox simplification
            elif idx==2:
                prof=self.aisc_combo.currentText(); p=self.aisc_db[prof]; nm=nm if nm else prof
                E,G,A,J,Iy,Iz=29000,11200,p["A"],p["J"],p["Iy"],p["Iz"]
                if issi: E*=70.3; G*=70.3; A*=6.45; J*=41.6; Iy*=41.6; Iz*=41.6 # Approx conversion
                self.model.add_section(nm, E,G,A,J,Iy,Iz)
            self.update_section_tbl(); self.update_elem_combo()
        except: pass
    def delete_section(self): r=self.t_sects.currentRow(); self.model.remove_section(self.t_sects.item(r,0).text()) if r>=0 else None; self.update_section_tbl(); self.update_elem_combo()
    def update_section_tbl(self): 
        self.t_sects.setRowCount(0); 
        for n,s in self.model.sections.items(): r=self.t_sects.rowCount(); self.t_sects.insertRow(r); self.t_sects.setItem(r,0,QTableWidgetItem(s.name)); self.t_sects.setItem(r,1,QTableWidgetItem(str(s.E)))

    def setup_elems_tab(self):
        l=QVBoxLayout(); f=QHBoxLayout(); self.e_id=QLineEdit(); self.e_ni=QLineEdit(); self.e_nj=QLineEdit(); self.e_sect=QComboBox(); self.update_elem_combo(); b1=QPushButton("+"); b1.clicked.connect(self.add_elem); b2=QPushButton("Del"); b2.clicked.connect(self.delete_elem); f.addWidget(self.e_id); f.addWidget(self.e_ni); f.addWidget(self.e_nj); f.addWidget(self.e_sect); l.addLayout(f); l.addWidget(b1); l.addWidget(b2); self.t_elems=QTableWidget(0,4); l.addWidget(self.t_elems); self.tab_elems.setLayout(l)
    def update_elem_combo(self): self.e_sect.clear(); self.e_sect.addItems(list(self.model.sections.keys()))
    def add_elem(self): 
        try: self.model.add_element(int(self.e_id.text()), int(self.e_ni.text()), int(self.e_nj.text()), self.e_sect.currentText()); self.update_elem_tbl(); self.gl_widget.update()
        except: pass
    def delete_elem(self): 
        try: self.model.remove_element(int(self.e_id.text())); self.update_elem_tbl(); self.gl_widget.update()
        except: pass
    def update_elem_tbl(self): 
        self.t_elems.setRowCount(0); 
        for i,e in self.model.elements.items(): r=self.t_elems.rowCount(); self.t_elems.insertRow(r); self.t_elems.setItem(r,0,QTableWidgetItem(str(i))); self.t_elems.setItem(r,1,QTableWidgetItem(str(e.node_i.id))); self.t_elems.setItem(r,2,QTableWidgetItem(str(e.node_j.id))); self.t_elems.setItem(r,3,QTableWidgetItem(e.section_name))

    def setup_supports_tab(self):
        l=QVBoxLayout(); h=QHBoxLayout(); self.s_nid=QLineEdit(); b1=QPushButton("Set"); b1.clicked.connect(self.add_supp); b2=QPushButton("Del"); b2.clicked.connect(self.delete_supp); h.addWidget(self.s_nid); h.addWidget(b1); h.addWidget(b2); l.addLayout(h); self.chk_s=[QCheckBox(t) for t in ["Fx","Fy","Fz","Mx","My","Mz"]]; g=QHBoxLayout(); [g.addWidget(c) for c in self.chk_s]; l.addLayout(g); self.t_supp=QTableWidget(0,2); l.addWidget(self.t_supp); self.tab_supp.setLayout(l)
    def add_supp(self): self.model.set_restraint(int(self.s_nid.text()), [1 if c.isChecked() else 0 for c in self.chk_s]) if self.s_nid.text() else None; self.update_supp_tbl(); self.gl_widget.update()
    def delete_supp(self): self.model.set_restraint(int(self.s_nid.text()), [0]*6) if self.s_nid.text() else None; self.update_supp_tbl(); self.gl_widget.update()
    def update_supp_tbl(self): self.t_supp.setRowCount(0); [self.t_supp.insertRow(self.t_supp.rowCount()) or self.t_supp.setItem(self.t_supp.rowCount()-1,0,QTableWidgetItem(str(n))) or self.t_supp.setItem(self.t_supp.rowCount()-1,1,QTableWidgetItem(str(obj.restraints))) for n,obj in self.model.nodes.items() if any(obj.restraints)]

    def setup_cases_combos_tab(self):
        layout = QVBoxLayout()
        
        # Cases
        gb_cases = QGroupBox("Casos de Carga")
        vb_cases = QVBoxLayout()
        hb_add = QHBoxLayout()
        self.txt_case_name = QLineEdit(); self.txt_case_name.setPlaceholderText("Nombre del Caso")
        btn_add = QPushButton("Crear Caso"); btn_add.clicked.connect(self.add_case)
        btn_del = QPushButton("Borrar Sel."); btn_del.clicked.connect(self.delete_case)
        hb_add.addWidget(self.txt_case_name); hb_add.addWidget(btn_add); hb_add.addWidget(btn_del)
        vb_cases.addLayout(hb_add)
        self.list_cases = QTableWidget(0, 1); self.list_cases.setHorizontalHeaderLabels(["Casos"])
        self.list_cases.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        vb_cases.addWidget(self.list_cases)
        gb_cases.setLayout(vb_cases)
        layout.addWidget(gb_cases)

        # Combos
        gb_combos = QGroupBox("Combinaciones")
        vb_combos = QVBoxLayout()
        hb_cadd = QHBoxLayout()
        self.txt_combo_name = QLineEdit(); self.txt_combo_name.setPlaceholderText("Nombre Combo")
        btn_add_c = QPushButton("Crear Combo"); btn_add_c.clicked.connect(self.add_combo)
        btn_del_c = QPushButton("Borrar Sel."); btn_del_c.clicked.connect(self.delete_combo)
        hb_cadd.addWidget(self.txt_combo_name); hb_cadd.addWidget(btn_add_c); hb_cadd.addWidget(btn_del_c)
        vb_combos.addLayout(hb_cadd)
        self.table_combos = QTableWidget()
        vb_combos.addWidget(self.table_combos)
        btn_save = QPushButton("Guardar Factores"); btn_save.clicked.connect(self.save_combo_factors)
        vb_combos.addWidget(btn_save)
        gb_combos.setLayout(vb_combos)
        layout.addWidget(gb_combos)

        self.tab_cases.setLayout(layout)
        self.refresh_cases_combos_ui()

    def add_case(self): self.model.add_load_case(self.txt_case_name.text()) if self.txt_case_name.text() else None; self.refresh_cases_combos_ui(); self.update_load_case_combo()
    def delete_case(self):
        row = self.list_cases.currentRow()
        if row >= 0:
            name = self.list_cases.item(row, 0).text()
            if name == "DEAD": QMessageBox.warning(self, "Aviso", "No se puede borrar el caso DEAD por defecto."); return
            self.model.remove_load_case(name); self.refresh_cases_combos_ui(); self.update_load_case_combo()
    def add_combo(self): self.model.add_combination(self.txt_combo_name.text(), {c:0.0 for c in self.model.load_cases}) if self.txt_combo_name.text() else None; self.refresh_cases_combos_ui()
    def delete_combo(self):
        row = self.table_combos.currentRow()
        if row >= 0: self.model.remove_combination(self.table_combos.verticalHeaderItem(row).text()); self.refresh_cases_combos_ui()
    def refresh_cases_combos_ui(self):
        self.list_cases.setRowCount(0); [self.list_cases.insertRow(self.list_cases.rowCount()) or self.list_cases.setItem(self.list_cases.rowCount()-1,0,QTableWidgetItem(c)) for c in self.model.load_cases]
        self.table_combos.setColumnCount(len(self.model.load_cases)); self.table_combos.setRowCount(len(self.model.combinations)); self.table_combos.setHorizontalHeaderLabels(list(self.model.load_cases.keys())); self.table_combos.setVerticalHeaderLabels(list(self.model.combinations.keys()))
        for i, (name, factors) in enumerate(self.model.combinations.items()):
            for j, cname in enumerate(self.model.load_cases): self.table_combos.setItem(i, j, QTableWidgetItem(str(factors.get(cname, 0.0))))
    def save_combo_factors(self): 
        for i in range(self.table_combos.rowCount()):
            cname = self.table_combos.verticalHeaderItem(i).text(); facts = {}
            for j in range(self.table_combos.columnCount()): facts[self.table_combos.horizontalHeaderItem(j).text()] = float(self.table_combos.item(i, j).text())
            self.model.add_combination(cname, facts)

    def setup_loads_tab(self):
        l = QVBoxLayout()
        # Combo Case
        h_case = QHBoxLayout()
        h_case.addWidget(QLabel("Caso Activo:"))
        self.combo_load_case = QComboBox()
        self.combo_load_case.currentIndexChanged.connect(self.on_load_case_changed)
        h_case.addWidget(self.combo_load_case)
        l.addLayout(h_case)

        # Labels
        lbl_info = QLabel("Nota: Cargas Nodales: Signo + sigue ejes globales.\nDistribuidas: Signo + sigue ejes locales (Wy negativo suele ser gravedad).")
        lbl_info.setStyleSheet("color: #555; font-size: 11px;")
        l.addWidget(lbl_info)

        # Nodal
        gn = QGroupBox("Cargas Nodales")
        ln = QVBoxLayout()
        h_n = QHBoxLayout()
        self.ln_id = QLineEdit(); self.ln_id.setPlaceholderText("Nodo")
        self.ln_fx = QLineEdit("0"); self.ln_fy = QLineEdit("0"); self.ln_fz = QLineEdit("0")
        b_add_n = QPushButton("Agregar"); b_add_n.clicked.connect(self.add_nodal_load)
        b_del_n = QPushButton("Borrar Sel."); b_del_n.clicked.connect(self.del_nodal_load)
        h_n.addWidget(self.ln_id); h_n.addWidget(self.ln_fx); h_n.addWidget(self.ln_fy); h_n.addWidget(self.ln_fz)
        h_n.addWidget(b_add_n); h_n.addWidget(b_del_n)
        ln.addLayout(h_n)
        self.t_nloads = QTableWidget(0, 4); 
        self.t_nloads.setSelectionBehavior(QTableWidget.SelectRows) # Important for deletion
        ln.addWidget(self.t_nloads)
        gn.setLayout(ln)
        l.addWidget(gn)

        # Dist
        gd = QGroupBox("Cargas Distribuidas")
        ld = QVBoxLayout()
        h_d = QHBoxLayout()
        self.ld_id = QLineEdit(); self.ld_id.setPlaceholderText("Elem")
        self.ld_wy = QLineEdit("-10"); self.ld_wz = QLineEdit("0"); self.ld_wx = QLineEdit("0")
        b_add_d = QPushButton("Agregar"); b_add_d.clicked.connect(self.add_dist_load)
        b_del_d = QPushButton("Borrar Sel."); b_del_d.clicked.connect(self.del_dist_load)
        h_d.addWidget(self.ld_id); h_d.addWidget(self.ld_wy); h_d.addWidget(self.ld_wz); h_d.addWidget(self.ld_wx)
        h_d.addWidget(b_add_d); h_d.addWidget(b_del_d)
        ld.addLayout(h_d)
        self.t_dloads = QTableWidget(0, 4); 
        self.t_dloads.setSelectionBehavior(QTableWidget.SelectRows)
        ld.addWidget(self.t_dloads)
        gd.setLayout(ld)
        l.addWidget(gd)

        self.tab_loads.setLayout(l)
        self.update_load_case_combo()

    def update_load_case_combo(self): self.combo_load_case.clear(); self.combo_load_case.addItems(list(self.model.load_cases.keys()))
    def on_load_case_changed(self): self.upd_nloads(); self.upd_dloads()
    def add_nodal_load(self): self.model.add_nodal_load(self.combo_load_case.currentText(), int(self.ln_id.text()), float(self.ln_fx.text()), float(self.ln_fy.text()), float(self.ln_fz.text()),0,0,0); self.upd_nloads(); self.gl_widget.update()
    def del_nodal_load(self):
        case = self.combo_load_case.currentText(); r = self.t_nloads.currentRow()
        if r>=0 and r < len(self.model.load_cases[case].nodal_loads): del self.model.load_cases[case].nodal_loads[r]; self.upd_nloads(); self.gl_widget.update()
    def upd_nloads(self): 
        self.t_nloads.setRowCount(0); c=self.combo_load_case.currentText()
        if c in self.model.load_cases: [self.t_nloads.insertRow(self.t_nloads.rowCount()) or self.t_nloads.setItem(self.t_nloads.rowCount()-1,0,QTableWidgetItem(str(l.node_id))) or self.t_nloads.setItem(self.t_nloads.rowCount()-1,1,QTableWidgetItem(str(l.fx))) for l in self.model.load_cases[c].nodal_loads]
    def add_dist_load(self): self.model.add_distributed_load(self.combo_load_case.currentText(), int(self.ld_id.text()), float(self.ld_wx.text()), float(self.ld_wy.text()), float(self.ld_wz.text())); self.upd_dloads(); self.gl_widget.update()
    def del_dist_load(self):
        case = self.combo_load_case.currentText(); r = self.t_dloads.currentRow()
        if r>=0 and r < len(self.model.load_cases[case].distributed_loads): del self.model.load_cases[case].distributed_loads[r]; self.upd_dloads(); self.gl_widget.update()
    def upd_dloads(self):
        self.t_dloads.setRowCount(0); c=self.combo_load_case.currentText()
        if c in self.model.load_cases: [self.t_dloads.insertRow(self.t_dloads.rowCount()) or self.t_dloads.setItem(self.t_dloads.rowCount()-1,0,QTableWidgetItem(str(l.element_id))) or self.t_dloads.setItem(self.t_dloads.rowCount()-1,1,QTableWidgetItem(str(l.wy))) for l in self.model.load_cases[c].distributed_loads]

    def setup_results_tab(self):
        l = QVBoxLayout()
        h_btns = QHBoxLayout()
        btn_run = QPushButton("EJECUTAR ANÁLISIS")
        btn_run.setStyleSheet("background: #2196F3; color: white; padding: 10px; font-weight: bold")
        btn_run.setProperty("class", "action")
        btn_run.clicked.connect(self.run_analysis)
        
        btn_report = QPushButton("Generar Reporte PDF")
        btn_report.setStyleSheet("background: #FF9800; color: white; padding: 10px; font-weight: bold")
        btn_report.clicked.connect(self.generate_report)
        
        h_btns.addWidget(btn_run)
        h_btns.addWidget(btn_report)
        l.addLayout(h_btns)
        
        h_res = QHBoxLayout()
        h_res.addWidget(QLabel("<b>Visualizar Resultados de:</b>"))
        self.combo_results = QComboBox()
        self.combo_results.currentIndexChanged.connect(self.on_result_selection_changed)
        h_res.addWidget(self.combo_results)
        l.addLayout(h_res)

        self.lbl_status = QLabel("Pendiente"); l.addWidget(self.lbl_status)
        self.res_tabs = QTabWidget()
        w_disp = QWidget(); l_disp = QVBoxLayout(); self.t_res = QTableWidget(0,4); 
        self.t_res.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        l_disp.addWidget(self.t_res); w_disp.setLayout(l_disp)
        
        w_reac = QWidget(); l_reac = QVBoxLayout(); self.t_reac = QTableWidget(0,7); 
        self.t_reac.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        l_reac.addWidget(self.t_reac); w_reac.setLayout(l_reac)
        
        w_forces = QWidget(); l_forces = QVBoxLayout()
        btn_detail = QPushButton("Ver Gráficas del Elemento Seleccionado"); btn_detail.clicked.connect(self.show_element_detail); l_forces.addWidget(btn_detail)
        self.t_forces = QTableWidget(0, 7); 
        self.t_forces.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        l_forces.addWidget(self.t_forces); w_forces.setLayout(l_forces)
        
        self.res_tabs.addTab(w_disp, "Desplazamientos"); self.res_tabs.addTab(w_reac, "Reacciones"); self.res_tabs.addTab(w_forces, "Fuerzas Elem."); l.addWidget(self.res_tabs); self.tab_results.setLayout(l)

    def run_analysis(self):
        self.lbl_status.setText("Calculando...")
        self.status_msg.setText("Ejecutando análisis...")
        QApplication.processEvents()
        if self.model.run_analysis():
            self.lbl_status.setText("Completado.")
            self.status_msg.setText("Análisis completado exitosamente.")
            self.combo_results.blockSignals(True); self.combo_results.clear()
            items = list(self.model.load_cases.keys()) + list(self.model.combinations.keys())
            self.combo_results.addItems(items); self.combo_results.blockSignals(False)
            if items: self.combo_results.setCurrentIndex(0); self.on_result_selection_changed()
            self.tabs.setCurrentWidget(self.tab_results)
        else:
            self.lbl_status.setText("Falló (Ver Consola).")
            self.status_msg.setText("Error en el análisis.")

    def on_result_selection_changed(self):
        res_name = self.combo_results.currentText()
        if not res_name: return
        
        # 1. Actualizar Modelo
        self.model.set_active_result(res_name)
        self.gl_widget.set_active_load_case(res_name)
        
        # 2. Actualizar Tabla Desplazamientos
        self.t_res.setRowCount(0)
        for nid, n in self.model.nodes.items():
            r = self.t_res.rowCount()
            self.t_res.insertRow(r)
            self.t_res.setItem(r, 0, QTableWidgetItem(str(nid)))
            for i in range(3): 
                # CHANGE: Higher precision for displacements
                self.t_res.setItem(r, i+1, QTableWidgetItem("{:.6f}".format(n.disp[i])))
        
        # 3. Actualizar Tabla Reacciones
        self.t_reac.setRowCount(0)
        for nid, n in self.model.nodes.items():
            # Mostrar si hay restricción (aunque sea 0) o si hay reacción significativa
            if any(n.restraints) or any(abs(val) > 1e-5 for val in n.reaction):
                r = self.t_reac.rowCount()
                self.t_reac.insertRow(r)
                self.t_reac.setItem(r, 0, QTableWidgetItem(str(nid)))
                for i in range(6): 
                    self.t_reac.setItem(r, i+1, QTableWidgetItem("{:.4f}".format(n.reaction[i])))
        
        # 4. Actualizar Tabla Fuerzas Elementos
        self.t_forces.setRowCount(0)
        for eid, el in self.model.elements.items():
            f = el.forces
            if not f: continue
            r = self.t_forces.rowCount()
            self.t_forces.insertRow(r)
            self.t_forces.setItem(r, 0, QTableWidgetItem(str(eid)))
            # Mostrar Axial, Cortante Y, Momento Z (Principales plano)
            # forces: [Px_i, Vy_i, Vz_i, Tx_i, My_i, Mz_i, Px_j, Vy_j, Vz_j, Tx_j, My_j, Mz_j]
            # Indices: 0, 1, 5, 6, 7, 11
            vals = [f[0], f[1], f[5], f[6], f[7], f[11]]
            for i, v in enumerate(vals):
                self.t_forces.setItem(r, i+1, QTableWidgetItem("{:.2f}".format(v)))
            
        # 3. Actualizar Gráfico 3D
        self.gl_widget.update()

    def show_element_detail(self):
        r=self.t_forces.currentRow()
        if r>=0: DetailDialog(self.model.elements[int(self.t_forces.item(r,0).text())], self.model, self.combo_results.currentText(), self).exec_()

    def generate_report(self):
        filename, _ = QFileDialog.getSaveFileName(self, "Guardar Reporte", "", "PDF Files (*.pdf)")
        if not filename: return
        img = self.gl_widget.grab(); ba = QBuffer(); ba.open(QIODevice.WriteOnly); img.save(ba, "PNG"); img_base64 = ba.data().toBase64().data().decode()
        html = f"""
        <html><head><style>
            body {{ font-family: Arial, sans-serif; font-size: 10pt; }}
            h1 {{ color: #1976D2; font-size: 18pt; margin-bottom: 10px; }}
            h2 {{ color: #333; font-size: 14pt; margin-top: 20px; border-bottom: 2px solid #1976D2; padding-bottom: 5px; }}
            h3 {{ color: #555; font-size: 12pt; margin-top: 15px; font-style: italic; }}
            table {{ border-collapse: collapse; width: 100%; margin-bottom: 15px; font-size: 9pt; }}
            th, td {{ border: 1px solid #ccc; padding: 6px; text-align: center; }}
            th {{ background-color: #f2f2f2; font-weight: bold; }}
            .img-container {{ text-align: center; margin: 20px 0; }}
            .page-break {{ page-break-before: always; }}
        </style></head><body>
            <h1>Reporte de Análisis Estructural</h1>
            <p><strong>Unidades:</strong> {self.model.units}</p>
            <p><strong>Fecha:</strong> 2025</p>
            <div class="img-container"><img src="data:image/png;base64,{img_base64}" width="600"></div>
            <h2>1. Datos del Modelo</h2>
            <h3>1.1 Nodos</h3><table><tr><th>ID</th><th>X</th><th>Y</th><th>Z</th><th>Restricciones</th></tr>
        """
        for nid, n in sorted(self.model.nodes.items()): restr = str(n.restraints) if any(n.restraints) else "-"; html += f"<tr><td>{nid}</td><td>{n.x}</td><td>{n.y}</td><td>{n.z}</td><td>{restr}</td></tr>"
        html += """</table><h3>1.2 Secciones</h3><table><tr><th>Nombre</th><th>E</th><th>G</th><th>A</th><th>J</th><th>Iy</th><th>Iz</th></tr>"""
        for name, s in self.model.sections.items(): html += f"<tr><td>{name}</td><td>{s.E:.2f}</td><td>{s.G:.2f}</td><td>{s.A:.2f}</td><td>{s.J:.2f}</td><td>{s.Iy:.2f}</td><td>{s.Iz:.2f}</td></tr>"
        html += """</table><h3>1.3 Elementos</h3><table><tr><th>ID</th><th>Nodo I</th><th>Nodo J</th><th>Sección</th></tr>"""
        for eid, el in sorted(self.model.elements.items()): html += f"<tr><td>{eid}</td><td>{el.node_i.id}</td><td>{el.node_j.id}</td><td>{el.section_name}</td></tr>"
        html += """</table><h3>1.4 Cargas Definidas</h3>"""
        for case_name, case in self.model.load_cases.items():
            html += f"<h4>Caso: {case_name}</h4>"
            if case.nodal_loads:
                html += "<table><tr><th>Tipo</th><th>Nodo</th><th>Fx</th><th>Fy</th><th>Fz</th></tr>"
                for l in case.nodal_loads: html += f"<tr><td>Nodal</td><td>{l.node_id}</td><td>{l.fx}</td><td>{l.fy}</td><td>{l.fz}</td></tr>"
                html += "</table>"
            if case.distributed_loads:
                html += "<table><tr><th>Tipo</th><th>Elemento</th><th>Wy</th><th>Wz</th><th>Wx</th></tr>"
                for l in case.distributed_loads: html += f"<tr><td>Distr.</td><td>{l.element_id}</td><td>{l.wy}</td><td>{l.wz}</td><td>{l.wx}</td></tr>"
                html += "</table>"
            if not case.nodal_loads and not case.distributed_loads: html += "<p>Sin cargas definidas.</p>"
        html += """<div class="page-break"></div><h2>2. Resultados del Análisis</h2>"""
        if not self.model.raw_results: html += "<p>No hay resultados disponibles. Ejecute el análisis primero.</p>"
        else:
            for res_name, res_data in self.model.raw_results.items():
                html += f"<h3>Resultados: {res_name}</h3><h4>Desplazamientos Nodales</h4><table><tr><th>Nodo</th><th>Dx</th><th>Dy</th><th>Dz</th><th>Rx</th><th>Ry</th><th>Rz</th></tr>"
                nodes_data = res_data.get("nodes", {})
                for nid in sorted(nodes_data.keys()): d = nodes_data[nid]["disp"]; html += f"<tr><td>{nid}</td><td>{d[0]:.4f}</td><td>{d[1]:.4f}</td><td>{d[2]:.4f}</td><td>{d[3]:.4f}</td><td>{d[4]:.4f}</td><td>{d[5]:.4f}</td></tr>"
                html += "</table>"
                reactions_rows = ""
                for nid in sorted(nodes_data.keys()):
                    r = nodes_data[nid]["reaction"]
                    if any(abs(val) > 1e-4 for val in r): reactions_rows += f"<tr><td>{nid}</td><td>{r[0]:.2f}</td><td>{r[1]:.2f}</td><td>{r[2]:.2f}</td><td>{r[3]:.2f}</td><td>{r[4]:.2f}</td><td>{r[5]:.2f}</td></tr>"
                if reactions_rows: html += "<h4>Reacciones en Apoyos</h4><table><tr><th>Nodo</th><th>Rx</th><th>Ry</th><th>Rz</th><th>Mx</th><th>My</th><th>Mz</th></tr>" + reactions_rows + "</table>"
                html += "<h4>Fuerzas en Elementos (Locales)</h4><table><tr><th>Elem</th><th>P_i</th><th>Vy_i</th><th>Mz_i</th><th>P_j</th><th>Vy_j</th><th>Mz_j</th></tr>"
                elems_data = res_data.get("elements", {})
                for eid in sorted(elems_data.keys()): f = elems_data[eid]["forces"]; html += f"<tr><td>{eid}</td><td>{f[0]:.2f}</td><td>{f[1]:.2f}</td><td>{f[5]:.2f}</td><td>{f[6]:.2f}</td><td>{f[7]:.2f}</td><td>{f[11]:.2f}</td></tr>"
                html += "</table><hr>"
        html += "</body></html>"
        printer = QPrinter(QPrinter.HighResolution); printer.setOutputFormat(QPrinter.PdfFormat); printer.setOutputFileName(filename); printer.setPageSize(QPrinter.A4)
        doc = QTextDocument(); doc.setHtml(html); doc.print_(printer)
        QMessageBox.information(self, "Reporte", f"Reporte generado exitosamente en:\n{filename}")

import math
if __name__ == "__main__":
    app = QApplication(sys.argv); window = MainWindow(); window.show(); sys.exit(app.exec_())
