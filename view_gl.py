from PyQt5.QtWidgets import QOpenGLWidget
from PyQt5.QtGui import QPainter, QColor, QFont
from PyQt5.QtCore import Qt
import OpenGL.GL as gl
import OpenGL.GLU as glu
import math
import numpy as np

class StructuralGLWidget(QOpenGLWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.model = None 
        self.active_load_case = None 
        
        # Cámara
        self.view_mode = '3D'
        self.zoom = -50.0; self.x_rot = 30.0; self.y_rot = 45.0
        self.x_pan = 0.0; self.y_pan = 0.0
        self.ortho_scale = 20.0; self.pan_2d_x = 0.0; self.pan_2d_y = 0.0
        self.last_pos = None
        
        # Opciones Visualización
        self.show_node_ids = True
        self.show_frame_ids = True
        self.show_deformed = False
        self.show_loads = True
        self.show_global_axes = True 
        
        # Diagramas
        self.show_moment_mz = False
        self.show_moment_my = False
        self.show_shear_vy = False
        self.show_axial = False
        
        self.deform_scale = 10000.0 # Escala por defecto
        self.diagram_scale = 0.05 

    def set_model(self, model):
        self.model = model
        self.update()

    def set_active_load_case(self, case_name):
        self.active_load_case = case_name
        self.update()

    def set_view_mode(self, mode):
        self.view_mode = mode
        if mode == '3D':
            self.x_rot = 30; self.y_rot = 45; self.zoom = -50
            self.x_pan = 0; self.y_pan = 0
        else:
            self.ortho_scale = 20.0; self.pan_2d_x = 0; self.pan_2d_y = 0
        self.update()

    def set_deform_scale(self, scale):
        self.deform_scale = scale
        self.update()

    def initializeGL(self):
        gl.glClearColor(0.1, 0.1, 0.1, 1.0) # Fondo Gris Oscuro
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_LINE_SMOOTH)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)

    def resizeGL(self, w, h):
        gl.glViewport(0, 0, w, h)

    def paintGL(self):
        w = self.width(); h = self.height()
        aspect = w / h if h > 0 else 1.0
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        
        gl.glMatrixMode(gl.GL_PROJECTION); gl.glLoadIdentity()
        if self.view_mode == '3D': glu.gluPerspective(45.0, aspect, 0.1, 1000.0)
        else:
            wd = self.ortho_scale * aspect; ht = self.ortho_scale
            gl.glOrtho(-wd/2, wd/2, -ht/2, ht/2, -1000.0, 1000.0)

        gl.glMatrixMode(gl.GL_MODELVIEW); gl.glLoadIdentity()
        if self.view_mode == '3D':
            gl.glTranslatef(self.x_pan, self.y_pan, self.zoom)
            gl.glRotatef(self.x_rot, 1.0, 0.0, 0.0); gl.glRotatef(self.y_rot, 0.0, 1.0, 0.0)
        elif self.view_mode == 'XY':
            gl.glTranslatef(self.pan_2d_x, self.pan_2d_y, 0); glu.gluLookAt(0,0,100, 0,0,0, 0,1,0)
        elif self.view_mode == 'XZ':
            gl.glTranslatef(self.pan_2d_x, self.pan_2d_y, 0); glu.gluLookAt(0,-100,0, 0,0,0, 0,0,1)
        elif self.view_mode == 'YZ':
            gl.glTranslatef(self.pan_2d_x, self.pan_2d_y, 0); glu.gluLookAt(100,0,0, 0,0,0, 0,0,1)

        if self.view_mode == '3D': self.draw_grid()
        self.draw_axes()
        
        if self.model:
            self.draw_structure()
            if self.show_loads: self.draw_loads()
            
            # Diagramas
            if self.show_moment_mz: self.draw_diagram('Mz', (1.0, 0.0, 0.0)) 
            if self.show_moment_my: self.draw_diagram('My', (0.0, 1.0, 1.0)) 
            if self.show_shear_vy: self.draw_diagram('Vy', (0.0, 1.0, 0.0)) 
            if self.show_axial: self.draw_diagram('Px', (0.2, 0.2, 1.0))

        self.draw_labels()

    def get_element_vectors(self, el, apply_deform=False):
        """Calcula vectores locales (x, y, z) y longitud L. 
           Si apply_deform=True, usa coordenadas deformadas de los extremos."""
        ni, nj = el.node_i, el.node_j
        p1 = np.array([ni.x, ni.y, ni.z])
        p2 = np.array([nj.x, nj.y, nj.z])
        
        if apply_deform and self.show_deformed:
            p1 += np.array(ni.disp[:3]) * self.deform_scale
            p2 += np.array(nj.disp[:3]) * self.deform_scale
            
        vec_x = p2 - p1
        L = np.linalg.norm(vec_x)
        if L < 1e-6: return None
        vec_x /= L
        
        if abs(vec_x[0]) < 1e-4 and abs(vec_x[2]) < 1e-4: ref = np.array([1.0, 0.0, 0.0])
        else: ref = np.array([0.0, 1.0, 0.0])
        
        vec_z = np.cross(vec_x, ref)
        norm_z = np.linalg.norm(vec_z)
        if norm_z > 1e-6: vec_z /= norm_z
        else: vec_z = np.array([0,0,1.0])
        vec_y = np.cross(vec_z, vec_x)
        
        return p1, p2, vec_x, vec_y, vec_z, L

    def hermite_interpolation(self, u_i, u_j, theta_i, theta_j, x, L):
        """Calcula desplazamiento transversal usando polinomios de Hermite"""
        xi = x / L
        # Funciones de forma
        N1 = 1 - 3*xi**2 + 2*xi**3
        N2 = L * (xi - 2*xi**2 + xi**3)
        N3 = 3*xi**2 - 2*xi**3
        N4 = L * (-xi**2 + xi**3)
        return N1*u_i + N2*theta_i + N3*u_j + N4*theta_j

    def get_distributed_load_for_elem(self, eid):
        """Obtiene la carga distribuida local (Wy, Wz) del caso activo"""
        wy, wz = 0.0, 0.0
        if self.active_load_case and hasattr(self.model, 'load_cases'):
            case = self.model.load_cases.get(self.active_load_case)
            if case:
                for dl in case.distributed_loads:
                    if dl.element_id == eid:
                        wy += dl.wy
                        wz += dl.wz
        return wy, wz

    def draw_structure(self):
        # 1. Dibujar Estructura Original ("Fantasma")
        if self.show_deformed:
            gl.glLineWidth(1.0)
            gl.glColor3f(0.35, 0.35, 0.35)
            gl.glBegin(gl.GL_LINES)
            for eid, el in self.model.elements.items():
                gl.glVertex3f(el.node_i.x, el.node_i.y, el.node_i.z)
                gl.glVertex3f(el.node_j.x, el.node_j.y, el.node_j.z)
            gl.glEnd()

        # 2. Dibujar Estructura Principal (Deformada con Curvatura Real)
        gl.glLineWidth(3.0 if self.show_deformed else 2.5)
        
        # Factores de unidad para cálculo de deflexión (sección)
        fact_E = 1.0; fact_I = 1.0
        if self.model and self.model.units == "SI":
            fact_E = 10000.0; fact_I = 1e-8
        elif self.model and self.model.units == "US":
            fact_E = 144.0; fact_I = 1.0/20736.0

        for eid, el in self.model.elements.items():
            # Geometría Original para calcular ejes
            geom = self.get_element_vectors(el, apply_deform=False) 
            if not geom: continue
            p1_orig, p2_orig, vx, vy, vz, L = geom
            
            if self.show_deformed:
                gl.glColor3f(0.0, 1.0, 1.0) # Cyan
                
                # Obtener desplazamientos globales y transformar a locales
                ni, nj = el.node_i, el.node_j
                # Vector Desplazamiento Global
                D_i = np.array(ni.disp) # [dx, dy, dz, rx, ry, rz]
                D_j = np.array(nj.disp)
                
                # Matriz de Rotación (Global a Local) R = [vx, vy, vz] (Filas)
                # u_local = vx . D_xyz
                # v_local = vy . D_xyz
                # w_local = vz . D_xyz
                
                # Desplazamientos Locales Nodal I
                u_i = np.dot(vx, D_i[:3]); v_i = np.dot(vy, D_i[:3]); w_i = np.dot(vz, D_i[:3])
                # Rotaciones Locales Nodal I
                # Theta_z (giro en plano xy) se proyecta sobre eje Z local
                # Theta_y (giro en plano xz) se proyecta sobre eje Y local
                th_x_i = np.dot(vx, D_i[3:]); th_y_i = np.dot(vy, D_i[3:]); th_z_i = np.dot(vz, D_i[3:])
                
                # Desplazamientos Locales Nodal J
                u_j = np.dot(vx, D_j[:3]); v_j = np.dot(vy, D_j[:3]); w_j = np.dot(vz, D_j[:3])
                th_x_j = np.dot(vx, D_j[3:]); th_y_j = np.dot(vy, D_j[3:]); th_z_j = np.dot(vz, D_j[3:])

                # Cargas distribuidas para curvatura particular
                Wy_local, Wz_local = self.get_distributed_load_for_elem(eid)
                
                # Propiedades Sección
                sect = self.model.sections.get(el.section_name)
                E = sect.E * fact_E if sect else 1e9
                Iz = sect.Iz * fact_I if sect else 1e-4
                Iy = sect.Iy * fact_I if sect else 1e-4
                
                gl.glBegin(gl.GL_LINE_STRIP)
                steps = 10
                for k in range(steps + 1):
                    x = (k / steps) * L
                    
                    # 1. Interpolación Lineal Axial
                    u_x = u_i + (u_j - u_i) * (x/L)
                    
                    # 2. Interpolación Cúbica Transversal (Plano XY - v)
                    # Usa th_z (giro alrededor de Z)
                    v_hermite = self.hermite_interpolation(v_i, v_j, th_z_i, th_z_j, x, L)
                    # Solución particular v (Carga Wy)
                    # Deflexión viga bi-empotrada: v = q x^2 (L-x)^2 / 24EI
                    v_part = (Wy_local * x**2 * (L-x)**2) / (24 * E * Iz)
                    v_x = v_hermite + v_part
                    
                    # 3. Interpolación Cúbica Transversal (Plano XZ - w)
                    # Usa th_y (giro alrededor de Y). OJO SIGNO: Slope w' = -theta_y
                    w_hermite = self.hermite_interpolation(w_i, w_j, -th_y_i, -th_y_j, x, L)
                    w_part = (Wz_local * x**2 * (L-x)**2) / (24 * E * Iy)
                    w_x = w_hermite + w_part
                    
                    # Vector deformación total en Global
                    # D_glob = u*vx + v*vy + w*vz
                    # Posición Final = Origen + x*vx + D_glob * escala
                    def_vec_global = (vx * u_x) + (vy * v_x) + (vz * w_x)
                    pos_draw = p1_orig + (vx * x) + (def_vec_global * self.deform_scale)
                    
                    gl.glVertex3f(*pos_draw)
                gl.glEnd()
                
            else:
                gl.glColor3f(0.8, 0.8, 0.8)
                gl.glBegin(gl.GL_LINES)
                gl.glVertex3f(*p1_orig); gl.glVertex3f(*p2_orig)
                gl.glEnd()

        # Nodos y Apoyos
        self.draw_nodes_and_supports()

    def draw_nodes_and_supports(self):
        gl.glPointSize(9.0 if self.show_deformed else 8.0)
        if self.show_deformed: gl.glColor3f(1.0, 1.0, 0.0)
        else: gl.glColor3f(0.0, 1.0, 1.0)

        gl.glBegin(gl.GL_POINTS)
        for nid, node in self.model.nodes.items():
            x, y, z = node.x, node.y, node.z
            if self.show_deformed:
                x += node.disp[0] * self.deform_scale
                y += node.disp[1] * self.deform_scale
                z += node.disp[2] * self.deform_scale
            gl.glVertex3f(x, y, z)
        gl.glEnd()
        
        for nid, node in self.model.nodes.items():
            if any(node.restraints):
                gl.glColor3f(1.0, 0.0, 1.0); gl.glPointSize(12.0)
                gl.glBegin(gl.GL_POINTS)
                x, y, z = node.x, node.y, node.z
                if self.show_deformed:
                    x += node.disp[0] * self.deform_scale
                    y += node.disp[1] * self.deform_scale
                    z += node.disp[2] * self.deform_scale
                gl.glVertex3f(x, y, z)
                gl.glEnd()

    # ... (Resto de métodos draw_loads, draw_diagram, etc. iguales a la versión anterior) ...
    def draw_loads(self):
        if not self.model or not self.active_load_case: return
        target_case = self.model.load_cases.get(self.active_load_case)
        if not target_case: return
        scale = 1.5; gl.glColor3f(1, 0.5, 0); gl.glLineWidth(2.0)
        for load in target_case.nodal_loads:
             if load.node_id in self.model.nodes:
                 n = self.model.nodes[load.node_id]; x,y,z = n.x, n.y, n.z
                 if self.show_deformed: x+=n.disp[0]*self.deform_scale; y+=n.disp[1]*self.deform_scale; z+=n.disp[2]*self.deform_scale
                 self.draw_arrow(x,y,z, load.fx, load.fy, load.fz, scale)
        for dload in target_case.distributed_loads:
             if dload.element_id in self.model.elements:
                 el = self.model.elements[dload.element_id]; data = self.get_element_vectors(el, apply_deform=True) # Cargas siguen deformada
                 if not data: continue
                 p1, p2, vx, vy, vz, L = data
                 f_global = (vy*dload.wy) + (vz*dload.wz) + (vx*dload.wx)
                 if np.linalg.norm(f_global) > 0.001:
                     for i in range(4): t=(i+0.5)/4; pos=p1+vx*(L*t); self.draw_arrow(pos[0], pos[1], pos[2], f_global[0], f_global[1], f_global[2], scale*0.5)

    def draw_diagram(self, type, color_base):
        dist_loads_map = {} 
        if self.active_load_case and hasattr(self.model, 'load_cases'):
            case = self.model.load_cases.get(self.active_load_case)
            if case:
                for dl in case.distributed_loads:
                    curr = dist_loads_map.get(dl.element_id, (0.0, 0.0))
                    dist_loads_map[dl.element_id] = (curr[0] + dl.wy, curr[1] + dl.wz)

        for eid, el in self.model.elements.items():
            if not el.forces: continue 
            data = self.get_element_vectors(el, apply_deform=True) # Diagramas sobre deformada
            if not data: continue
            p1, p2, vx, vy, vz, L = data
            val_i, val_j, vec_draw, w_load = 0.0, 0.0, vy, 0.0 
            
            if type == 'Mz':
                val_i, val_j = el.forces[5], -el.forces[11]; vec_draw = -vy 
                if eid in dist_loads_map: w_load = dist_loads_map[eid][0] 
            elif type == 'My':
                val_i, val_j = el.forces[4], -el.forces[10]; vec_draw = -vz 
                if eid in dist_loads_map: w_load = dist_loads_map[eid][1] 
            elif type == 'Vy': val_i, val_j = el.forces[1], -el.forces[7]; vec_draw = vy
            elif type == 'Px': val_i, val_j = el.forces[0], -el.forces[6]; vec_draw = vy 

            steps = 15; points_base = []; points_diag = []
            for k in range(steps + 1):
                t = k / steps; x = t * L; pos_base = p1 + vx * x
                val = val_i * (1 - t) + val_j * t
                if abs(w_load) > 1e-5 and (type == 'Mz' or type == 'My'):
                    m_simple = -(w_load * x * (L - x)) / 2.0; val += m_simple
                pos_draw = pos_base + vec_draw * (val * self.diagram_scale)
                points_base.append(pos_base); points_diag.append(pos_draw)

            gl.glColor4f(color_base[0], color_base[1], color_base[2], 0.3)
            gl.glBegin(gl.GL_TRIANGLE_STRIP)
            for b, d in zip(points_base, points_diag): gl.glVertex3f(*b); gl.glVertex3f(*d)
            gl.glEnd()
            gl.glColor4f(color_base[0], color_base[1], color_base[2], 1.0); gl.glLineWidth(2.0)
            gl.glBegin(gl.GL_LINE_STRIP)
            for d in points_diag: gl.glVertex3f(*d)
            gl.glEnd()
            gl.glBegin(gl.GL_LINES); gl.glVertex3f(*points_base[0]); gl.glVertex3f(*points_diag[0]); gl.glVertex3f(*points_base[-1]); gl.glVertex3f(*points_diag[-1]); gl.glEnd()

    def draw_arrow(self, x, y, z, fx, fy, fz, scale):
        mag = math.sqrt(fx**2+fy**2+fz**2); 
        if mag < 0.001: return
        dx,dy,dz = fx/mag, fy/mag, fz/mag; sx, sy, sz = x - dx*scale, y - dy*scale, z - dz*scale
        gl.glBegin(gl.GL_LINES); gl.glVertex3f(sx, sy, sz); gl.glVertex3f(x,y,z); gl.glEnd()
        gl.glPointSize(4.0); gl.glBegin(gl.GL_POINTS); gl.glVertex3f(x,y,z); gl.glEnd()

    def draw_labels(self):
        mv = gl.glGetDoublev(gl.GL_MODELVIEW_MATRIX); pj = gl.glGetDoublev(gl.GL_PROJECTION_MATRIX); vp = gl.glGetIntegerv(gl.GL_VIEWPORT)
        painter = QPainter(self); painter.setRenderHint(QPainter.Antialiasing)
        if self.show_global_axes:
            painter.setFont(QFont("Arial", 12, QFont.Bold))
            try: s = glu.gluProject(1.5, 0, 0, mv, pj, vp); painter.setPen(QColor(255, 0, 0)); painter.drawText(int(s[0]), int(vp[3]-s[1]), "X") if s else None
            except: pass
            try: s = glu.gluProject(0, 1.5, 0, mv, pj, vp); painter.setPen(QColor(0, 255, 0)); painter.drawText(int(s[0]), int(vp[3]-s[1]), "Y") if s else None
            except: pass
            try: s = glu.gluProject(0, 0, 1.5, mv, pj, vp); painter.setPen(QColor(0, 50, 255)); painter.drawText(int(s[0]), int(vp[3]-s[1]), "Z") if s else None
            except: pass
        painter.setFont(QFont("Arial", 9, QFont.Bold))
        if self.model and self.show_node_ids:
            painter.setPen(QColor(0, 255, 255))
            for nid, n in self.model.nodes.items():
                x,y,z = n.x, n.y, n.z
                if self.show_deformed: x+=n.disp[0]*self.deform_scale; y+=n.disp[1]*self.deform_scale; z+=n.disp[2]*self.deform_scale
                try: s = glu.gluProject(x,y,z, mv, pj, vp); painter.drawText(int(s[0])+3, int(vp[3]-s[1])-3, str(nid)) if s else None
                except: pass
        if self.model and self.show_frame_ids:
            painter.setPen(QColor(255, 255, 0))
            for eid, el in self.model.elements.items():
                n1, n2 = el.node_i, el.node_j
                x,y,z = (n1.x+n2.x)/2, (n1.y+n2.y)/2, (n1.z+n2.z)/2
                if self.show_deformed: x+=(n1.disp[0]+n2.disp[0])/2 * self.deform_scale; y+=(n1.disp[1]+n2.disp[1])/2 * self.deform_scale; z+=(n1.disp[2]+n2.disp[2])/2 * self.deform_scale
                try: s = glu.gluProject(x,y,z, mv, pj, vp); painter.drawText(int(s[0]), int(vp[3]-s[1]), f"[{eid}]") if s else None
                except: pass
        painter.end()

    def draw_grid(self):
        gl.glColor3f(0.25, 0.25, 0.25); gl.glBegin(gl.GL_LINES)
        for i in range(-15, 16): gl.glVertex3f(i,0,-15); gl.glVertex3f(i,0,15); gl.glVertex3f(-15,0,i); gl.glVertex3f(15,0,i)
        gl.glEnd()
    def draw_axes(self):
        gl.glLineWidth(3.0); gl.glBegin(gl.GL_LINES)
        gl.glColor3f(1,0,0); gl.glVertex3f(0,0,0); gl.glVertex3f(1,0,0)
        gl.glColor3f(0,1,0); gl.glVertex3f(0,0,0); gl.glVertex3f(0,1,0)
        gl.glColor3f(0,0,1); gl.glVertex3f(0,0,0); gl.glVertex3f(0,0,1); gl.glEnd()
    def mousePressEvent(self, e): self.last_pos = e.pos()
    def mouseMoveEvent(self, e):
        dx = e.x()-self.last_pos.x(); dy = e.y()-self.last_pos.y()
        if self.view_mode == '3D':
            if e.buttons() & Qt.LeftButton: self.x_rot+=dy; self.y_rot+=dx
            elif e.buttons() & Qt.RightButton: self.x_pan+=dx*0.05; self.y_pan-=dy*0.05
        else:
            if e.buttons() & (Qt.LeftButton | Qt.RightButton): sc = self.ortho_scale/self.height(); self.pan_2d_x+=dx*sc; self.pan_2d_y-=dy*sc
        self.last_pos = e.pos(); self.update()
    def wheelEvent(self, e):
        d = e.angleDelta().y(); 
        if self.view_mode == '3D': self.zoom+=d*0.05
        else: self.ortho_scale *= (0.9 if d>0 else 1.1)
        self.update()