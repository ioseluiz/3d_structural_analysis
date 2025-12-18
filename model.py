import openseespy.opensees as ops
import numpy as np
import math

class Node:
    def __init__(self, id, x, y, z):
        self.id = int(id)
        self.x = float(x); self.y = float(y); self.z = float(z)
        self.restraints = [0, 0, 0, 0, 0, 0] 
        self.disp = [0.0]*6
        self.reaction = [0.0]*6

class Section:
    def __init__(self, name, E, G, A, J, Iy, Iz):
        self.name = name
        self.E = float(E); self.G = float(G); self.A = float(A)
        self.J = float(J); self.Iy = float(Iy); self.Iz = float(Iz)

class Element:
    def __init__(self, id, node_i, node_j, section_name):
        self.id = int(id)
        self.node_i = node_i
        self.node_j = node_j
        self.section_name = section_name
        self.forces = [0.0]*12 

class LoadCase:
    def __init__(self, name):
        self.name = name
        self.nodal_loads = []
        self.distributed_loads = []

class NodalLoad:
    def __init__(self, node_id, fx=0.0, fy=0.0, fz=0.0, mx=0.0, my=0.0, mz=0.0):
        self.node_id = int(node_id)
        self.fx = float(fx); self.fy = float(fy); self.fz = float(fz)
        self.mx = float(mx); self.my = float(my); self.mz = float(mz)

class DistributedLoad:
    def __init__(self, element_id, wx=0.0, wy=0.0, wz=0.0):
        self.element_id = int(element_id)
        self.wx = float(wx); self.wy = float(wy); self.wz = float(wz)

class StructuralModel:
    def __init__(self):
        self.reset()
        
    def reset(self):
        self.nodes = {}
        self.elements = {}
        self.sections = {} 
        self.units = "US"
        self.load_cases = {"DEAD": LoadCase("DEAD")}
        self.combinations = {} 
        self.raw_results = {}
        ops.wipe()
        self.add_section("Default", 29000.0, 11200.0, 26.5, 2000.0, 999.0, 362.0)

    def set_units(self, unit_system): self.units = unit_system
    def add_section(self, name, E, G, A, J, Iy, Iz): self.sections[name] = Section(name, E, G, A, J, Iy, Iz)
    def remove_section(self, name): 
        if name in self.sections and name!="Default": del self.sections[name]
    def add_node(self, id, x, y, z): self.nodes[int(id)] = Node(id, x, y, z)
    def remove_node(self, id):
        if id in self.nodes:
            del self.nodes[id]
            to_del = [k for k,e in self.elements.items() if e.node_i.id==id or e.node_j.id==id]
            for k in to_del: del self.elements[k]
    def add_element(self, id, ni, nj, sec):
        if ni in self.nodes and nj in self.nodes:
            if sec not in self.sections: sec="Default"
            self.elements[int(id)] = Element(id, self.nodes[ni], self.nodes[nj], sec)
    def remove_element(self, id): 
        if id in self.elements: del self.elements[id]
    def set_restraint(self, nid, restr):
        if nid in self.nodes: self.nodes[nid].restraints = restr

    def add_load_case(self, name):
        if name not in self.load_cases: self.load_cases[name] = LoadCase(name)
    def remove_load_case(self, name):
        if name in self.load_cases:
            del self.load_cases[name]
            for c in list(self.combinations.keys()):
                if name in self.combinations[c]: del self.combinations[c][name]
    def add_combination(self, name, factors): self.combinations[name] = factors
    def remove_combination(self, name): 
        if name in self.combinations: del self.combinations[name]

    def add_nodal_load(self, case, nid, fx, fy, fz, mx, my, mz):
        if case in self.load_cases and nid in self.nodes:
            self.load_cases[case].nodal_loads.append(NodalLoad(nid, fx, fy, fz, mx, my, mz))
    def add_distributed_load(self, case, eid, wx, wy, wz):
        if case in self.load_cases and eid in self.elements:
            self.load_cases[case].distributed_loads.append(DistributedLoad(eid, wx, wy, wz))

    def get_element_distributed_load(self, eid, result_name):
        """Calcula la carga distribuida total (wx, wy, wz) para un elemento y un caso/combo"""
        w = np.zeros(3) # [wx, wy, wz]
        
        # Helper para sumar de un caso
        def add_from_case(cname, factor):
            if cname in self.load_cases:
                for dl in self.load_cases[cname].distributed_loads:
                    if dl.element_id == eid:
                        w[0] += dl.wx * factor
                        w[1] += dl.wy * factor
                        w[2] += dl.wz * factor

        if result_name in self.load_cases:
            add_from_case(result_name, 1.0)
        elif result_name in self.combinations:
            for cname, factor in self.combinations[result_name].items():
                add_from_case(cname, factor)
                
        return w

    def run_analysis(self):
        self.raw_results = {}
        print(f"Iniciando Análisis Multicaso (Unidades: {self.units})...")
        
        if self.units == "SI":
            fact_E = 10000.0; fact_A = 1.0/10000.0; fact_I = 1.0/100000000.0
        else: 
            fact_E = 144.0; fact_A = 1.0/144.0; fact_I = 1.0/20736.0

        for case_name, case in self.load_cases.items():
            ops.wipe()
            ops.model('basic', '-ndm', 3, '-ndf', 6)
            
            for nid, node in self.nodes.items():
                ops.node(nid, node.x, node.y, node.z)
                if any(node.restraints): ops.fix(nid, *node.restraints)

            # Ejes Locales: Z local = Z global
            ops.geomTransf('Linear', 1, 0, 0, 1) 
            ops.geomTransf('Linear', 2, 1, 0, 0) 
            ops.geomTransf('Linear', 3, -1, 0, 0) 
            
            for eid, el in self.elements.items():
                sect = self.sections.get(el.section_name, self.sections.get("Default"))
                if not sect: continue
                
                E, G, A = sect.E*fact_E, sect.G*fact_E, sect.A*fact_A
                J, Iy, Iz = sect.J*fact_I, sect.Iy*fact_I, sect.Iz*fact_I
                
                dx = el.node_j.x - el.node_i.x; dy = el.node_j.y - el.node_i.y; dz = el.node_j.z - el.node_i.z
                if abs(dx)<1e-4 and abs(dz)<1e-4: tag = 2
                elif abs(dx)<1e-4 and abs(dy)<1e-4: tag = 3
                else: tag = 1
                
                ops.element('elasticBeamColumn', eid, el.node_i.id, el.node_j.id, A, E, G, J, Iy, Iz, tag)

            ops.timeSeries('Linear', 1)
            ops.pattern('Plain', 1, 1)
            
            for l in case.nodal_loads: ops.load(l.node_id, l.fx, l.fy, l.fz, l.mx, l.my, l.mz)
            for dl in case.distributed_loads: ops.eleLoad('-ele', dl.element_id, '-type', '-beamUniform', dl.wy, dl.wz, dl.wx)
            
            ops.system('UmfPack'); ops.numberer('RCM'); ops.constraints('Plain')
            ops.integrator('LoadControl', 1.0); ops.algorithm('Linear'); ops.analysis('Static')
            
            if ops.analyze(1) == 0:
                ops.reactions()
                self._store_case_results(case_name)
            else:
                print(f"Fallo en caso {case_name}")
                return False

        self._compute_combinations()
        first_key = list(self.load_cases.keys())[0]
        self.set_active_result(first_key)
        return True

    def _store_case_results(self, case_name):
        res = {"nodes": {}, "elements": {}}
        for nid in self.nodes:
            try:
                d = ops.nodeDisp(nid)
                r = ops.nodeReaction(nid) if any(self.nodes[nid].restraints) else [0.0]*6
                res["nodes"][nid] = {"disp": list(d), "reaction": list(r)}
            except: 
                res["nodes"][nid] = {"disp": [0.0]*6, "reaction": [0.0]*6}
        
        for eid in self.elements:
            try:
                f = ops.eleResponse(eid, 'localForce')
                if not f: f = ops.eleResponse(eid, 'localForces')
                if not f: f = ops.eleResponse(eid, 'forces') 
                res["elements"][eid] = {"forces": list(f) if f else [0.0]*12}
            except:
                res["elements"][eid] = {"forces": [0.0]*12}
        self.raw_results[case_name] = res

    def _compute_combinations(self):
        for combo_name, factors in self.combinations.items():
            res = {"nodes": {}, "elements": {}}
            for nid in self.nodes: res["nodes"][nid] = {"disp": np.zeros(6), "reaction": np.zeros(6)}
            for eid in self.elements: res["elements"][eid] = {"forces": np.zeros(12)}
            
            for case_name, factor in factors.items():
                if case_name in self.raw_results:
                    case_res = self.raw_results[case_name]
                    for nid in self.nodes:
                        res["nodes"][nid]["disp"] += np.array(case_res["nodes"][nid]["disp"]) * factor
                        res["nodes"][nid]["reaction"] += np.array(case_res["nodes"][nid]["reaction"]) * factor
                    for eid in self.elements:
                        res["elements"][eid]["forces"] += np.array(case_res["elements"][eid]["forces"]) * factor
            
            for nid in res["nodes"]:
                res["nodes"][nid]["disp"] = res["nodes"][nid]["disp"].tolist()
                res["nodes"][nid]["reaction"] = res["nodes"][nid]["reaction"].tolist()
            for eid in res["elements"]:
                res["elements"][eid]["forces"] = res["elements"][eid]["forces"].tolist()
                
            self.raw_results[combo_name] = res

    def set_active_result(self, key):
        if key not in self.raw_results: return
        data = self.raw_results[key]
        for nid, node in self.nodes.items():
            if nid in data["nodes"]:
                node.disp = data["nodes"][nid]["disp"]
                node.reaction = data["nodes"][nid]["reaction"]
        for eid, el in self.elements.items():
            if eid in data["elements"]:
                el.forces = data["elements"][eid]["forces"]