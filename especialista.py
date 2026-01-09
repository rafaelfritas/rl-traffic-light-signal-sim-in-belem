import traci
import csv
from tqdm import tqdm

# --- CLASSE DE COLETA DE MÉTRICAS (com a correção) ---
class MetricsCollector:
    def __init__(self, traffic_light_id, lane_ids):
        self.traffic_light_id = traffic_light_id
        self.lane_ids = lane_ids
        self.veiculos_info = {}
        self.veiculos_monitorados_tls = {}
        self.final_metrics = []
        self.monitored_edges = {lane.split('_')[0] for lane in self.lane_ids}
        self.edge_to_direction_map = {
            '265878421#1': "Cima", '536481097': "Esquerda",
            '-265878421#4': "Baixo", '344930448#5': "Direita"
        }

    def update(self, step):
        for vid in traci.simulation.getDepartedIDList(): self.veiculos_info[vid] = {"step_inicial": step, "step_final": None}
        for vid in traci.simulation.getArrivedIDList():
            if vid in self.veiculos_info:
                self.veiculos_info[vid]["step_final"] = step
                if vid in self.veiculos_monitorados_tls: self._finalize_vehicle_metrics(vid)
        for vid in traci.vehicle.getIDList():
            road = traci.vehicle.getRoadID(vid); is_monitored = vid in self.veiculos_monitorados_tls
            is_on_monitored_road = road in self.monitored_edges
            if is_on_monitored_road:
                speed = traci.vehicle.getSpeed(vid); is_stopped = speed < 0.1
                if not is_monitored:
                    self.veiculos_monitorados_tls[vid] = {"edge": road, "step_chegada_rua": step, "step_saida_rua": None, "step_chegada_tls": step if is_stopped else 0, "step_saida_tls": 0, "tempo_espera_tls": 1 if is_stopped else 0, "velocidades": [speed], "state": "PARADO" if is_stopped else "ANDANDO"}
                else:
                    monitor = self.veiculos_monitorados_tls[vid]; monitor["velocidades"].append(speed)
                    if is_stopped: monitor["tempo_espera_tls"] += 1
                    prev_state = monitor["state"]; current_state = "PARADO" if is_stopped else "ANDANDO"
                    if prev_state == "ANDANDO" and current_state == "PARADO":
                        if monitor["step_chegada_tls"] == 0: monitor["step_chegada_tls"] = step
                    elif prev_state == "PARADO" and current_state == "ANDANDO":
                        monitor["step_saida_tls"] = step
                    monitor["state"] = current_state
            elif is_monitored and not is_on_monitored_road:
                if self.veiculos_monitorados_tls[vid]["step_saida_rua"] is None:
                    self.veiculos_monitorados_tls[vid]["step_saida_rua"] = step
    
    def _finalize_vehicle_metrics(self, vid):
        if vid not in self.veiculos_monitorados_tls or vid not in self.veiculos_info: return
        info = self.veiculos_monitorados_tls.pop(vid); trip_info = self.veiculos_info[vid]
        media = sum(info["velocidades"]) / len(info["velocidades"]) if info["velocidades"] else 0.0
        direcao = self.edge_to_direction_map.get(info["edge"], "Desconhecida")
        try: vClass = traci.vehicle.getVehicleClass(vid)
        except traci.TraCIException: vClass = "unknown"
        step_saida_rua = info["step_saida_rua"] if info["step_saida_rua"] is not None else trip_info["step_final"]
        chegada_tls = info["step_chegada_tls"]; saida_tls = info["step_saida_tls"]
        if chegada_tls == 0: chegada_tls = saida_tls = step_saida_rua
        elif saida_tls == 0: saida_tls = step_saida_rua
        self.final_metrics.append({"id": vid, "direcao": direcao, "vClass": vClass, "step_chegada_rua": info["step_chegada_rua"], "step_saida_rua": step_saida_rua, "step_chegada_tls": chegada_tls, "step_saida_tls": saida_tls, "tempo_espera_tls": info["tempo_espera_tls"], "step_inicial": trip_info["step_inicial"], "step_final": trip_info["step_final"], "velocidade_media_tls": round(media, 2), "tls_id": self.traffic_light_id})

    # >>> ALTERAÇÃO: Corrigindo o laço para evitar o RuntimeError <<<
    def finalize_remaining(self, final_step):
        # Iteramos sobre uma cópia da lista de chaves.
        for vid in list(self.veiculos_monitorados_tls.keys()):
            if vid in self.veiculos_info and self.veiculos_info[vid].get("step_final") is None:
                self.veiculos_info[vid]["step_final"] = final_step
                self._finalize_vehicle_metrics(vid)

    def save_to_csv(self, filename):
        if not self.final_metrics: print("Nenhuma métrica final coletada."); return
        with open(filename, "w", newline="") as f:
            fieldnames = ["id", "direcao", "vClass", "step_chegada_rua", "step_saida_rua", "step_chegada_tls", "step_saida_tls", "tempo_espera_tls", "step_inicial", "step_final", "velocidade_media_tls", "tls_id"]
            writer = csv.DictWriter(f, fieldnames=fieldnames); writer.writeheader()
            for entrada in tqdm(self.final_metrics, desc=f"Gravando {filename}"): writer.writerow(entrada)
        print(f"Métricas salvas em {filename}")

# ... (o resto do script, com a lógica adaptativa e a execução, permanece o mesmo) ...
tls_state = {"433168470": {"last_change_step": 0}}
def control_adaptive_traffic_light(tls_id, step, min_green=10):
    controlled_lanes = traci.trafficlight.getControlledLanes(tls_id)
    lane_vehicles = {lane: traci.lane.getLastStepVehicleNumber(lane) for lane in controlled_lanes}
    logic = traci.trafficlight.getAllProgramLogics(tls_id)[0]
    phase_scores = [0] * len(logic.phases)
    for i, phase in enumerate(logic.phases):
        green_lanes = [lane for j, lane in enumerate(controlled_lanes) if 'G' in phase.state[j] or 'g' in phase.state[j]]
        phase_scores[i] = sum(lane_vehicles.get(lane, 0) for lane in green_lanes)
    best_phase = phase_scores.index(max(phase_scores))
    current_phase = traci.trafficlight.getPhase(tls_id)
    if best_phase != current_phase and (step - tls_state[tls_id]["last_change_step"]) >= min_green:
        traci.trafficlight.setPhase(tls_id, best_phase)
        tls_state[tls_id]["last_change_step"] = step

def run_simulation():
    SUMO_CMD = ["sumo", "-c", "belem.sumo.cfg", "--emission-output", "emissions_adaptativo.xml"]
    traci.start(SUMO_CMD)
    traffic_light_id = '433168470'
    lane_ids = ['265878421#1_0','536481097_0','-265878421#4_0','344930448#5_0','344930448#5_1']
    collector = MetricsCollector(traffic_light_id, lane_ids)
    step = 0
    with tqdm(total=3600, desc="Simulação (Modelo Adaptativo)") as pbar:
        while step < 3600 and traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep(); step = traci.simulation.getTime()
            collector.update(step)
            if step % 10 == 0: control_adaptive_traffic_light(traffic_light_id, step)
            pbar.n = int(step); pbar.refresh()
    collector.finalize_remaining(3600)
    collector.save_to_csv("metrics_adaptativo.csv")
    traci.close()

if __name__ == "__main__":
    run_simulation()