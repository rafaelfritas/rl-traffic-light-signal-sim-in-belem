# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# SCRIPT DE COLETA DE MÉTRICAS PARA SEMÁFORO DE TEMPO FIXO (BASELINE)
#
# Autor: Rafael Freitas
# Data: 08 de Setembro de 2025
#
# Descrição:
# Este script executa uma simulação de tráfego de linha de base (baseline)
# utilizando o programa de tempo fixo padrão do SUMO para os semáforos.
# Ele não implementa nenhuma lógica de controle inteligente. Seu único propósito
# é coletar um conjunto completo de métricas de desempenho e emissões para
# este cenário, servindo como o principal ponto de comparação para avaliar
# a eficácia dos modelos de semáforos inteligentes.
# -----------------------------------------------------------------------------

# --- Importação de Bibliotecas ---
import traci
import csv
from tqdm import tqdm

# --- Classe de Coleta de Métricas ---
class MetricsCollector:
    """
    Uma classe dedicada para encapsular toda a lógica de rastreamento de veículos
    e coleta de métricas detalhadas. Garante que a coleta de dados seja
    consistente entre diferentes scripts de simulação.
    """
    def __init__(self, traffic_light_id, lane_ids):
        # Inicializa a classe com as informações do cruzamento a ser monitorado.
        self.traffic_light_id = traffic_light_id
        self.lane_ids = lane_ids
        
        # Estruturas de dados para armazenar as informações durante a simulação.
        self.veiculos_info = {}              # Rastreia o tempo de vida completo de cada veículo.
        self.veiculos_monitorados_tls = {}   # Monitora ativamente os veículos na área do semáforo.
        self.final_metrics = []                # Lista com os dados consolidados prontos para salvar.

        # Mapeamentos para facilitar a conversão de IDs do SUMO para dados legíveis.
        self.monitored_edges = {lane.split('_')[0] for lane in self.lane_ids}
        self.edge_to_direction_map = {
            '265878421#1': "Cima", '536481097': "Esquerda",
            '-265878421#4': "Baixo", '344930448#5': "Direita"
        }

    def update(self, step):
        """
        Método principal chamado a cada passo da simulação para atualizar todos os dados.
        """
        # Gerencia o ciclo de vida dos veículos (entrada e saída da simulação).
        for vid in traci.simulation.getDepartedIDList():
            self.veiculos_info[vid] = {"step_inicial": step, "step_final": None}
        for vid in traci.simulation.getArrivedIDList():
            if vid in self.veiculos_info:
                self.veiculos_info[vid]["step_final"] = step
                # Se o veículo que chegou estava sendo monitorado, finaliza suas métricas.
                if vid in self.veiculos_monitorados_tls:
                    self._finalize_vehicle_metrics(vid)
        
        # Atualiza o estado de cada veículo ativo no mapa.
        for vid in traci.vehicle.getIDList():
            road = traci.vehicle.getRoadID(vid)
            is_monitored = vid in self.veiculos_monitorados_tls
            is_on_monitored_road = road in self.monitored_edges

            # Caso 1: Veículo entra na área monitorada.
            if is_on_monitored_road and not is_monitored:
                speed = traci.vehicle.getSpeed(vid)
                is_stopped = speed < 0.1
                # Inicia um novo registro de monitoramento para este veículo.
                self.veiculos_monitorados_tls[vid] = {
                    "edge": road, "step_chegada_rua": step, "step_saida_rua": None,
                    "step_chegada_tls": step if is_stopped else 0, "step_saida_tls": 0,
                    "tempo_espera_tls": 1 if is_stopped else 0, "velocidades": [speed],
                    "state": "PARADO" if is_stopped else "ANDANDO"
                }
            # Caso 2: Veículo continua na área monitorada.
            elif is_on_monitored_road and is_monitored:
                monitor = self.veiculos_monitorados_tls[vid]
                speed = traci.vehicle.getSpeed(vid)
                is_stopped = speed < 0.1
                monitor["velocidades"].append(speed)
                if is_stopped:
                    monitor["tempo_espera_tls"] += 1
                
                # Controla o estado (PARADO/ANDANDO) para registrar paradas e partidas.
                prev_state = monitor["state"]
                current_state = "PARADO" if is_stopped else "ANDANDO"
                if prev_state == "ANDANDO" and current_state == "PARADO":
                    if monitor["step_chegada_tls"] == 0: monitor["step_chegada_tls"] = step
                elif prev_state == "PARADO" and current_state == "ANDANDO":
                    monitor["step_saida_tls"] = step
                monitor["state"] = current_state
            
            # Caso 3: Veículo acabou de sair da área monitorada.
            elif not is_on_monitored_road and is_monitored:
                # Registra o tempo de saída da rua.
                if self.veiculos_monitorados_tls[vid]["step_saida_rua"] is None:
                    self.veiculos_monitorados_tls[vid]["step_saida_rua"] = step
    
    def _finalize_vehicle_metrics(self, vid):
        """
        Consolida os dados de um veículo que completou sua viagem e o adiciona
        à lista de métricas finais.
        """
        if vid not in self.veiculos_monitorados_tls or vid not in self.veiculos_info: return
        
        info = self.veiculos_monitorados_tls.pop(vid)
        trip_info = self.veiculos_info[vid]
        
        media = sum(info["velocidades"]) / len(info["velocidades"]) if info["velocidades"] else 0.0
        direcao = self.edge_to_direction_map.get(info["edge"], "Desconhecida")
        
        try:
            vClass = traci.vehicle.getVehicleClass(vid)
        except traci.TraCIException:
            vClass = "unknown" # Caso o veículo já tenha sido removido da simulação.

        # Lógica para tratar e formatar os dados finais antes de salvar.
        step_saida_rua = info["step_saida_rua"] if info["step_saida_rua"] is not None else trip_info.get("step_final")
        chegada_tls = info["step_chegada_tls"]; saida_tls = info["step_saida_tls"]
        if chegada_tls == 0:
            chegada_tls = saida_tls = step_saida_rua
        elif saida_tls == 0:
            saida_tls = step_saida_rua
        
        self.final_metrics.append({
            "id": vid, "direcao": direcao, "vClass": vClass,
            "step_chegada_rua": info["step_chegada_rua"], "step_saida_rua": step_saida_rua,
            "step_chegada_tls": chegada_tls, "step_saida_tls": saida_tls,
            "tempo_espera_tls": info["tempo_espera_tls"],
            "step_inicial": trip_info["step_inicial"], "step_final": trip_info["step_final"],
            "velocidade_media_tls": round(media, 2), "tls_id": self.traffic_light_id
        })

    def finalize_remaining(self, final_step):
        """
        Processa os dados de qualquer veículo que ainda estava sendo monitorado
        quando a simulação terminou.
        """
        for vid in list(self.veiculos_monitorados_tls.keys()):
            if vid in self.veiculos_info and self.veiculos_info[vid].get("step_final") is None:
                self.veiculos_info[vid]["step_final"] = final_step
            self._finalize_vehicle_metrics(vid)

    def save_to_csv(self, filename):
        """
        Salva a lista de métricas finais em um arquivo CSV.
        """
        if not self.final_metrics:
            print("Nenhuma métrica final coletada.")
            return
        
        with open(filename, "w", newline="", encoding='utf-8') as f:
            fieldnames = ["id", "direcao", "vClass", "step_chegada_rua", "step_saida_rua", "step_chegada_tls", "step_saida_tls", "tempo_espera_tls", "step_inicial", "step_final", "velocidade_media_tls", "tls_id"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for entrada in tqdm(self.final_metrics, desc=f"Gravando {filename}"):
                writer.writerow(entrada)
        print(f"Métricas salvas em {filename}")

# --- Função de Execução Principal ---
def run_simulation():
    """
    Orquestra a simulação do início ao fim.
    """
    # Comando para iniciar o SUMO, com a geração de emissões ativada.
    SUMO_CMD = ["sumo", "-c", "belem.sumo.cfg", "--emission-output", "emissions_fixo.xml"]
    traci.start(SUMO_CMD)
    
    # Define o cruzamento que será monitorado.
    traffic_light_id = '433168470'
    lane_ids = ['265878421#1_0','536481097_0','-265878421#4_0','344930448#5_0','344930448#5_1']
    
    # Cria o objeto que fará a coleta de dados.
    collector = MetricsCollector(traffic_light_id, lane_ids)
    
    step = 0
    # Loop principal: roda por 1h (3600s) ou até não haver mais carros.
    with tqdm(total=3600, desc="Simulação (Semáforo Fixo)") as pbar:
        while step < 3600 and traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()
            step = traci.simulation.getTime()
            # A cada passo, chama o coletor para atualizar suas anotações.
            collector.update(step)
            # Nenhuma lógica de controle é aplicada aqui; o SUMO usa o programa padrão do semáforo.
            pbar.n = int(step)
            pbar.refresh()

    # Ao final, finaliza os dados restantes e salva o arquivo CSV.
    collector.finalize_remaining(3600)
    collector.save_to_csv("metrics_fixo.csv")
    traci.close()

# --- Ponto de Entrada do Script ---
if __name__ == "__main__":
    run_simulation()