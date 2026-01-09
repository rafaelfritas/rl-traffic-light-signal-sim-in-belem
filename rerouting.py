# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# SCRIPT DE SIMULAÇÃO E COLETA DE DADOS PARA SEMÁFORO ADAPTATIVO
#
# Autor: Rafael Freitas
# Data: 08 de Setembro de 2025
#
# Descrição:
# Este script executa uma simulação de tráfego na cidade de Belém usando o SUMO.
# Ele implementa uma lógica de controle adaptativo para um conjunto de semáforos,
# coleta métricas de desempenho detalhadas (tempo de espera, velocidade) e também
# gera um conjunto de dados de "demonstração" (observação-ação) para ser usado
# no treinamento de um agente de Reinforcement Learning.
# -----------------------------------------------------------------------------

# --- Importação de Bibliotecas ---
# Ferramentas para interagir com a simulação, manipular arquivos e dados.
import traci
import sumolib
import sys
import csv
from collections import defaultdict
import numpy as np
from tqdm import tqdm

# --- Configurações da Simulação ---
# Parâmetros para definir o ambiente e os arquivos do SUMO.
SUMO_BINARY = "sumo-gui"      # Usar "sumo" para rodar sem interface gráfica (mais rápido)
net_file = "belem.net.xml"    # Arquivo de malha viária
route_file = "belem.rou.xml"  # Arquivo de rotas dos veículos
sumo_config = "belem.sumo.cfg"  # Arquivo de configuração principal do SUMO

# --- Parâmetros de Controle e Monitoramento ---
TRAFFIC_LIGHT_INTERVAL = 20  # Intervalo (em segundos) para acionar a lógica adaptativa.
ADAPTIVE_TLS_IDS = [       # Lista de IDs dos semáforos a serem controlados.
    "433168470", "2173956143", "274384574", "370205956", "491424147",
    "433168447", "6952010049", "274384566", "491541690", "491541700"
]

# --- Estruturas de Dados Globais ---
# Dicionários e listas para armazenar os dados coletados durante a simulação.
veiculos_info = {}              # Rastreia o tempo de vida de cada veículo (início e fim da viagem).
paradas_tls = []                # Lista final com as métricas consolidadas de cada veículo.
veiculos_monitorados_tls = {}   # Dicionário para monitorar ativamente os veículos na área de um semáforo.
demonstrations = []             # Armazena os pares (observação, ação) para o treinamento da IA.

# Mapeia os IDs das ruas (edges) do SUMO para direções legíveis (ex: "Cima", "Baixo").
EDGES_NOMEADAS = {
    "esquerda": ["-536481097", "536481097"], "cima": ["-265878421#1", "265878421#1"],
    "baixo": ["265878421#4", "-265878421#4"], "direita": ["344930448#5", "-344930448#5"],
}

# Mantém o estado de cada semáforo, como o último momento em que a fase foi trocada.
tls_state = {tls_id: {"last_phase": 0, "last_change_step": 0} for tls_id in ADAPTIVE_TLS_IDS}

def get_rl_observation_from_state(tls_id, step):
    """
    Captura o estado atual de um semáforo no formato exato que o ambiente de
    Reinforcement Learning (RL) espera.
    Isso é necessário para criar um conjunto de dados de treinamento consistente.
    """
    obs = []
    # Define as lanes específicas do cruzamento de interesse para a IA.
    rl_lane_ids = [
        '265878421#1_0', '536481097_0', '-265878421#4_0', 
        '344930448#5_0', '344930448#5_1'
    ]
    
    # Coleta métricas de cada lane: n° de veículos, n° de veículos parados e velocidade média.
    for lane_id in rl_lane_ids:
        try:
            num_vehicles = traci.lane.getLastStepVehicleNumber(lane_id)
            halting_vehicles = traci.lane.getLastStepHaltingNumber(lane_id)
            vehicle_ids = traci.lane.getLastStepVehicleIDs(lane_id)
            avg_speed = np.mean([traci.vehicle.getSpeed(veh) for veh in vehicle_ids]) if vehicle_ids else 0
            obs.extend([num_vehicles, halting_vehicles, avg_speed])
        except traci.TraCIException:
            # Tratamento de erro para caso uma lane não exista ou não tenha veículos.
            obs.extend([0, 0, 0])
            
    # Adiciona informações extras ao vetor de observação: a fase atual e o tempo desde a última troca.
    current_phase = traci.trafficlight.getPhase(tls_id)
    obs.append(current_phase)
    time_since_change = step - tls_state[tls_id]["last_change_step"]
    obs.append(time_since_change)
    
    return np.array(obs, dtype=np.float32)

def control_adaptive_traffic_light(tls_id, step, min_green=10):
    """
    Implementa a lógica de controle adaptativo para um único semáforo.
    A estratégia é dar o sinal verde para a fase que atende o maior número de veículos.
    """
    try:
        # Obtém todas as lanes controladas pelo semáforo e conta os veículos em cada uma.
        controlled_lanes = traci.trafficlight.getControlledLanes(tls_id)
        lane_vehicles = {lane: traci.lane.getLastStepVehicleNumber(lane) for lane in controlled_lanes}

        # Avalia cada fase (plano de luzes) possível para o semáforo.
        logic = traci.trafficlight.getAllProgramLogics(tls_id)[0]
        phase_scores = [0] * len(logic.phases)

        for i, phase in enumerate(logic.phases):
            # Para cada fase, identifica quais lanes ficariam com o sinal verde.
            green_lanes = [lane for j, lane in enumerate(controlled_lanes) if 'G' in phase.state[j] or 'g' in phase.state[j]]
            # Calcula uma 'pontuação' para a fase, somando os carros nas lanes que seriam liberadas.
            phase_scores[i] = sum(lane_vehicles.get(lane, 0) for lane in green_lanes)

        # Escolhe a fase com a maior pontuação como a melhor ação a ser tomada.
        best_phase = phase_scores.index(max(phase_scores))
        current_phase = traci.trafficlight.getPhase(tls_id)
        time_since_last_change = step - tls_state[tls_id]["last_change_step"]

        # Se o semáforo de interesse da IA for controlado, salva a 'aula' (observação, ação).
        if tls_id == "433168470":
            observation = get_rl_observation_from_state(tls_id, step)
            expert_action = best_phase
            demonstrations.append({'obs': observation, 'acts': np.array(expert_action, dtype=np.int64)})

        # Aplica a nova fase no SUMO, se for diferente da atual e se o tempo mínimo de verde foi respeitado.
        if best_phase != current_phase and time_since_last_change >= min_green:
            traci.trafficlight.setPhase(tls_id, best_phase)
            tls_state[tls_id]["last_phase"] = best_phase
            tls_state[tls_id]["last_change_step"] = step
            
    except Exception as e:
        print(f"Erro no controle adaptativo do semáforo {tls_id}: {e}")

def run_simulation():
    """
    Função principal que orquestra a execução da simulação e a coleta de dados.
    """
    step = 0
    EDGE_TO_TLS = {}
    
    # Cria um mapa de 'rua -> semáforo' para facilitar a identificação de qual semáforo um veículo se aproxima.
    for tls_id in ADAPTIVE_TLS_IDS:
        try:
            for lane in traci.trafficlight.getControlledLanes(tls_id):
                EDGE_TO_TLS[lane.split("_")[0]] = tls_id
        except Exception as e:
            print(f"Erro ao mapear edges do semáforo {tls_id}: {e}")

    # O loop principal roda por no máximo 3600 segundos ou enquanto houver carros na simulação.
    with tqdm(total=3600, desc="Executando Simulação") as pbar:
        while traci.simulation.getMinExpectedNumber() > 0 and step < 3600:
            # Avança a simulação em um segundo.
            traci.simulationStep()
            step = traci.simulation.getTime()

            # A cada intervalo definido, aciona a lógica de controle adaptativo.
            if step % TRAFFIC_LIGHT_INTERVAL == 0:
                for tls_id in ADAPTIVE_TLS_IDS:
                    control_adaptive_traffic_light(tls_id, step)

            # --- Seção de Rastreamento de Veículos ---
            # Este bloco rastreia cada veículo individualmente para coletar métricas detalhadas.
            for vid in traci.vehicle.getIDList():
                # Registra o momento em que um novo veículo entra na simulação.
                if vid not in veiculos_info: 
                    veiculos_info[vid] = {"step_inicial": step, "step_final": None}
                
                road = traci.vehicle.getRoadID(vid)
                speed = traci.vehicle.getSpeed(vid)

                # Se o veículo está em uma rua monitorada, atualiza suas métricas.
                if road in EDGE_TO_TLS:
                    tls_id = EDGE_TO_TLS[road]
                    if vid not in veiculos_monitorados_tls:
                        # Inicia o monitoramento para este veículo.
                        veiculos_monitorados_tls[vid] = {
                            "edge": road, "tls_id": tls_id, "step_chegada": step, 
                            "parado": speed == 0, "tempo_parado": 1 if speed == 0 else 0,
                            "velocidades": [speed]
                        }
                    else:
                        # Continua o monitoramento, acumulando dados.
                        monitor = veiculos_monitorados_tls[vid]
                        if monitor["edge"] == road:
                            monitor["velocidades"].append(speed)
                            if speed == 0: 
                                monitor["tempo_parado"] += 1
                
                # Atualiza o último "step" em que o veículo foi visto.
                veiculos_info[vid]["step_final"] = step

            # Processa os veículos que completaram a rota e saíram da simulação.
            for vid in list(veiculos_monitorados_tls):
                if vid not in traci.vehicle.getIDList():
                    info = veiculos_monitorados_tls.pop(vid)
                    media = sum(info["velocidades"]) / len(info["velocidades"]) if info["velocidades"] else 0.0
                    direcao = next((nome for nome, edges in EDGES_NOMEADAS.items() if info["edge"] in edges), "desconhecida")
                    # Consolida os dados e adiciona à lista final de resultados.
                    paradas_tls.append({
                        "id": vid, "direcao": direcao, "step_chegada_tls": info["step_chegada"],
                        "step_saida_tls": veiculos_info[vid]["step_final"],
                        "tempo_espera_tls": info["tempo_parado"],
                        "step_inicial": veiculos_info[vid]["step_inicial"],
                        "step_final": veiculos_info[vid]["step_final"],
                        "velocidade_media_tls": round(media, 2), "tls_id": info["tls_id"]
                    })
            
            pbar.update(1)

    # Fecha a conexão com o SUMO ao final da simulação.
    traci.close()
    print("\nSimulação finalizada.")

    # --- Seção de Processamento e Salvamento de Dados ---

    # Processa e salva os dados coletados para o treinamento por imitação (Behavioral Cloning).
    if demonstrations:
        print("\nProcessando dados de demonstração para salvamento...")
        obs_list = []
        acts_list = []
        for d in tqdm(demonstrations, desc="Preparando Dados NPZ"):
            obs_list.append(d['obs'])
            acts_list.append(d['acts'])
        
        data_to_save = {'obs': np.array(obs_list), 'acts': np.array(acts_list)}
        
        print("Salvando arquivo 'expert_demonstrations.npz'...")
        np.savez_compressed("expert_demonstrations.npz", **data_to_save)
        print(f"{len(demonstrations)} demonstrações salvas com sucesso.")

    # Processa e salva as métricas de desempenho da simulação em um arquivo CSV.
    print("\nSalvando métricas da simulação no arquivo CSV...")
    with open("paradas_tls_adaptativo.csv", "w", newline="", encoding='utf-8') as f:
        fieldnames = [
            "id", "direcao", "step_chegada_tls", "step_saida_tls",
            "tempo_espera_tls", "step_inicial", "step_final",
            "velocidade_media_tls", "tls_id"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for entrada in tqdm(paradas_tls, desc="Gravando CSV"):
            writer.writerow(entrada)

    print("\nMétricas da simulação adaptativa salvas em 'paradas_tls_adaptativo.csv'")
    print("Processo concluído.")

# --- Ponto de Entrada do Script ---
if __name__ == "__main__":
    # Estrutura para garantir que a simulação seja iniciada corretamente e que a conexão
    # com o SUMO seja sempre fechada, mesmo em caso de erro.
    try:
        sumo_cmd = [SUMO_BINARY, "-c", sumo_config, "--start", "--quit-on-end"]
        traci.start(sumo_cmd)
        run_simulation()
    except Exception as e:
        print(f"Ocorreu um erro: {e}")
    finally:
        if traci.isLoaded():
            traci.close()