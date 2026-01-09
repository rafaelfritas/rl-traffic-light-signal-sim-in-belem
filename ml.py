# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# SCRIPT PRINCIPAL DE TREINAMENTO E AVALIAÇÃO DE AGENTE DE RL
#
# Autor: Rafael Freitas
# Data: 08 de Setembro de 2025
#
# Descrição:
# Este script implementa a lógica completa para treinar e avaliar um agente
# de Reinforcement Learning (usando o algoritmo PPO) para o controle inteligente
# de um semáforo na simulação de tráfego de Belém.
# O script é dividido em duas partes principais: treinamento do agente e
# teste de desempenho, com coleta detalhada de métricas.
# -----------------------------------------------------------------------------

# --- Importação de Bibliotecas ---
# Ferramentas para IA, simulação de tráfego e manipulação de dados.
import torch as th
import gymnasium as gym
from gymnasium import spaces
import traci
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
import csv
from tqdm import tqdm
import pickle

# --- Definição do Ambiente de Simulação ---
class SumoEnv(gym.Env):
    """
    Classe que encapsula a simulação do SUMO em um ambiente compatível com a
    biblioteca Gymnasium. Ela serve como a ponte entre o agente de IA e a
    simulação de tráfego, traduzindo ações e observações.
    """
    def __init__(self):
        super(SumoEnv, self).__init__()
        
        # --- Configurações do Ambiente ---
        self.traffic_light_id = '433168470'
        # Define as ações que o agente pode tomar (6 fases possíveis).
        self.action_space = spaces.Discrete(6)
        # Lista das lanes de entrada que serão observadas pelo agente.
        self.lane_ids = ['265878421#1_0','536481097_0','-265878421#4_0','344930448#5_0','344930448#5_1']
        # Mapeamento manual que associa cada lane à fase do semáforo que a libera.
        # Essencial para a lógica de prioridade de veículos de emergência.
        self.LANE_PHASE_MAP = {'265878421#1_0': 0,'-265878421#4_0': 0,'536481097_0': 2,'344930448#5_0': 2,'344930448#5_1': 2}
        # Define o formato das observações que o agente receberá (vetor com 17 valores).
        self.observation_space = spaces.Box(low=0, high=1000, shape=(17,), dtype=np.float32)

        # --- Variáveis de Estado e Coleta de Dados ---
        self.last_change_time = 0
        self.previous_total_waiting_time = 0
        self.veiculos_info = {}
        self.veiculos_monitorados_tls = {}
        self.final_metrics = []
        self.monitored_edges = {lane.split('_')[0] for lane in self.lane_ids}
        self.edge_to_direction_map = {'265878421#1': "Cima", '536481097': "Esquerda",'-265878421#4': "Baixo", '344930448#5': "Direita"}

    def reset(self, seed=None, options=None):
        """
        Reinicia o ambiente para o início de um novo episódio de treinamento ou teste.
        """
        if traci.isLoaded(): 
            traci.close()
        
        # Inicia uma nova instância do SUMO. Habilita a geração de dados de emissões.
        traci.start(["sumo", "-c", "belem.sumo.cfg", "--emission-output", "emissions_rl.xml"])
        
        # Reseta as variáveis de estado e de coleta para um novo episódio limpo.
        self.last_change_time = traci.simulation.getTime()
        self.previous_total_waiting_time = 0
        self.veiculos_info.clear()
        self.veiculos_monitorados_tls.clear()
        self.final_metrics.clear()
        
        return self._get_observation(), {}

    def step(self, action):
        """
        Executa uma ação escolhida pelo agente no ambiente e avança a simulação.
        """
        # Lógica de Prioridade: verifica se há uma emergência antes de qualquer outra coisa.
        override_action = self._check_for_emergency()
        if override_action is not None:
            action = override_action  # A ação da IA é ignorada e substituída.
            if traci.trafficlight.getPhase(self.traffic_light_id) != action:
                self._set_traffic_light(action)

        # Aplica a ação da IA e calcula uma penalidade por troca de fase (para evitar oscilação).
        current_phase = traci.trafficlight.getPhase(self.traffic_light_id)
        change_penalty = 0
        if action != current_phase and override_action is None:
            self._set_traffic_light(action)
            change_penalty = 15

        # Avança a simulação, atualiza os dados dos veículos e calcula a recompensa.
        traci.simulationStep()
        step = traci.simulation.getTime()
        self._handle_departures_arrivals(step)
        self._update_vehicle_states(step)
        
        reward = self._calculate_reward()
        
        # Prepara as informações de retorno para o agente.
        obs = self._get_observation()
        done = traci.simulation.getTime() >= 3600
        final_reward = reward - change_penalty
        
        return obs, final_reward, done, False, {}

    def _handle_departures_arrivals(self, step):
        """
        Gerencia o ciclo de vida dos veículos, registrando o início e o fim de cada viagem.
        """
        # Registra o tempo inicial para veículos que acabaram de entrar na simulação.
        for vid in traci.simulation.getDepartedIDList():
            self.veiculos_info[vid] = {"step_inicial": step, "step_final": None}
        
        # Registra o tempo final para veículos que chegaram ao destino.
        # Se o veículo passou pela área monitorada, dispara a finalização de suas métricas.
        for vid in traci.simulation.getArrivedIDList():
            if vid in self.veiculos_info:
                self.veiculos_info[vid]["step_final"] = step
                if vid in self.veiculos_monitorados_tls:
                    self._finalize_vehicle_metrics(vid)

    def _update_vehicle_states(self, step):
        """
        Função principal de rastreamento. Atualiza as métricas de cada veículo
        ativo que está passando pela área do semáforo.
        """
        for vid in traci.vehicle.getIDList():
            road = traci.vehicle.getRoadID(vid)
            is_monitored = vid in self.veiculos_monitorados_tls
            is_on_monitored_road = road in self.monitored_edges

            # Caso 1: Veículo entra na área monitorada.
            if is_on_monitored_road and not is_monitored:
                speed = traci.vehicle.getSpeed(vid)
                is_stopped = speed < 0.1
                self.veiculos_monitorados_tls[vid] = {
                    "edge": road, "step_chegada_rua": step, "step_saida_rua": None,
                    "step_chegada_tls": step if is_stopped else 0, "step_saida_tls": 0,
                    "tempo_espera_tls": 1 if is_stopped else 0, "velocidades": [speed],
                    "state": "PARADO" if is_stopped else "ANDANDO"
                }
            # Caso 2: Veículo continua na área.
            elif is_on_monitored_road and is_monitored:
                monitor = self.veiculos_monitorados_tls[vid]
                speed = traci.vehicle.getSpeed(vid)
                is_stopped = speed < 0.1
                monitor["velocidades"].append(speed)
                if is_stopped:
                    monitor["tempo_espera_tls"] += 1
                
                # Controla o estado (PARADO/ANDANDO) para registrar chegadas e partidas do TLS.
                prev_state = monitor["state"]
                current_state = "PARADO" if is_stopped else "ANDANDO"
                if prev_state == "ANDANDO" and current_state == "PARADO":
                    if monitor["step_chegada_tls"] == 0:
                        monitor["step_chegada_tls"] = step
                elif prev_state == "PARADO" and current_state == "ANDANDO":
                    monitor["step_saida_tls"] = step
                monitor["state"] = current_state
            
            # Caso 3: Veículo sai da área monitorada.
            elif not is_on_monitored_road and is_monitored:
                if self.veiculos_monitorados_tls[vid]["step_saida_rua"] is None:
                    self.veiculos_monitorados_tls[vid]["step_saida_rua"] = step
    
    def _finalize_vehicle_metrics(self, vid):
        """
        Consolida e salva os dados de um único veículo na lista de métricas finais.
        Esta função é chamada quando a viagem do veículo termina.
        """
        if vid not in self.veiculos_monitorados_tls or vid not in self.veiculos_info:
            return
        
        info = self.veiculos_monitorados_tls.pop(vid)
        trip_info = self.veiculos_info[vid]
        
        media = sum(info["velocidades"]) / len(info["velocidades"]) if info["velocidades"] else 0.0
        direcao = self.edge_to_direction_map.get(info["edge"], "Desconhecida")
        
        try:
            vClass = traci.vehicle.getVehicleClass(vid)
        except traci.TraCIException:
            vClass = "unknown" # Fallback caso o veículo já tenha sido removido.

        # Lógica para tratar casos especiais (veículos que não pararam, etc.).
        step_saida_rua = info["step_saida_rua"] if info["step_saida_rua"] is not None else trip_info["step_final"]
        chegada_tls = info["step_chegada_tls"]
        saida_tls = info["step_saida_tls"]
        if chegada_tls == 0:
            chegada_tls = saida_tls = step_saida_rua
        elif saida_tls == 0:
            saida_tls = step_saida_rua
        
        # Adiciona o registro completo à lista de métricas.
        self.final_metrics.append({
            "id": vid, "direcao": direcao, "vClass": vClass,
            "step_chegada_rua": info["step_chegada_rua"], "step_saida_rua": step_saida_rua,
            "step_chegada_tls": chegada_tls, "step_saida_tls": saida_tls,
            "tempo_espera_tls": info["tempo_espera_tls"],
            "step_inicial": trip_info["step_inicial"], "step_final": trip_info["step_final"],
            "velocidade_media_tls": round(media, 2), "tls_id": self.traffic_light_id
        })

    def _check_for_emergency(self):
        """
        Verifica as lanes de entrada em busca de veículos de emergência.
        """
        for lane_id in self.lane_ids:
            for vid in traci.lane.getLastStepVehicleIDs(lane_id):
                if traci.vehicle.getVehicleClass(vid) == 'emergency':
                    return self.LANE_PHASE_MAP.get(lane_id)
        return None

    def _calculate_reward(self):
        """
        Calcula a 'nota' (recompensa) para o agente com base no estado do trânsito.
        """
        # Recompensa baseada na *redução* do tempo de espera em comparação com o passo anterior.
        total_waiting_time = sum(traci.lane.getWaitingTime(l) for l in self.lane_ids)
        delta_waiting_time = self.previous_total_waiting_time - total_waiting_time
        self.previous_total_waiting_time = total_waiting_time
        
        speeds = []
        [speeds.extend([traci.vehicle.getSpeed(v) for v in traci.lane.getLastStepVehicleIDs(l)]) for l in self.lane_ids]
        avg_speed = np.mean(speeds) if speeds else 0
        
        reward = delta_waiting_time * 0.8 + avg_speed * 0.2
        
        # Aplica uma penalidade severa se algum veículo ultrapassar 60 segundos de espera.
        max_wait_penalty = 0
        for lane_id in self.lane_ids:
            for vid in traci.lane.getLastStepVehicleIDs(lane_id):
                if traci.vehicle.getWaitingTime(vid) > 60:
                    max_wait_penalty -= 100
        
        return reward + max_wait_penalty

    def _get_observation(self):
        """
        Coleta os dados do estado atual do ambiente e os formata para a IA.
        """
        obs = []
        [obs.extend([
            traci.lane.getLastStepVehicleNumber(l),
            traci.lane.getLastStepHaltingNumber(l),
            np.mean([traci.vehicle.getSpeed(v) for v in traci.lane.getLastStepVehicleIDs(l)]) if traci.lane.getLastStepVehicleIDs(l) else 0
        ]) for l in self.lane_ids]
        obs.append(traci.trafficlight.getPhase(self.traffic_light_id))
        obs.append(traci.simulation.getTime() - self.last_change_time)
        return np.array(obs, dtype=np.float32)

    def _set_traffic_light(self, action):
        """
        Envia o comando para alterar a fase do semáforo no SUMO.
        """
        traci.trafficlight.setPhase(self.traffic_light_id, action)
        self.last_change_time = traci.simulation.getTime()

    def close(self):
        """
        Fecha a conexão com o SUMO de forma segura.
        """
        if traci.isLoaded():
            traci.close()

# --- Funções de Controle do Treinamento e Teste ---

def train_model(output_path="ppo_semaforo_final_com_prioridade"):
    """
    Orquestra o processo de treinamento completo do agente de RL.
    """
    env = SumoEnv()
    # Cria um agente PPO com a arquitetura de rede neural e hiperparâmetros definidos.
    model = PPO('MlpPolicy', env, verbose=1, learning_rate=3e-4, n_steps=2048, batch_size=64,
                n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01)
    
    print("\nIniciando treinamento...")
    # Inicia o loop principal de treinamento, onde o agente interage com o ambiente para aprender.
    model.learn(total_timesteps=300000, progress_bar=True)
    
    # Salva o modelo treinado.
    model.save(output_path)
    env.close()
    print(f"Modelo salvo em {output_path}.zip")

def test_model(model_path="ppo_semaforo_final_com_prioridade.zip", output_csv="metrics_rl.csv"):
    """
    Executa uma simulação de avaliação com um agente já treinado para coletar
    as métricas de desempenho final.
    """
    # Carrega o modelo 'mestre' final salvo pelo treinamento.
    model = PPO.load(model_path)
    env = SumoEnv()
    obs, _ = env.reset()
    
    try:
        # Roda a simulação em modo de 'teste' (sem aprendizado), apenas para observar o desempenho.
        pbar = tqdm(total=3600, desc="Testando o Modelo RL")
        while traci.simulation.getMinExpectedNumber() > 0:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, _ = env.step(action)
            pbar.n = int(traci.simulation.getTime())
            pbar.refresh()
            if done:
                break
        pbar.close()
        print("Episódio de teste concluído.")
    finally:
        # Garante a finalização e coleta de dados de qualquer veículo que ainda
        # estava na simulação quando o teste acabou.
        for vid in list(env.veiculos_monitorados_tls.keys()):
            if vid in env.veiculos_info and env.veiculos_info[vid].get("step_final") is None:
                env.veiculos_info[vid]["step_final"] = 3600
                env._finalize_vehicle_metrics(vid)
        env.close()

    # Salva os resultados detalhados da simulação em um arquivo CSV.
    if env.final_metrics:
        print("\nSalvando métricas do teste...")
        with open(output_csv, "w", newline="", encoding='utf-8') as f:
            fieldnames = ["id", "direcao", "vClass", "step_chegada_rua", "step_saida_rua", "step_chegada_tls", "step_saida_tls", "tempo_espera_tls", "step_inicial", "step_final", "velocidade_media_tls", "tls_id"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for entrada in tqdm(env.final_metrics, desc="Gravando CSV"):
                writer.writerow(entrada)
        print(f"Métricas salvas em {output_csv}")
        
        # Calcula e exibe estatísticas resumidas.
        df = pd.DataFrame(env.final_metrics)
        avg_waiting_time = df["tempo_espera_tls"].mean()
        avg_speed = df[df["velocidade_media_tls"] > 0]["velocidade_media_tls"].mean()
        print(f"\nTempo médio de espera (geral): {avg_waiting_time:.2f} segundos")
        print(f"Velocidade média no semáforo: {avg_speed:.2f} m/s")
    else:
        print("Nenhuma métrica coletada.")

# --- Ponto de Entrada Principal do Script ---
if __name__ == "__main__":
    # Comentar a linha indesejada para rodar apenas uma das fases.
    # train_model()
    test_model()