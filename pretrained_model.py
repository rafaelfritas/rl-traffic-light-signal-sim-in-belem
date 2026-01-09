# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# SCRIPT DE PRÉ-TREINAMENTO DO AGENTE POR IMITAÇÃO
#
# Autor: Rafael Freitas
# Data: 08 de Setembro de 2025
#
# Descrição:
# Este script utiliza a técnica de Clonagem Comportamental (Behavioral Cloning).
# Ele carrega um conjunto de dados de demonstrações de um especialista (gerado
# por um script anterior) e treina uma política de rede neural para imitar o
# comportamento desse especialista. O resultado é uma política pré-treinada
# que serve como um ponto de partida inteligente para o treinamento com
# Reinforcement Learning.
# -----------------------------------------------------------------------------

# --- Importação de Bibliotecas ---
# Ferramentas para o ambiente de simulação, IA e treinamento por imitação.
import gymnasium as gym
from gymnasium import spaces
import traci
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from imitation.algorithms import bc
from imitation.data import types
import os

# Cria um Gerador de Números Aleatórios (RNG) com uma semente fixa.
# A semente (seed=42) garante que o treinamento seja 100% reprodutível.
rng = np.random.default_rng(42)

# --- Definição do Ambiente Mínimo ---
class SumoEnv(gym.Env):
    """
    Define uma versão simplificada do ambiente SUMO.
    
    Esta classe é necessária apenas para fornecer a 'planta' do ambiente 
    (espaços de observação e ação) para a criação da política de IA. 
    Esta versão não executa a simulação, servindo como um molde.
    """
    def __init__(self):
        super(SumoEnv, self).__init__()
        # Define a estrutura de saídas do agente (6 ações discretas).
        self.traffic_light_id = '433168470'
        self.action_space = spaces.Discrete(6)
        
        # Define a estrutura de entradas do agente (um vetor de 17 números).
        self.lane_ids = [
            '265878421#1_0', '536481097_0', '-265878421#4_0',
            '344930448#5_0', '344930448#5_1'
        ]
        self.observation_space = spaces.Box(low=0, high=1000, shape=(17,), dtype=np.float32)
        
    def reset(self, seed=None, options=None):
        # Método obrigatório da interface, mas não utilizado neste script.
        return self.observation_space.sample(), {}

    def step(self, action):
        # Método obrigatório da interface, mas não utilizado neste script.
        obs = self.observation_space.sample()
        reward = 0
        done = False
        return obs, reward, done, False, {}

# --- Lógica Principal de Pré-Treinamento ---

# 1. Carregar os Dados de Demonstração do Especialista
demonstration_file = "expert_demonstrations.npz"

# Verificação de segurança para garantir que o arquivo de demonstrações existe.
if not os.path.exists(demonstration_file):
    print(f"ERRO: Arquivo '{demonstration_file}' não encontrado.")
    print("Certifique-se de executar o script de coleta de dados do modelo adaptativo primeiro.")
    exit()

print(f"Carregando dados de demonstração de '{demonstration_file}'...")
# Carrega os dados do arquivo .npz para a memória.
expert_data = np.load(demonstration_file, allow_pickle=True)

# Separa os dados carregados em dois arrays: um para as observações (os 'estados') 
# e outro para as ações (as 'decisões' do especialista).
obs_data = expert_data['obs']
acts_data = expert_data['acts']

print(f"{len(obs_data)} demonstrações carregadas.")

# 2. Preparar os Dados para o Treinamento
print("Construindo conjunto de dados de transições...")
# Converte os arrays para uma estrutura de dados padrão (`Transitions`) que a biblioteca `imitation` consegue entender.
# A 'próxima observação' (next_obs) não é usada na Clonagem Comportamental,
# mas a estrutura de dados a exige, então usamos a observação atual como um placeholder.
transitions = types.Transitions(
    obs=obs_data,
    acts=acts_data,
    next_obs=obs_data,
    dones=np.array([False] * len(obs_data)),
    infos=np.array([{}] * len(obs_data))
)

# 3. Configurar o Ambiente e a Política de IA
# Cria um 'ambiente falso' que serve apenas para informar à IA sobre a estrutura de entrada/saída.
env = DummyVecEnv([lambda: SumoEnv()])
# Cria a arquitetura do 'cérebro' da IA (uma Política baseada em MLP), mas com pesos iniciais aleatórios.
# Esta é a nossa 'folha em branco' a ser preenchida.
policy = PPO('MlpPolicy', env).policy

# 4. Configurar o Treinador de Clonagem Comportamental (BC)
# Prepara o 'tutor' que irá conduzir o treinamento. Nós entregamos a ele a estrutura
# do problema, o cérebro em branco, os dados de demonstração (as 'aulas') e o gerador de aleatoriedade.
bc_trainer = bc.BC(
    observation_space=env.observation_space,
    action_space=env.action_space,
    policy=policy,
    demonstrations=transitions,
    rng=rng
)

# 5. Executar o Treinamento
print("\nIniciando o pré-treinamento com Clonagem Comportamental (BC)...")
# Este comando inicia o processo de aprendizado. O tutor irá iterar sobre os dados
# por 50 'épocas', ajustando o cérebro da IA para minimizar a diferença entre
# suas previsões e as ações do especialista.
bc_trainer.train(n_epochs=50, progress_bar=True) 
print("Pré-treinamento concluído.")

# 6. Salvar a Política Pré-Treinada
# Após o treinamento, salva o estado final do 'cérebro' da IA (agora treinado) 
# em um arquivo .pkl. Este arquivo contém todo o conhecimento adquirido.
output_file = "policy_pretrained_bc.pkl"
bc_trainer.policy.save(output_file)
print(f"Política pré-treinada salva em '{output_file}'")