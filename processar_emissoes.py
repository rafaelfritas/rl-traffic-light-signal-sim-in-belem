# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------
# SCRIPT DE PROCESSAMENTO E ANÁLISE DOS DADOS DE EMISSÕES
#
# Autor: Rafael Freitas
# Data: 08 de Setembro de 2025
#
# Descrição:
# Este script é uma ferramenta de pós-processamento. Ele foi projetado para ler
# os arquivos de saída de emissões (.xml) gerados pelas diferentes simulações
# do SUMO (semáforo fixo, adaptativo e RL).
# A função principal é analisar esses arquivos, somar os totais de poluentes
# e consumo de combustível, e apresentar os resultados consolidados em uma
# tabela comparativa, que é impressa no terminal e salva em um arquivo CSV.
# -----------------------------------------------------------------------------

# --- Importação de Bibliotecas ---
import xml.etree.ElementTree as ET # Biblioteca padrão do Python para ler e analisar arquivos XML.
import pandas as pd                 # Biblioteca para manipulação e exibição de dados em tabelas (DataFrames).
import os                           # Funções do sistema operacional, usado aqui para verificar se um arquivo existe.

def analisar_emissoes(nome_arquivo):
    """
    Lê um único arquivo de emissões XML do SUMO, calcula os totais de poluentes
    e consumo de combustível, e retorna os resultados em um formato estruturado.
    
    Args:
        nome_arquivo (str): O caminho para o arquivo .xml a ser analisado.

    Returns:
        dict: Um dicionário com os resultados totais ou None se ocorrer um erro.
    """
    # Verificação de segurança para garantir que o arquivo de entrada existe.
    # Se não existir, avisa o usuário e continua sem causar um erro fatal.
    if not os.path.exists(nome_arquivo):
        print(f"AVISO: O arquivo '{nome_arquivo}' não foi encontrado. Pulando análise.")
        return None
        
    try:
        # Carrega o arquivo XML para a memória.
        tree = ET.parse(nome_arquivo)
        root = tree.getroot()

        # Inicializa as variáveis que irão acumular os totais.
        total_co2_mg = 0
        total_fuel_ml = 0
        total_co_mg = 0
        total_nox_mg = 0

        # O arquivo XML é estruturado por 'timestep' (passo de tempo).
        # Este laço percorre cada segundo da simulação.
        for timestep in root.findall('timestep'):
            # Dentro de cada segundo, percorre cada veículo que estava ativo.
            for vehicle in timestep.findall('vehicle'):
                # Extrai o valor de cada poluente do veículo naquele instante e o
                # soma ao total acumulado. O '0' é um valor padrão caso o atributo não exista.
                total_co2_mg += float(vehicle.get('CO2', 0))
                total_fuel_ml += float(vehicle.get('fuel', 0))
                total_co_mg += float(vehicle.get('CO', 0))
                total_nox_mg += float(vehicle.get('NOx', 0))
        
        # Extrai o nome do modelo (ex: 'FIXO', 'ADAPTATIVO', 'RL') a partir do nome do arquivo
        # para usar como identificador na tabela final.
        modelo = nome_arquivo.replace("emissions_", "").replace(".xml", "").upper()

        # Converte as unidades de miligramas/mililitros para quilogramas/litros/gramas
        # para facilitar a leitura e a apresentação.
        dados = {
            "Modelo": modelo,
            "Combustível (L)": total_fuel_ml / 1000,
            "CO2 (kg)": total_co2_mg / 1_000_000,
            "CO (g)": total_co_mg / 1000,
            "NOx (g)": total_nox_mg / 1000
        }
        return dados

    except Exception as e:
        print(f"Ocorreu um erro ao processar o arquivo '{nome_arquivo}': {e}")
        return None

# --- Ponto de Entrada Principal do Script ---
if __name__ == "__main__":
    
    # Define a lista de arquivos de emissão a serem processados.
    # A ordem nesta lista determinará a ordem das linhas na tabela final.
    arquivos = [
        "emissions_fixo.xml",         # Cenário Base: Semáforo com tempo fixo
        "emissions_adaptativo.xml",   # Cenário 2: Modelo antigo (adaptativo)
        "emissions_rl.xml"            # Cenário 3: Modelo final com IA
    ]
    
    # Lista para armazenar os dicionários de resultados de cada arquivo.
    resultados = []
    print("Iniciando análise dos arquivos de emissões...")
    for arquivo in arquivos:
        resultado = analisar_emissoes(arquivo)
        # Adiciona o resultado à lista apenas se a análise foi bem-sucedida.
        if resultado:
            resultados.append(resultado)
    
    # Se pelo menos um arquivo foi processado com sucesso, gera a tabela.
    if resultados:
        # Usa a biblioteca pandas para criar um DataFrame (tabela) a partir da lista de resultados.
        df_resultados = pd.DataFrame(resultados)
        
        # Arredonda todos os valores numéricos para 2 casas decimais para uma visualização mais limpa.
        df_arredondado = df_resultados.round(2)
        
        # 1. Imprime a tabela formatada diretamente no terminal.
        print("\n--- Tabela Comparativa de Emissões ---")
        print(df_arredondado.to_string(index=False))
        print("---------------------------------------\n")
        
        # 2. Salva a mesma tabela em um arquivo CSV para uso posterior.
        nome_arquivo_saida = "tabela_comparativa_emissoes.csv"
        try:
            # O 'index=False' impede que o pandas salve o índice numérico da tabela no arquivo.
            df_arredondado.to_csv(nome_arquivo_saida, index=False, encoding='utf-8')
            print(f"Tabela comparativa também foi salva em '{nome_arquivo_saida}'")
        except Exception as e:
            print(f"Ocorreu um erro ao salvar o arquivo CSV: {e}")