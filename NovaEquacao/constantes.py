# -*- coding: utf-8 -*-
"""
Constantes Físicas e Parâmetros - Equação Diferencial de Wilcke
Autor: Luiz Tiago Wilcke

Módulo contendo todas as constantes e parâmetros utilizados nas simulações.
"""

import numpy as np

# =============================================================================
# CONSTANTES UNIVERSAIS DA EQUAÇÃO DE WILCKE
# =============================================================================

# Coeficiente de difusão/dispersão
ALFA_PADRAO = 0.1

# Parâmetro de auto-interação
BETA_PADRAO = 1.0

# Coeficiente de advecção não-linear
GAMA_PADRAO = 0.5

# Intensidade do ruído estocástico
SIGMA_PADRAO = 0.05

# =============================================================================
# PARÂMETROS PARA GALÁXIAS
# =============================================================================

# Velocidade angular base (rad/unidade de tempo)
OMEGA_ZERO_GALAXIA = 0.1

# Parâmetro de espiral (pitch angle)
KAPPA_ESPIRAL = 0.3

# Raio característico da galáxia (unidades arbitrárias)
RAIO_GALAXIA = 50.0

# Número de braços espirais
NUM_BRACOS_ESPIRAIS = 2

# Massa do núcleo galáctico (unidades normalizadas)
MASSA_NUCLEO = 1.0

# =============================================================================
# PARÂMETROS PARA FORMIGUEIROS
# =============================================================================

# Intensidade da atração por feromônios
LAMBDA_FEROMONIO = 2.0

# Taxa de decaimento exponencial do feromônio
MU_DECAIMENTO = 0.1

# Taxa de evaporação do feromônio
TAXA_EVAPORACAO = 0.01

# Intensidade de deposição de feromônio
TAXA_DEPOSICAO = 0.5

# Número de formigas na simulação
NUM_FORMIGAS = 100

# Velocidade média das formigas
VELOCIDADE_FORMIGA = 1.0

# Raio de percepção das formigas
RAIO_PERCEPCAO = 3.0

# =============================================================================
# PARÂMETROS PARA MERCADOS FINANCEIROS
# =============================================================================

# Expoente de Hurst (memória longa, H=0.5 é movimento browniano)
EXPOENTE_HURST = 0.7

# Parâmetro de volatilidade (nu)
NU_VOLATILIDADE = 0.2

# Preço inicial do ativo
PRECO_INICIAL = 100.0

# Taxa livre de risco (anualizada)
TAXA_LIVRE_RISCO = 0.02

# Volatilidade base do mercado
VOLATILIDADE_BASE = 0.15

# Dias de simulação
DIAS_SIMULACAO = 252  # Um ano de trading

# =============================================================================
# PARÂMETROS NUMÉRICOS
# =============================================================================

# Passo de tempo para integração
DT_PADRAO = 0.01

# Resolução espacial para grades 2D
RESOLUCAO_GRADE = 100

# Número de passos de simulação
NUM_PASSOS_PADRAO = 1000

# Tolerância numérica
TOLERANCIA = 1e-8

# Semente para reprodutibilidade
SEMENTE_ALEATORIA = 42

# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================

def obter_parametros_galaxia():
    """Retorna dicionário com parâmetros para simulação de galáxia."""
    return {
        'alfa': ALFA_PADRAO * 2.0,  # Maior difusão para galáxias
        'beta': BETA_PADRAO * 0.5,
        'gama': GAMA_PADRAO,
        'sigma': SIGMA_PADRAO * 0.1,  # Menos ruído
        'omega_zero': OMEGA_ZERO_GALAXIA,
        'kappa': KAPPA_ESPIRAL,
        'raio': RAIO_GALAXIA,
        'num_bracos': NUM_BRACOS_ESPIRAIS,
        'massa_nucleo': MASSA_NUCLEO,
        'dt': DT_PADRAO,
        'resolucao': RESOLUCAO_GRADE,
        'num_passos': NUM_PASSOS_PADRAO * 2
    }

def obter_parametros_formigueiro():
    """Retorna dicionário com parâmetros para simulação de formigueiro."""
    return {
        'alfa': ALFA_PADRAO,
        'beta': BETA_PADRAO * 0.3,
        'gama': GAMA_PADRAO * 2.0,  # Maior advecção para formigueiros
        'sigma': SIGMA_PADRAO,
        'lambda_fer': LAMBDA_FEROMONIO,
        'mu': MU_DECAIMENTO,
        'taxa_evap': TAXA_EVAPORACAO,
        'taxa_dep': TAXA_DEPOSICAO,
        'num_formigas': NUM_FORMIGAS,
        'velocidade': VELOCIDADE_FORMIGA,
        'raio_percepcao': RAIO_PERCEPCAO,
        'dt': DT_PADRAO,
        'resolucao': RESOLUCAO_GRADE,
        'num_passos': NUM_PASSOS_PADRAO
    }

def obter_parametros_mercado():
    """Retorna dicionário com parâmetros para simulação de mercado."""
    return {
        'alfa': ALFA_PADRAO * 0.5,
        'beta': BETA_PADRAO,
        'gama': GAMA_PADRAO,
        'sigma': SIGMA_PADRAO * 3.0,  # Mais ruído para mercados
        'H': EXPOENTE_HURST,
        'nu': NU_VOLATILIDADE,
        'preco_inicial': PRECO_INICIAL,
        'taxa_risco': TAXA_LIVRE_RISCO,
        'volatilidade': VOLATILIDADE_BASE,
        'dias': DIAS_SIMULACAO,
        'dt': 1.0 / DIAS_SIMULACAO,  # Passo diário
        'num_passos': DIAS_SIMULACAO
    }

# Configurar numpy para reprodutibilidade
np.random.seed(SEMENTE_ALEATORIA)
