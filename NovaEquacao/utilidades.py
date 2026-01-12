# -*- coding: utf-8 -*-
"""
Funções Utilitárias - Equação Diferencial de Wilcke
Autor: Luiz Tiago Wilcke

Módulo contendo funções auxiliares para operações matemáticas e manipulação de dados.
"""

import numpy as np
from typing import Tuple, Optional, Callable

# =============================================================================
# OPERADORES DIFERENCIAIS
# =============================================================================

def laplaciano_2d(campo: np.ndarray, dx: float = 1.0, dy: float = 1.0) -> np.ndarray:
    """
    Calcula o Laplaciano (∇²) de um campo 2D usando diferenças finitas centrais.
    
    ∇²ψ = ∂²ψ/∂x² + ∂²ψ/∂y²
    
    Args:
        campo: Array 2D representando o campo escalar
        dx: Espaçamento na direção x
        dy: Espaçamento na direção y
    
    Returns:
        Array 2D com o Laplaciano calculado
    """
    laplaciano = np.zeros_like(campo)
    
    # Derivada segunda em x (∂²ψ/∂x²)
    laplaciano[1:-1, :] += (campo[2:, :] - 2*campo[1:-1, :] + campo[:-2, :]) / (dx**2)
    
    # Derivada segunda em y (∂²ψ/∂y²)
    laplaciano[:, 1:-1] += (campo[:, 2:] - 2*campo[:, 1:-1] + campo[:, :-2]) / (dy**2)
    
    # Condições de contorno periódicas
    laplaciano[0, :] = laplaciano[1, :]
    laplaciano[-1, :] = laplaciano[-2, :]
    laplaciano[:, 0] = laplaciano[:, 1]
    laplaciano[:, -1] = laplaciano[:, -2]
    
    return laplaciano

def gradiente_2d(campo: np.ndarray, dx: float = 1.0, dy: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcula o gradiente (∇) de um campo 2D.
    
    Args:
        campo: Array 2D representando o campo escalar
        dx: Espaçamento na direção x
        dy: Espaçamento na direção y
    
    Returns:
        Tupla (grad_x, grad_y) com as componentes do gradiente
    """
    grad_x = np.zeros_like(campo)
    grad_y = np.zeros_like(campo)
    
    # Diferenças centrais
    grad_x[1:-1, :] = (campo[2:, :] - campo[:-2, :]) / (2 * dx)
    grad_y[:, 1:-1] = (campo[:, 2:] - campo[:, :-2]) / (2 * dy)
    
    # Condições de contorno
    grad_x[0, :] = grad_x[1, :]
    grad_x[-1, :] = grad_x[-2, :]
    grad_y[:, 0] = grad_y[:, 1]
    grad_y[:, -1] = grad_y[:, -2]
    
    return grad_x, grad_y

def divergente_2d(campo_x: np.ndarray, campo_y: np.ndarray, 
                   dx: float = 1.0, dy: float = 1.0) -> np.ndarray:
    """
    Calcula a divergência (∇·) de um campo vetorial 2D.
    
    Args:
        campo_x: Componente x do campo vetorial
        campo_y: Componente y do campo vetorial
        dx: Espaçamento na direção x
        dy: Espaçamento na direção y
    
    Returns:
        Array 2D com a divergência calculada
    """
    div = np.zeros_like(campo_x)
    
    # ∂Fx/∂x + ∂Fy/∂y
    div[1:-1, :] += (campo_x[2:, :] - campo_x[:-2, :]) / (2 * dx)
    div[:, 1:-1] += (campo_y[:, 2:] - campo_y[:, :-2]) / (2 * dy)
    
    return div

# =============================================================================
# GERADORES DE RUÍDO
# =============================================================================

def ruido_branco_gaussiano(forma: Tuple[int, ...], sigma: float = 1.0) -> np.ndarray:
    """
    Gera ruído branco gaussiano para simulações estocásticas.
    
    Args:
        forma: Forma do array de saída
        sigma: Desvio padrão do ruído
    
    Returns:
        Array com ruído gaussiano
    """
    return np.random.normal(0, sigma, forma)

def movimento_browniano_fracionario(n_pontos: int, H: float = 0.5) -> np.ndarray:
    """
    Gera uma trajetória de movimento Browniano fracionário usando o método de Cholesky.
    
    O expoente de Hurst H controla a correlação:
    - H < 0.5: anti-persistente (mean-reverting)
    - H = 0.5: movimento Browniano padrão (sem memória)
    - H > 0.5: persistente (tendência a continuar)
    
    Args:
        n_pontos: Número de pontos da trajetória
        H: Expoente de Hurst (0 < H < 1)
    
    Returns:
        Array com a trajetória do fBm
    """
    # Matriz de covariância para fBm
    def covariancia(i, j, H):
        return 0.5 * (abs(i)**(2*H) + abs(j)**(2*H) - abs(i-j)**(2*H))
    
    # Construir matriz de covariância
    indices = np.arange(n_pontos)
    matriz_cov = np.zeros((n_pontos, n_pontos))
    
    for i in range(n_pontos):
        for j in range(n_pontos):
            matriz_cov[i, j] = covariancia(i, j, H)
    
    # Adicionar pequena regularização para estabilidade numérica
    matriz_cov += np.eye(n_pontos) * 1e-10
    
    # Decomposição de Cholesky
    try:
        L = np.linalg.cholesky(matriz_cov)
    except np.linalg.LinAlgError:
        # Fallback para SVD se Cholesky falhar
        U, S, Vt = np.linalg.svd(matriz_cov)
        L = U @ np.diag(np.sqrt(np.maximum(S, 0)))
    
    # Gerar incrementos normais e transformar
    incrementos_normais = np.random.randn(n_pontos)
    fbm = L @ incrementos_normais
    
    return fbm

# =============================================================================
# FUNÇÕES DE ACOPLAMENTO
# =============================================================================

def funcao_acoplamento_galaxia(psi: np.ndarray, r: np.ndarray, 
                                 omega_zero: float, kappa: float) -> np.ndarray:
    """
    Função de acoplamento f(Ψ) para galáxias.
    
    f(Ψ) = Ω(r) + κ ln(1 + |Ψ|)
    
    Args:
        psi: Campo de estado
        r: Coordenada radial
        omega_zero: Velocidade angular base
        kappa: Parâmetro de espiral
    
    Returns:
        Função de acoplamento avaliada
    """
    # Curva de rotação galáctica (perfil plano com núcleo)
    omega_r = omega_zero * r / np.sqrt(1 + r**2)
    
    # Termo de espiral logarítmica
    termo_espiral = kappa * np.log(1 + np.abs(psi) + 1e-10)
    
    return omega_r + termo_espiral

def funcao_acoplamento_formigueiro(psi: np.ndarray, r: np.ndarray,
                                     lambda_fer: float, mu: float) -> np.ndarray:
    """
    Função de acoplamento f(Ψ) para formigueiros.
    
    f(Ψ) = tanh(λ|Ψ|) · exp(-μr)
    
    Args:
        psi: Campo de feromônios
        r: Distância ao centro/ninho
        lambda_fer: Intensidade de atração
        mu: Taxa de decaimento espacial
    
    Returns:
        Função de acoplamento avaliada
    """
    atracao = np.tanh(lambda_fer * np.abs(psi))
    decaimento = np.exp(-mu * r)
    
    return atracao * decaimento

def funcao_acoplamento_mercado(psi: np.ndarray, H: float, nu: float) -> np.ndarray:
    """
    Função de acoplamento f(Ψ) para mercados financeiros.
    
    f(Ψ) = ν |Ψ|^(2H-1)
    
    Args:
        psi: Campo de preços/volatilidade
        H: Expoente de Hurst
        nu: Parâmetro de volatilidade
    
    Returns:
        Função de acoplamento avaliada
    """
    # Evitar divisão por zero
    psi_abs = np.abs(psi) + 1e-10
    
    return nu * np.power(psi_abs, 2*H - 1)

# =============================================================================
# COORDENADAS E GRADES
# =============================================================================

def criar_grade_cartesiana(tamanho: int, limite: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cria grade cartesiana 2D centrada na origem.
    
    Args:
        tamanho: Número de pontos em cada dimensão
        limite: Valor máximo das coordenadas
    
    Returns:
        Tupla (X, Y) com as coordenadas
    """
    x = np.linspace(-limite, limite, tamanho)
    y = np.linspace(-limite, limite, tamanho)
    X, Y = np.meshgrid(x, y)
    return X, Y

def criar_grade_polar(tamanho: int, raio_max: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Cria grade em coordenadas polares mapeada para cartesianas.
    
    Args:
        tamanho: Número de pontos em cada dimensão
        raio_max: Raio máximo
    
    Returns:
        Tupla (X, Y, R, Theta) com coordenadas cartesianas e polares
    """
    X, Y = criar_grade_cartesiana(tamanho, raio_max)
    R = np.sqrt(X**2 + Y**2)
    Theta = np.arctan2(Y, X)
    return X, Y, R, Theta

# =============================================================================
# ANÁLISE ESTATÍSTICA
# =============================================================================

def calcular_media_movel(dados: np.ndarray, janela: int) -> np.ndarray:
    """
    Calcula média móvel de uma série temporal.
    
    Args:
        dados: Array 1D com os dados
        janela: Tamanho da janela de média
    
    Returns:
        Array com a média móvel
    """
    kernel = np.ones(janela) / janela
    return np.convolve(dados, kernel, mode='valid')

def calcular_volatilidade_rolling(retornos: np.ndarray, janela: int) -> np.ndarray:
    """
    Calcula volatilidade rolling (desvio padrão móvel).
    
    Args:
        retornos: Array com retornos
        janela: Tamanho da janela
    
    Returns:
        Array com volatilidade rolling
    """
    volatilidade = np.zeros(len(retornos) - janela + 1)
    for i in range(len(volatilidade)):
        volatilidade[i] = np.std(retornos[i:i+janela])
    return volatilidade

def calcular_expoente_hurst(serie: np.ndarray) -> float:
    """
    Estima o expoente de Hurst usando R/S analysis.
    
    Args:
        serie: Série temporal
    
    Returns:
        Expoente de Hurst estimado
    """
    n = len(serie)
    if n < 20:
        return 0.5  # Valor padrão para séries muito curtas
    
    # Range/Standard deviation analysis
    tamanhos = []
    rs_valores = []
    
    for tamanho in [int(n/k) for k in range(2, n//4) if n//k >= 8]:
        n_blocos = n // tamanho
        rs_bloco = []
        
        for i in range(n_blocos):
            bloco = serie[i*tamanho:(i+1)*tamanho]
            media = np.mean(bloco)
            
            # Série de desvios acumulados
            desvios = bloco - media
            acumulado = np.cumsum(desvios)
            
            # Range e desvio padrão
            R = np.max(acumulado) - np.min(acumulado)
            S = np.std(bloco)
            
            if S > 0:
                rs_bloco.append(R / S)
        
        if rs_bloco:
            tamanhos.append(tamanho)
            rs_valores.append(np.mean(rs_bloco))
    
    if len(tamanhos) < 3:
        return 0.5
    
    # Regressão log-log
    log_n = np.log(tamanhos)
    log_rs = np.log(rs_valores)
    
    # Ajuste linear: log(R/S) = H * log(n) + c
    coef = np.polyfit(log_n, log_rs, 1)
    H = coef[0]
    
    return np.clip(H, 0.0, 1.0)

# =============================================================================
# NORMALIZAÇÃO E TRANSFORMAÇÕES
# =============================================================================

def normalizar_campo(campo: np.ndarray) -> np.ndarray:
    """
    Normaliza campo para intervalo [0, 1].
    """
    min_val = np.min(campo)
    max_val = np.max(campo)
    if max_val - min_val < 1e-10:
        return np.zeros_like(campo)
    return (campo - min_val) / (max_val - min_val)

def suavizar_campo(campo: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """
    Aplica suavização gaussiana ao campo.
    """
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(campo, sigma=sigma)
