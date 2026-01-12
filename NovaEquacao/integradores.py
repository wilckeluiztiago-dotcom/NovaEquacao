# -*- coding: utf-8 -*-
"""
Integradores Numéricos - Equação Diferencial de Wilcke
Autor: Luiz Tiago Wilcke

Módulo contendo métodos numéricos para integração das equações diferenciais estocásticas.
"""

import numpy as np
from typing import Callable, Tuple, Optional

# =============================================================================
# INTEGRADORES PARA EDEs ESTOCÁSTICAS
# =============================================================================

class IntegradorEulerMaruyama:
    """
    Integrador de Euler-Maruyama para Equações Diferenciais Estocásticas.
    
    Método de primeira ordem para SDEs:
    dX = f(X,t)dt + g(X,t)dW
    
    Onde dW é um incremento de Wiener (ruído branco).
    """
    
    def __init__(self, dt: float = 0.01):
        """
        Inicializa o integrador.
        
        Args:
            dt: Passo de tempo
        """
        self.dt = dt
        self.sqrt_dt = np.sqrt(dt)
    
    def passo(self, x: np.ndarray, t: float, 
              f_deriva: Callable, g_difusao: Callable,
              *args, **kwargs) -> np.ndarray:
        """
        Executa um passo de integração.
        
        Args:
            x: Estado atual
            t: Tempo atual
            f_deriva: Função de deriva f(x, t)
            g_difusao: Função de difusão g(x, t)
            *args, **kwargs: Argumentos adicionais para as funções
        
        Returns:
            Novo estado após o passo
        """
        # Incremento determinístico
        deriva = f_deriva(x, t, *args, **kwargs)
        
        # Incremento estocástico (ruído branco gaussiano)
        dW = np.random.randn(*x.shape) * self.sqrt_dt
        difusao = g_difusao(x, t, *args, **kwargs)
        
        # Atualização
        x_novo = x + deriva * self.dt + difusao * dW
        
        return x_novo
    
    def integrar(self, x0: np.ndarray, t_final: float,
                 f_deriva: Callable, g_difusao: Callable,
                 salvar_historico: bool = True,
                 *args, **kwargs) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Integra a SDE do tempo 0 até t_final.
        
        Args:
            x0: Estado inicial
            t_final: Tempo final
            f_deriva: Função de deriva
            g_difusao: Função de difusão
            salvar_historico: Se deve salvar todos os estados
        
        Returns:
            Tupla (estado_final, historico) ou (estado_final, None)
        """
        n_passos = int(t_final / self.dt)
        x = x0.copy()
        t = 0.0
        
        if salvar_historico:
            historico = [x0.copy()]
        
        for _ in range(n_passos):
            x = self.passo(x, t, f_deriva, g_difusao, *args, **kwargs)
            t += self.dt
            
            if salvar_historico:
                historico.append(x.copy())
        
        if salvar_historico:
            return x, np.array(historico)
        return x, None


class IntegradorMilstein:
    """
    Integrador de Milstein para SDEs - ordem 1.0 forte.
    
    Inclui termo de correção para maior precisão:
    X_{n+1} = X_n + f(X_n)dt + g(X_n)dW + 0.5*g(X_n)*g'(X_n)*(dW² - dt)
    """
    
    def __init__(self, dt: float = 0.01):
        self.dt = dt
        self.sqrt_dt = np.sqrt(dt)
    
    def passo(self, x: np.ndarray, t: float,
              f_deriva: Callable, g_difusao: Callable,
              g_derivada: Optional[Callable] = None,
              *args, **kwargs) -> np.ndarray:
        """
        Executa um passo de Milstein.
        """
        deriva = f_deriva(x, t, *args, **kwargs)
        difusao = g_difusao(x, t, *args, **kwargs)
        
        # Incremento de Wiener
        dW = np.random.randn(*x.shape) * self.sqrt_dt
        
        # Termo básico de Euler-Maruyama
        x_novo = x + deriva * self.dt + difusao * dW
        
        # Termo de correção de Milstein (se derivada disponível)
        if g_derivada is not None:
            g_prime = g_derivada(x, t, *args, **kwargs)
            x_novo += 0.5 * difusao * g_prime * (dW**2 - self.dt)
        
        return x_novo


class IntegradorRungeKuttaEstocastico:
    """
    Integrador de Runge-Kutta estocástico de ordem 2.0.
    
    Método de Heun estocástico para maior precisão.
    """
    
    def __init__(self, dt: float = 0.01):
        self.dt = dt
        self.sqrt_dt = np.sqrt(dt)
    
    def passo(self, x: np.ndarray, t: float,
              f_deriva: Callable, g_difusao: Callable,
              *args, **kwargs) -> np.ndarray:
        """
        Executa um passo de Heun estocástico.
        """
        # Incremento de Wiener
        dW = np.random.randn(*x.shape) * self.sqrt_dt
        
        # Predição (Euler)
        f1 = f_deriva(x, t, *args, **kwargs)
        g1 = g_difusao(x, t, *args, **kwargs)
        x_pred = x + f1 * self.dt + g1 * dW
        
        # Correção (média das derivadas)
        f2 = f_deriva(x_pred, t + self.dt, *args, **kwargs)
        g2 = g_difusao(x_pred, t + self.dt, *args, **kwargs)
        
        x_novo = x + 0.5 * (f1 + f2) * self.dt + 0.5 * (g1 + g2) * dW
        
        return x_novo


# =============================================================================
# INTEGRADOR ESPECIALIZADO PARA EQUAÇÃO DE WILCKE
# =============================================================================

class IntegradorWilcke:
    """
    Integrador especializado para a Equação Diferencial de Wilcke.
    
    ∂Ψ/∂t = α∇²Ψ + βΨ(1-|Ψ|²) + γ∇·(f(Ψ)∇Ψ) + σξ(x,t)
    
    Combina diferenças finitas espaciais com integração temporal estocástica.
    """
    
    def __init__(self, dt: float = 0.01, dx: float = 1.0, dy: float = 1.0):
        """
        Inicializa o integrador.
        
        Args:
            dt: Passo de tempo
            dx: Espaçamento espacial em x
            dy: Espaçamento espacial em y
        """
        self.dt = dt
        self.dx = dx
        self.dy = dy
        self.sqrt_dt = np.sqrt(dt)
    
    def _laplaciano(self, psi: np.ndarray) -> np.ndarray:
        """Calcula o Laplaciano usando diferenças finitas."""
        lap = np.zeros_like(psi)
        
        # ∂²ψ/∂x²
        lap[1:-1, :] += (psi[2:, :] - 2*psi[1:-1, :] + psi[:-2, :]) / (self.dx**2)
        
        # ∂²ψ/∂y²
        lap[:, 1:-1] += (psi[:, 2:] - 2*psi[:, 1:-1] + psi[:, :-2]) / (self.dy**2)
        
        # Condições de contorno (Neumann zero)
        lap[0, :] = lap[1, :]
        lap[-1, :] = lap[-2, :]
        lap[:, 0] = lap[:, 1]
        lap[:, -1] = lap[:, -2]
        
        return lap
    
    def _gradiente(self, psi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Calcula gradiente usando diferenças centrais."""
        grad_x = np.zeros_like(psi)
        grad_y = np.zeros_like(psi)
        
        grad_x[1:-1, :] = (psi[2:, :] - psi[:-2, :]) / (2 * self.dx)
        grad_y[:, 1:-1] = (psi[:, 2:] - psi[:, :-2]) / (2 * self.dy)
        
        return grad_x, grad_y
    
    def _divergente(self, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
        """Calcula divergência de campo vetorial."""
        div = np.zeros_like(fx)
        
        div[1:-1, :] += (fx[2:, :] - fx[:-2, :]) / (2 * self.dx)
        div[:, 1:-1] += (fy[:, 2:] - fy[:, :-2]) / (2 * self.dy)
        
        return div
    
    def passo(self, psi: np.ndarray, t: float,
              alfa: float, beta: float, gama: float, sigma: float,
              funcao_acoplamento: Callable,
              *args, **kwargs) -> np.ndarray:
        """
        Executa um passo de integração da Equação de Wilcke.
        
        Args:
            psi: Estado atual do campo
            t: Tempo atual
            alfa: Coeficiente de difusão
            beta: Parâmetro de auto-interação
            gama: Coeficiente de advecção não-linear
            sigma: Intensidade do ruído
            funcao_acoplamento: Função f(Ψ) específica do sistema
        
        Returns:
            Novo estado do campo
        """
        # Termo de difusão: α∇²Ψ
        termo_difusao = alfa * self._laplaciano(psi)
        
        # Termo de auto-interação: βΨ(1-|Ψ|²)
        termo_autointeracao = beta * psi * (1 - np.abs(psi)**2)
        
        # Termo de advecção não-linear: γ∇·(f(Ψ)∇Ψ)
        f_psi = funcao_acoplamento(psi, *args, **kwargs)
        grad_x, grad_y = self._gradiente(psi)
        termo_adveccao = gama * self._divergente(f_psi * grad_x, f_psi * grad_y)
        
        # Parte determinística total
        deriva = termo_difusao + termo_autointeracao + termo_adveccao
        
        # Termo estocástico: σξ(x,t)
        ruido = np.random.randn(*psi.shape) * self.sqrt_dt * sigma
        
        # Atualização
        psi_novo = psi + deriva * self.dt + ruido
        
        return psi_novo
    
    def integrar(self, psi0: np.ndarray, n_passos: int,
                 alfa: float, beta: float, gama: float, sigma: float,
                 funcao_acoplamento: Callable,
                 salvar_cada: int = 10,
                 callback: Optional[Callable] = None,
                 *args, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        """
        Integra a equação por n_passos.
        
        Args:
            psi0: Condição inicial
            n_passos: Número de passos de tempo
            alfa, beta, gama, sigma: Parâmetros da equação
            funcao_acoplamento: Função f(Ψ)
            salvar_cada: Salvar estado a cada N passos
            callback: Função chamada a cada passo (para progresso)
        
        Returns:
            Tupla (estado_final, historico)
        """
        psi = psi0.copy()
        historico = [psi0.copy()]
        tempos = [0.0]
        t = 0.0
        
        for i in range(n_passos):
            psi = self.passo(psi, t, alfa, beta, gama, sigma, 
                            funcao_acoplamento, *args, **kwargs)
            t += self.dt
            
            if (i + 1) % salvar_cada == 0:
                historico.append(psi.copy())
                tempos.append(t)
            
            if callback is not None:
                callback(i, n_passos, psi)
        
        return psi, np.array(historico), np.array(tempos)


# =============================================================================
# INTEGRADOR 1D PARA SÉRIES TEMPORAIS (MERCADOS)
# =============================================================================

class IntegradorSerie1D:
    """
    Integrador para equações diferenciais estocásticas 1D.
    Usado principalmente para simulação de mercados financeiros.
    """
    
    def __init__(self, dt: float = 0.01):
        self.dt = dt
        self.sqrt_dt = np.sqrt(dt)
    
    def simular_wilcke_1d(self, x0: float, n_passos: int,
                          alfa: float, beta: float, gama: float, sigma: float,
                          H: float = 0.5, nu: float = 0.2) -> np.ndarray:
        """
        Simula versão 1D da equação de Wilcke para séries financeiras.
        
        dX = [α(μ-X) + βX(1-X²) + γf(X)]dt + σX^(2H-1)dW
        
        Args:
            x0: Valor inicial
            n_passos: Número de passos
            alfa, beta, gama, sigma: Parâmetros
            H: Expoente de Hurst
            nu: Parâmetro de volatilidade
        
        Returns:
            Array com a série temporal
        """
        serie = np.zeros(n_passos + 1)
        serie[0] = x0
        
        for i in range(n_passos):
            x = serie[i]
            
            # Termo de mean-reversion (difusão adaptada)
            termo_drift = alfa * (1.0 - x/x0)
            
            # Auto-interação modificada
            termo_auto = beta * x * (1 - (x/x0 - 1)**2)
            
            # Acoplamento de mercado f(X) = ν|X|^(2H-1)
            x_abs = np.abs(x) + 1e-10
            f_x = nu * np.power(x_abs / x0, 2*H - 1)
            termo_acoplamento = gama * f_x
            
            # Volatilidade estocástica
            vol = sigma * np.power(x_abs / x0, H)
            
            # Incremento de Wiener
            dW = np.random.randn() * self.sqrt_dt
            
            # Atualização
            serie[i + 1] = x + (termo_drift + termo_auto + termo_acoplamento) * self.dt + vol * x * dW
            
            # Garantir positivo (preços não podem ser negativos)
            serie[i + 1] = max(serie[i + 1], 0.01)
        
        return serie
