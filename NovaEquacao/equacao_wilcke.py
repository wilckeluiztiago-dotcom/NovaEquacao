# -*- coding: utf-8 -*-
"""
Equação Diferencial de Wilcke - Módulo Principal
Autor: Luiz Tiago Wilcke

Implementação da Equação Diferencial Estocástica Universal:
∂Ψ/∂t = α∇²Ψ + βΨ(1-|Ψ|²) + γ∇·(f(Ψ)∇Ψ) + σξ(x,t)

Esta equação revolucionária unifica a modelagem de:
- Formatos de galáxias (estruturas espirais)
- Formatos de formigueiros (auto-organização)
- Comportamento de mercados financeiros (volatilidade)
"""

import numpy as np
from typing import Callable, Optional, Tuple, Dict, Any
from dataclasses import dataclass

from utilidades import (
    laplaciano_2d, gradiente_2d, divergente_2d,
    ruido_branco_gaussiano, criar_grade_polar
)

# =============================================================================
# ESTRUTURA DE DADOS PARA PARÂMETROS
# =============================================================================

@dataclass
class ParametrosWilcke:
    """Parâmetros da Equação Diferencial de Wilcke."""
    alfa: float = 0.1      # Coeficiente de difusão
    beta: float = 1.0      # Parâmetro de auto-interação
    gama: float = 0.5      # Coeficiente de advecção não-linear
    sigma: float = 0.05    # Intensidade do ruído estocástico
    
    def __str__(self) -> str:
        return (f"ParametrosWilcke(α={self.alfa}, β={self.beta}, "
                f"γ={self.gama}, σ={self.sigma})")


# =============================================================================
# CLASSE PRINCIPAL DA EQUAÇÃO
# =============================================================================

class EquacaoWilcke:
    """
    Implementação da Equação Diferencial de Wilcke.
    
    A equação é uma EDE (Equação Diferencial Estocástica) que combina:
    1. Difusão: α∇²Ψ - espalhamento/suavização
    2. Auto-interação: βΨ(1-|Ψ|²) - equilíbrio entre crescimento e saturação
    3. Advecção não-linear: γ∇·(f(Ψ)∇Ψ) - transporte direcionado
    4. Ruído estocástico: σξ(x,t) - flutuações aleatórias
    
    A função de acoplamento f(Ψ) é especializada para cada sistema físico.
    """
    
    def __init__(self, parametros: Optional[ParametrosWilcke] = None,
                 resolucao: int = 100, tamanho_dominio: float = 10.0,
                 dt: float = 0.01):
        """
        Inicializa a equação.
        
        Args:
            parametros: Parâmetros da equação (usa padrão se None)
            resolucao: Número de pontos na grade
            tamanho_dominio: Tamanho do domínio espacial
            dt: Passo de tempo para integração
        """
        self.parametros = parametros or ParametrosWilcke()
        self.resolucao = resolucao
        self.tamanho_dominio = tamanho_dominio
        self.dt = dt
        self.sqrt_dt = np.sqrt(dt)
        
        # Espaçamento da grade
        self.dx = 2 * tamanho_dominio / resolucao
        self.dy = self.dx
        
        # Inicializar grade espacial
        self._inicializar_grade()
        
        # Campo de estado
        self.psi = None
        self.tempo = 0.0
        self.historico = []
    
    def _inicializar_grade(self):
        """Inicializa a grade espacial."""
        self.X, self.Y, self.R, self.Theta = criar_grade_polar(
            self.resolucao, self.tamanho_dominio
        )
    
    # =========================================================================
    # OPERADORES DIFERENCIAIS
    # =========================================================================
    
    def termo_difusao(self, psi: np.ndarray) -> np.ndarray:
        """
        Calcula o termo de difusão: α∇²Ψ
        
        Representa espalhamento espacial (como calor se difundindo).
        """
        return self.parametros.alfa * laplaciano_2d(psi, self.dx, self.dy)
    
    def termo_autointeracao(self, psi: np.ndarray) -> np.ndarray:
        """
        Calcula o termo de auto-interação: βΨ(1-|Ψ|²)
        
        Similar à equação de Ginzburg-Landau, equilibra crescimento
        (para |Ψ| < 1) com saturação (para |Ψ| > 1).
        """
        return self.parametros.beta * psi * (1 - np.abs(psi)**2)
    
    def termo_adveccao(self, psi: np.ndarray, 
                        funcao_acoplamento: Callable) -> np.ndarray:
        """
        Calcula o termo de advecção não-linear: γ∇·(f(Ψ)∇Ψ)
        
        Representa transporte direcionado modulado por f(Ψ).
        """
        # Função de acoplamento
        f_psi = funcao_acoplamento(psi, self.R)
        
        # Gradiente do campo
        grad_x, grad_y = gradiente_2d(psi, self.dx, self.dy)
        
        # Divergente do fluxo
        div = divergente_2d(f_psi * grad_x, f_psi * grad_y, self.dx, self.dy)
        
        return self.parametros.gama * div
    
    def termo_estocastico(self, psi: np.ndarray) -> np.ndarray:
        """
        Gera o termo estocástico: σξ(x,t)
        
        Ruído branco gaussiano espacialmente distribuído.
        """
        ruido = ruido_branco_gaussiano(psi.shape)
        return self.parametros.sigma * ruido * self.sqrt_dt
    
    # =========================================================================
    # EVOLUÇÃO TEMPORAL
    # =========================================================================
    
    def passo_temporal(self, funcao_acoplamento: Callable) -> np.ndarray:
        """
        Executa um passo de integração temporal (Euler-Maruyama).
        
        Args:
            funcao_acoplamento: Função f(Ψ, r) específica do sistema
        
        Returns:
            Novo estado do campo
        """
        if self.psi is None:
            raise ValueError("Campo não inicializado. Use inicializar_campo().")
        
        # Termos determinísticos
        deriva = (self.termo_difusao(self.psi) + 
                  self.termo_autointeracao(self.psi) +
                  self.termo_adveccao(self.psi, funcao_acoplamento))
        
        # Termo estocástico
        ruido = self.termo_estocastico(self.psi)
        
        # Atualização
        self.psi = self.psi + deriva * self.dt + ruido
        self.tempo += self.dt
        
        return self.psi
    
    def simular(self, n_passos: int, funcao_acoplamento: Callable,
                salvar_cada: int = 10, verbose: bool = False) -> np.ndarray:
        """
        Executa simulação completa.
        
        Args:
            n_passos: Número de passos de tempo
            funcao_acoplamento: Função f(Ψ, r)
            salvar_cada: Intervalo para salvar estados
            verbose: Se deve mostrar progresso
        
        Returns:
            Array com histórico de estados
        """
        self.historico = [self.psi.copy()]
        
        for i in range(n_passos):
            self.passo_temporal(funcao_acoplamento)
            
            if (i + 1) % salvar_cada == 0:
                self.historico.append(self.psi.copy())
                
                if verbose and (i + 1) % (n_passos // 10) == 0:
                    progresso = 100 * (i + 1) / n_passos
                    print(f"Progresso: {progresso:.0f}%")
        
        return np.array(self.historico)
    
    # =========================================================================
    # INICIALIZAÇÃO DE CAMPOS
    # =========================================================================
    
    def inicializar_campo_aleatorio(self, amplitude: float = 0.1):
        """Inicializa campo com ruído aleatório."""
        self.psi = amplitude * np.random.randn(self.resolucao, self.resolucao)
        self.tempo = 0.0
        return self.psi
    
    def inicializar_campo_gaussiano(self, amplitude: float = 1.0, 
                                     largura: float = 1.0):
        """Inicializa campo com perfil gaussiano centrado."""
        self.psi = amplitude * np.exp(-self.R**2 / (2 * largura**2))
        self.tempo = 0.0
        return self.psi
    
    def inicializar_campo_espiral(self, n_bracos: int = 2, 
                                    amplitude: float = 1.0,
                                    pitch: float = 0.3):
        """Inicializa campo com padrão espiral (para galáxias)."""
        # Espiral logarítmica
        fase_espiral = n_bracos * self.Theta + pitch * np.log(self.R + 0.1)
        
        # Modulação radial (decaimento exponencial)
        perfil_radial = np.exp(-self.R / (self.tamanho_dominio / 3))
        
        # Campo espiral
        self.psi = amplitude * np.cos(fase_espiral) * perfil_radial
        
        # Adicionar núcleo brilhante
        nucleo = amplitude * 2 * np.exp(-self.R**2 / 2)
        self.psi += nucleo
        
        self.tempo = 0.0
        return self.psi
    
    def inicializar_campo_formigueiro(self, n_colonias: int = 3):
        """Inicializa campo com múltiplos centros (para formigueiros)."""
        self.psi = np.zeros((self.resolucao, self.resolucao))
        
        # Gerar centros de colônia aleatórios
        for _ in range(n_colonias):
            cx = np.random.uniform(-self.tamanho_dominio/2, self.tamanho_dominio/2)
            cy = np.random.uniform(-self.tamanho_dominio/2, self.tamanho_dominio/2)
            
            dist = np.sqrt((self.X - cx)**2 + (self.Y - cy)**2)
            self.psi += np.exp(-dist**2 / 2)
        
        # Adicionar ruído para perturbação
        self.psi += 0.1 * np.random.randn(self.resolucao, self.resolucao)
        
        self.tempo = 0.0
        return self.psi
    
    # =========================================================================
    # PROPRIEDADES E ESTATÍSTICAS
    # =========================================================================
    
    @property
    def energia_total(self) -> float:
        """Calcula energia total do campo (∫|Ψ|² dA)."""
        if self.psi is None:
            return 0.0
        return np.sum(np.abs(self.psi)**2) * self.dx * self.dy
    
    @property
    def momento_angular(self) -> float:
        """Calcula momento angular do campo."""
        if self.psi is None:
            return 0.0
        # L = ∫ r × (Ψ* ∇Ψ) dA
        grad_x, grad_y = gradiente_2d(self.psi, self.dx, self.dy)
        psi_conj = np.conj(self.psi)
        
        # Componente z do momento angular
        Lz = self.X * (psi_conj * grad_y) - self.Y * (psi_conj * grad_x)
        
        return np.imag(np.sum(Lz)) * self.dx * self.dy
    
    @property
    def centro_de_massa(self) -> Tuple[float, float]:
        """Calcula centro de massa do campo."""
        if self.psi is None:
            return (0.0, 0.0)
        
        densidade = np.abs(self.psi)**2
        massa_total = np.sum(densidade)
        
        if massa_total < 1e-10:
            return (0.0, 0.0)
        
        cx = np.sum(self.X * densidade) / massa_total
        cy = np.sum(self.Y * densidade) / massa_total
        
        return (cx, cy)
    
    def estatisticas(self) -> Dict[str, float]:
        """Retorna estatísticas do campo atual."""
        if self.psi is None:
            return {}
        
        return {
            'tempo': self.tempo,
            'energia': self.energia_total,
            'momento_angular': self.momento_angular,
            'centro_x': self.centro_de_massa[0],
            'centro_y': self.centro_de_massa[1],
            'valor_maximo': np.max(np.abs(self.psi)),
            'valor_medio': np.mean(np.abs(self.psi)),
            'desvio_padrao': np.std(self.psi)
        }


# =============================================================================
# FUNÇÕES DE ACOPLAMENTO PRÉ-DEFINIDAS
# =============================================================================

def acoplamento_galaxia(psi: np.ndarray, r: np.ndarray,
                         omega_zero: float = 0.1, kappa: float = 0.3) -> np.ndarray:
    """
    Função de acoplamento para galáxias:
    f(Ψ) = Ω(r) + κ ln(1 + |Ψ|)
    """
    # Curva de rotação plana (velocidade constante a grandes raios)
    omega_r = omega_zero * r / np.sqrt(1 + r**2)
    
    # Termo de espiral logarítmica
    termo_espiral = kappa * np.log(1 + np.abs(psi) + 1e-10)
    
    return omega_r + termo_espiral


def acoplamento_formigueiro(psi: np.ndarray, r: np.ndarray,
                             lambda_fer: float = 2.0, mu: float = 0.1) -> np.ndarray:
    """
    Função de acoplamento para formigueiros:
    f(Ψ) = tanh(λ|Ψ|) · exp(-μr)
    """
    atracao = np.tanh(lambda_fer * np.abs(psi))
    decaimento = np.exp(-mu * r)
    
    return atracao * decaimento


def acoplamento_mercado(psi: np.ndarray, r: np.ndarray,
                         H: float = 0.7, nu: float = 0.2) -> np.ndarray:
    """
    Função de acoplamento para mercados:
    f(Ψ) = ν |Ψ|^(2H-1)
    """
    psi_abs = np.abs(psi) + 1e-10
    return nu * np.power(psi_abs, 2*H - 1)


# =============================================================================
# FUNÇÃO DE DEMONSTRAÇÃO
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("EQUAÇÃO DIFERENCIAL DE WILCKE")
    print("Autor: Luiz Tiago Wilcke")
    print("=" * 60)
    
    # Criar instância
    parametros = ParametrosWilcke(alfa=0.1, beta=0.5, gama=0.3, sigma=0.02)
    equacao = EquacaoWilcke(parametros, resolucao=50, tamanho_dominio=10.0)
    
    print(f"\nParâmetros: {parametros}")
    print(f"Resolução: {equacao.resolucao}x{equacao.resolucao}")
    print(f"Passo de tempo: {equacao.dt}")
    
    # Inicializar campo
    equacao.inicializar_campo_espiral(n_bracos=2)
    print(f"\nEstado inicial:")
    for chave, valor in equacao.estatisticas().items():
        print(f"  {chave}: {valor:.6f}")
    
    # Simular
    print("\nSimulando 100 passos...")
    equacao.simular(100, acoplamento_galaxia, salvar_cada=20)
    
    print(f"\nEstado final:")
    for chave, valor in equacao.estatisticas().items():
        print(f"  {chave}: {valor:.6f}")
    
    print("\n✓ Demonstração concluída!")
