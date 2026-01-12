# -*- coding: utf-8 -*-
"""
Módulo de Visualização - Equação de Wilcke
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple
import os

# Configuração para português
plt.rcParams['font.family'] = 'DejaVu Sans'

class Visualizador:
    """Gera visualizações para as simulações da Equação de Wilcke."""
    
    def __init__(self, diretorio_saida: str = "resultados"):
        self.diretorio = diretorio_saida
        os.makedirs(diretorio_saida, exist_ok=True)
    
    def plotar_galaxia(self, simulador, salvar: bool = True) -> plt.Figure:
        """Plota densidade estelar de galáxia."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Mapa de densidade
        ax1 = axes[0]
        densidade = np.abs(simulador.equacao.psi)**2
        im = ax1.imshow(densidade, cmap='inferno', origin='lower',
                       extent=[-simulador.config.raio_disco, simulador.config.raio_disco,
                              -simulador.config.raio_disco, simulador.config.raio_disco])
        ax1.set_xlabel('x (kpc)')
        ax1.set_ylabel('y (kpc)')
        ax1.set_title(f'Galáxia: {simulador.config.nome}')
        plt.colorbar(im, ax=ax1, label='Densidade Estelar')
        
        # Perfil radial
        ax2 = axes[1]
        raios, densidades = simulador.obter_perfil_radial()
        ax2.semilogy(raios, densidades + 1e-10, 'b-', lw=2)
        ax2.set_xlabel('Raio (kpc)')
        ax2.set_ylabel('Densidade (log)')
        ax2.set_title('Perfil Radial de Densidade')
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle('Equação de Wilcke - Simulação Galáctica\nAutor: Luiz Tiago Wilcke', 
                     fontsize=12, fontweight='bold')
        plt.tight_layout()
        
        if salvar:
            plt.savefig(f'{self.diretorio}/galaxia.png', dpi=150, bbox_inches='tight')
        return fig
    
    def plotar_formigueiro(self, simulador, salvar: bool = True) -> plt.Figure:
        """Plota campo de feromônio e posições das formigas."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Campo de feromônio
        ax1 = axes[0]
        campo = simulador.equacao.psi
        im = ax1.imshow(campo, cmap='YlOrRd', origin='lower',
                       extent=[-simulador.tamanho, simulador.tamanho,
                              -simulador.tamanho, simulador.tamanho])
        ax1.set_xlabel('x')
        ax1.set_ylabel('y')
        ax1.set_title('Campo de Feromônio')
        plt.colorbar(im, ax=ax1, label='Concentração')
        
        # Posições das formigas
        fx, fy = simulador.obter_posicoes_formigas()
        ax1.scatter(fx, fy, c='black', s=10, alpha=0.7, label='Formigas')
        ax1.scatter([0], [0], c='green', s=100, marker='s', label='Ninho')
        ax1.legend()
        
        # Evolução temporal
        ax2 = axes[1]
        if simulador.historico is not None and len(simulador.historico) > 1:
            intensidades = [np.sum(h) for h in simulador.historico]
            ax2.plot(intensidades, 'g-', lw=2)
        ax2.set_xlabel('Tempo (passos)')
        ax2.set_ylabel('Feromônio Total')
        ax2.set_title('Evolução do Feromônio')
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle('Equação de Wilcke - Simulação de Formigueiro\nAutor: Luiz Tiago Wilcke',
                     fontsize=12, fontweight='bold')
        plt.tight_layout()
        
        if salvar:
            plt.savefig(f'{self.diretorio}/formigueiro.png', dpi=150, bbox_inches='tight')
        return fig
    
    def plotar_mercado(self, simulador, salvar: bool = True) -> plt.Figure:
        """Plota série de preços e análise financeira."""
        if simulador.resultado is None:
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        res = simulador.resultado
        dias = np.arange(len(res.precos))
        
        # Preços
        ax1 = axes[0, 0]
        ax1.plot(dias, res.precos, 'b-', lw=1.5)
        ax1.set_xlabel('Dias')
        ax1.set_ylabel('Preço')
        ax1.set_title('Série de Preços')
        ax1.grid(True, alpha=0.3)
        
        # Retornos
        ax2 = axes[0, 1]
        ax2.bar(dias[1:], res.retornos, color=['g' if r > 0 else 'r' for r in res.retornos], alpha=0.7)
        ax2.set_xlabel('Dias')
        ax2.set_ylabel('Retorno Log')
        ax2.set_title('Retornos Diários')
        ax2.axhline(0, color='black', lw=0.5)
        
        # Volatilidade
        ax3 = axes[1, 0]
        ax3.plot(dias[1:], res.volatilidade * 100, 'orange', lw=1.5)
        ax3.set_xlabel('Dias')
        ax3.set_ylabel('Volatilidade (%)')
        ax3.set_title('Volatilidade Rolling')
        ax3.grid(True, alpha=0.3)
        
        # Distribuição de retornos
        ax4 = axes[1, 1]
        ax4.hist(res.retornos, bins=30, color='purple', alpha=0.7, density=True)
        ax4.set_xlabel('Retorno')
        ax4.set_ylabel('Frequência')
        ax4.set_title(f'Distribuição de Retornos (H={res.hurst_estimado:.2f})')
        
        plt.suptitle('Equação de Wilcke - Simulação de Mercado Financeiro\nAutor: Luiz Tiago Wilcke',
                     fontsize=12, fontweight='bold')
        plt.tight_layout()
        
        if salvar:
            plt.savefig(f'{self.diretorio}/mercado.png', dpi=150, bbox_inches='tight')
        return fig
    
    def plotar_equacao_wilcke(self, salvar: bool = True) -> plt.Figure:
        """Plota representação visual da equação."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Texto da equação
        equacao_tex = r'$\frac{\partial \Psi}{\partial t} = \alpha \nabla^2 \Psi + \beta \Psi (1 - |\Psi|^2) + \gamma \nabla \cdot (f(\Psi) \nabla \Psi) + \sigma \xi(x,t)$'
        
        ax.text(0.5, 0.7, 'Equação Diferencial de Wilcke', 
                fontsize=24, fontweight='bold', ha='center', transform=ax.transAxes)
        ax.text(0.5, 0.5, equacao_tex, fontsize=18, ha='center', transform=ax.transAxes)
        ax.text(0.5, 0.3, 'Autor: Luiz Tiago Wilcke', 
                fontsize=16, style='italic', ha='center', transform=ax.transAxes)
        
        ax.text(0.5, 0.15, 
                'Unifica: Galáxias • Formigueiros • Mercados Financeiros',
                fontsize=14, ha='center', transform=ax.transAxes, color='darkblue')
        
        ax.axis('off')
        
        if salvar:
            plt.savefig(f'{self.diretorio}/equacao_wilcke.png', dpi=150, bbox_inches='tight',
                       facecolor='white', edgecolor='none')
        return fig

def criar_visualizacoes(sim_galaxia, sim_formigueiro, sim_mercado, 
                        diretorio: str = "resultados"):
    """Cria todas as visualizações."""
    viz = Visualizador(diretorio)
    
    print("📊 Gerando visualizações...")
    viz.plotar_equacao_wilcke()
    
    if sim_galaxia: viz.plotar_galaxia(sim_galaxia)
    if sim_formigueiro: viz.plotar_formigueiro(sim_formigueiro)
    if sim_mercado: viz.plotar_mercado(sim_mercado)
    
    print(f"✓ Visualizações salvas em '{diretorio}/'")
    plt.show()

if __name__ == "__main__":
    viz = Visualizador()
    viz.plotar_equacao_wilcke()
    plt.show()
