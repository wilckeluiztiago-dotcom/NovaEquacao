# -*- coding: utf-8 -*-
"""
Equação Diferencial de Wilcke - Script Principal
Autor: Luiz Tiago Wilcke

Demonstração completa da equação diferencial revolucionária que unifica:
- Galáxias (estruturas espirais)
- Formigueiros (auto-organização)
- Mercados Financeiros (volatilidade estocástica)
"""

import numpy as np
import os

def main():
    print("=" * 70)
    print("   EQUAÇÃO DIFERENCIAL DE WILCKE")
    print("   Autor: Luiz Tiago Wilcke")
    print("=" * 70)
    print()
    print("   ∂Ψ/∂t = α∇²Ψ + βΨ(1-|Ψ|²) + γ∇·(f(Ψ)∇Ψ) + σξ(x,t)")
    print()
    print("=" * 70)
    
    # Importar módulos
    from galaxias import simular_galaxia
    from formigueiros import simular_formigueiro
    from mercados import simular_mercado
    from visualizacao import criar_visualizacoes
    
    # Criar diretório de resultados
    os.makedirs("resultados", exist_ok=True)
    
    # =========================================================================
    # SIMULAÇÃO 1: GALÁXIA ESPIRAL
    # =========================================================================
    print("\n" + "="*70)
    print("SIMULAÇÃO 1: GALÁXIA ESPIRAL")
    print("="*70)
    
    sim_galaxia = simular_galaxia(
        nome="Galáxia Wilcke",
        num_bracos=2,
        resolucao=100,
        num_passos=300
    )
    
    # =========================================================================
    # SIMULAÇÃO 2: FORMIGUEIRO
    # =========================================================================
    print("\n" + "="*70)
    print("SIMULAÇÃO 2: COLÔNIA DE FORMIGAS")
    print("="*70)
    
    sim_formigueiro = simular_formigueiro(
        num_formigas=40,
        num_passos=200,
        resolucao=60
    )
    
    # =========================================================================
    # SIMULAÇÃO 3: MERCADO FINANCEIRO
    # =========================================================================
    print("\n" + "="*70)
    print("SIMULAÇÃO 3: MERCADO FINANCEIRO")
    print("="*70)
    
    sim_mercado = simular_mercado(
        preco_inicial=100.0,
        dias=252
    )
    
    # Estatísticas do mercado
    stats = sim_mercado.obter_estatisticas()
    print("\n📊 Estatísticas do Mercado:")
    print(f"   Preço mínimo: {stats['preco_min']:.2f}")
    print(f"   Preço máximo: {stats['preco_max']:.2f}")
    print(f"   Retorno acumulado: {stats['retorno_acumulado']*100:.2f}%")
    print(f"   Volatilidade anual: {stats['volatilidade_anual']*100:.2f}%")
    print(f"   Sharpe Ratio: {stats['sharpe_ratio']:.3f}")
    print(f"   Expoente de Hurst: {stats['hurst']:.3f}")
    
    # =========================================================================
    # GERAR VISUALIZAÇÕES
    # =========================================================================
    print("\n" + "="*70)
    print("GERANDO VISUALIZAÇÕES")
    print("="*70)
    
    criar_visualizacoes(sim_galaxia, sim_formigueiro, sim_mercado)
    
    # =========================================================================
    # RESUMO FINAL
    # =========================================================================
    print("\n" + "="*70)
    print("RESUMO DA EQUAÇÃO DIFERENCIAL DE WILCKE")
    print("="*70)
    print("""
A Equação Diferencial de Wilcke é uma equação diferencial estocástica
universal que modela sistemas complexos com auto-organização:

    ∂Ψ/∂t = α∇²Ψ + βΨ(1-|Ψ|²) + γ∇·(f(Ψ)∇Ψ) + σξ(x,t)

Termos:
  • α∇²Ψ           - Difusão/dispersão espacial
  • βΨ(1-|Ψ|²)     - Auto-interação (crescimento + saturação)
  • γ∇·(f(Ψ)∇Ψ)   - Advecção não-linear (transporte direcionado)
  • σξ(x,t)        - Ruído estocástico (flutuações)

Funções de Acoplamento f(Ψ):
  • Galáxias:     f(Ψ) = Ω(r) + κ ln(1 + |Ψ|)
  • Formigueiros: f(Ψ) = tanh(λ|Ψ|) · exp(-μr)
  • Mercados:     f(Ψ) = ν |Ψ|^(2H-1)

Autor: Luiz Tiago Wilcke
""")
    
    print("="*70)
    print("✓ TODAS AS SIMULAÇÕES CONCLUÍDAS COM SUCESSO!")
    print("✓ Gráficos salvos em 'resultados/'")
    print("="*70)

if __name__ == "__main__":
    main()
