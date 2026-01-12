# -*- coding: utf-8 -*-
"""
Simulador de Mercados Financeiros - Equação de Wilcke
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict
from constantes import obter_parametros_mercado
from integradores import IntegradorSerie1D

@dataclass
class ResultadoMercado:
    precos: np.ndarray
    retornos: np.ndarray
    volatilidade: np.ndarray
    hurst_estimado: float

class SimuladorMercado:
    """Simula comportamento de mercado financeiro via Equação de Wilcke 1D."""
    
    def __init__(self, preco_inicial: float = 100.0, dias: int = 252):
        self.params = obter_parametros_mercado()
        self.preco_inicial = preco_inicial
        self.dias = dias
        self.integrador = IntegradorSerie1D(dt=1.0/dias)
        self.resultado = None
    
    def simular(self, verbose: bool = True) -> ResultadoMercado:
        if verbose: print(f"📈 Simulando mercado ({self.dias} dias)...")
        
        precos = self.integrador.simular_wilcke_1d(
            x0=self.preco_inicial,
            n_passos=self.dias,
            alfa=self.params['alfa'],
            beta=self.params['beta'],
            gama=self.params['gama'],
            sigma=self.params['sigma'],
            H=self.params['H'],
            nu=self.params['nu']
        )
        
        # Calcular retornos
        retornos = np.diff(np.log(precos + 1e-10))
        
        # Volatilidade rolling (janela 20 dias)
        janela = min(20, len(retornos)//5)
        volatilidade = np.array([np.std(retornos[max(0,i-janela):i+1]) 
                                  for i in range(len(retornos))])
        
        # Estimar Hurst
        hurst = self._estimar_hurst(precos)
        
        self.resultado = ResultadoMercado(precos, retornos, volatilidade, hurst)
        
        if verbose:
            print(f"✓ Simulação concluída!")
            print(f"   Preço final: {precos[-1]:.2f}")
            print(f"   Retorno total: {100*(precos[-1]/precos[0]-1):.2f}%")
            print(f"   Volatilidade média: {np.mean(volatilidade)*100:.2f}%")
            print(f"   Hurst estimado: {hurst:.3f}")
        
        return self.resultado
    
    def _estimar_hurst(self, serie: np.ndarray) -> float:
        n = len(serie)
        if n < 20: return 0.5
        
        tamanhos, rs = [], []
        for k in range(2, n//4):
            tam = n // k
            if tam < 8: break
            rs_bloco = []
            for i in range(k):
                bloco = serie[i*tam:(i+1)*tam]
                media = np.mean(bloco)
                acum = np.cumsum(bloco - media)
                R = np.max(acum) - np.min(acum)
                S = np.std(bloco)
                if S > 0: rs_bloco.append(R/S)
            if rs_bloco:
                tamanhos.append(tam)
                rs.append(np.mean(rs_bloco))
        
        if len(tamanhos) < 3: return 0.5
        coef = np.polyfit(np.log(tamanhos), np.log(rs), 1)
        return np.clip(coef[0], 0, 1)
    
    def obter_estatisticas(self) -> Dict:
        if self.resultado is None: return {}
        p = self.resultado.precos
        r = self.resultado.retornos
        return {
            'preco_min': np.min(p), 'preco_max': np.max(p),
            'preco_medio': np.mean(p), 'retorno_acumulado': p[-1]/p[0] - 1,
            'volatilidade_anual': np.std(r) * np.sqrt(252),
            'sharpe_ratio': np.mean(r) / (np.std(r) + 1e-10) * np.sqrt(252),
            'max_drawdown': np.min(p / np.maximum.accumulate(p) - 1),
            'hurst': self.resultado.hurst_estimado
        }

def simular_mercado(preco_inicial=100, dias=252) -> SimuladorMercado:
    sim = SimuladorMercado(preco_inicial, dias)
    sim.simular()
    return sim

if __name__ == "__main__":
    print("="*50)
    print("SIMULADOR DE MERCADOS - Luiz Tiago Wilcke")
    print("="*50)
    sim = simular_mercado(100, 252)
    stats = sim.obter_estatisticas()
    print(f"\n📊 Estatísticas:")
    for k, v in stats.items():
        print(f"   {k}: {v:.4f}")
    print("✓ Demonstração concluída!")
