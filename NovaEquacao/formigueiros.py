# -*- coding: utf-8 -*-
"""
Simulador de Formigueiros - Equação de Wilcke
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
from equacao_wilcke import EquacaoWilcke, ParametrosWilcke, acoplamento_formigueiro
from constantes import obter_parametros_formigueiro

@dataclass
class Formiga:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    carregando: bool = False

class SimuladorFormigueiro:
    """Simula formação de formigueiros via Equação de Wilcke."""
    
    def __init__(self, num_formigas: int = 50, resolucao: int = 80, 
                 tamanho: float = 25.0, num_passos: int = 300):
        self.num_formigas = num_formigas
        self.resolucao = resolucao
        self.tamanho = tamanho
        self.num_passos = num_passos
        self.params = obter_parametros_formigueiro()
        
        parametros = ParametrosWilcke(
            alfa=self.params['alfa'], beta=self.params['beta'],
            gama=self.params['gama'], sigma=self.params['sigma']
        )
        self.equacao = EquacaoWilcke(parametros, resolucao, tamanho, self.params['dt'])
        self.formigas: List[Formiga] = []
        self.historico = None
    
    def _funcao_acoplamento(self, psi, r):
        return acoplamento_formigueiro(psi, r, self.params['lambda_fer'], self.params['mu'])
    
    def inicializar(self):
        self.equacao.inicializar_campo_aleatorio(amplitude=0.01)
        # Feromônio no ninho central
        dist = np.sqrt(self.equacao.X**2 + self.equacao.Y**2)
        self.equacao.psi += 0.5 * np.exp(-dist**2 / 4)
        
        # Criar formigas
        self.formigas = []
        for _ in range(self.num_formigas):
            x, y = np.random.normal(0, 2), np.random.normal(0, 2)
            angulo = np.random.uniform(0, 2*np.pi)
            vel = self.params['velocidade']
            self.formigas.append(Formiga(x, y, vel*np.cos(angulo), vel*np.sin(angulo)))
        print(f"✓ Formigueiro inicializado com {self.num_formigas} formigas")
    
    def _mover_formigas(self, dt: float):
        psi = self.equacao.psi
        grad_x, grad_y = np.zeros_like(psi), np.zeros_like(psi)
        grad_x[1:-1, :] = (psi[2:, :] - psi[:-2, :]) / 2
        grad_y[:, 1:-1] = (psi[:, 2:] - psi[:, :-2]) / 2
        
        for f in self.formigas:
            ix = int((f.x / self.tamanho + 1) * self.resolucao / 2)
            iy = int((f.y / self.tamanho + 1) * self.resolucao / 2)
            ix, iy = np.clip(ix, 0, self.resolucao-1), np.clip(iy, 0, self.resolucao-1)
            
            f.vx = 0.5*f.vx + 0.3*grad_x[ix,iy] + 0.2*np.random.randn()
            f.vy = 0.5*f.vy + 0.3*grad_y[ix,iy] + 0.2*np.random.randn()
            vel = np.sqrt(f.vx**2 + f.vy**2) + 1e-10
            f.vx, f.vy = self.params['velocidade']*f.vx/vel, self.params['velocidade']*f.vy/vel
            f.x, f.y = f.x + f.vx*dt, f.y + f.vy*dt
            
            if abs(f.x) > self.tamanho: f.x, f.vx = np.sign(f.x)*self.tamanho, -f.vx
            if abs(f.y) > self.tamanho: f.y, f.vy = np.sign(f.y)*self.tamanho, -f.vy
    
    def _depositar_feromonio(self, intensidade: float = 0.1):
        for f in self.formigas:
            ix = int((f.x / self.tamanho + 1) * self.resolucao / 2)
            iy = int((f.y / self.tamanho + 1) * self.resolucao / 2)
            ix, iy = np.clip(ix, 1, self.resolucao-2), np.clip(iy, 1, self.resolucao-2)
            self.equacao.psi[ix-1:ix+2, iy-1:iy+2] += intensidade * 0.5
    
    def simular(self, verbose: bool = True) -> np.ndarray:
        if verbose: print(f"🐜 Simulando formigueiro ({self.num_passos} passos)...")
        self.historico = [self.equacao.psi.copy()]
        
        for i in range(self.num_passos):
            self._mover_formigas(self.params['dt'])
            self._depositar_feromonio(self.params['taxa_dep'])
            self.equacao.passo_temporal(self._funcao_acoplamento)
            self.equacao.psi *= (1 - self.params['taxa_evap'])
            
            if (i+1) % max(1, self.num_passos//20) == 0:
                self.historico.append(self.equacao.psi.copy())
                if verbose and (i+1) % (self.num_passos//5) == 0:
                    print(f"   Progresso: {100*(i+1)/self.num_passos:.0f}%")
        
        if verbose: print("✓ Simulação concluída!")
        return np.array(self.historico)
    
    def obter_posicoes_formigas(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.array([f.x for f in self.formigas]), np.array([f.y for f in self.formigas])

def simular_formigueiro(num_formigas=50, num_passos=200, resolucao=60) -> SimuladorFormigueiro:
    sim = SimuladorFormigueiro(num_formigas, resolucao, num_passos=num_passos)
    sim.inicializar()
    sim.simular()
    return sim

if __name__ == "__main__":
    print("="*50)
    print("SIMULADOR DE FORMIGUEIROS - Luiz Tiago Wilcke")
    print("="*50)
    sim = simular_formigueiro(30, 100, 50)
    print("✓ Demonstração concluída!")
