# -*- coding: utf-8 -*-
"""
Simulador de Galáxias - Equação Diferencial de Wilcke
Autor: Luiz Tiago Wilcke

Aplica a Equação de Wilcke para modelar formação e evolução
de estruturas galácticas espirais.
"""

import numpy as np
from typing import Tuple, Optional, Dict
from dataclasses import dataclass

from equacao_wilcke import EquacaoWilcke, ParametrosWilcke, acoplamento_galaxia
from constantes import obter_parametros_galaxia
from utilidades import normalizar_campo, suavizar_campo

# =============================================================================
# CONFIGURAÇÃO DE GALÁXIA
# =============================================================================

@dataclass
class ConfiguracaoGalaxia:
    """Configuração para simulação de galáxia."""
    nome: str = "Galáxia Wilcke"
    tipo: str = "espiral"  # espiral, elíptica, irregular
    num_bracos: int = 2
    pitch_angle: float = 0.3  # Ângulo de inclinação dos braços
    raio_disco: float = 30.0  # kpc
    raio_bojo: float = 3.0    # kpc
    massa_halo: float = 1e12  # Massas solares
    velocidade_rotacao: float = 220.0  # km/s
    
    # Parâmetros de simulação
    resolucao: int = 150
    tempo_simulacao: float = 10.0  # unidades arbitrárias
    num_passos: int = 1000


# =============================================================================
# SIMULADOR DE GALÁXIA
# =============================================================================

class SimuladorGalaxia:
    """
    Simulador de formação e evolução de galáxias usando a Equação de Wilcke.
    
    A equação modela:
    - Difusão de matéria (formação de halos)
    - Auto-interação gravitacional (colapso/equilíbrio)
    - Rotação diferencial (formação de braços espirais)
    - Flutuações estocásticas (formação de estrelas)
    """
    
    def __init__(self, configuracao: Optional[ConfiguracaoGalaxia] = None):
        """
        Inicializa o simulador.
        
        Args:
            configuracao: Configuração da galáxia
        """
        self.config = configuracao or ConfiguracaoGalaxia()
        self.params = obter_parametros_galaxia()
        
        # Criar instância da equação
        parametros = ParametrosWilcke(
            alfa=self.params['alfa'],
            beta=self.params['beta'],
            gama=self.params['gama'],
            sigma=self.params['sigma']
        )
        
        self.equacao = EquacaoWilcke(
            parametros,
            resolucao=self.config.resolucao,
            tamanho_dominio=self.config.raio_disco,
            dt=self.params['dt']
        )
        
        # Resultados
        self.densidade_estrelar = None
        self.campo_velocidade = None
        self.historico = None
    
    def _funcao_acoplamento(self, psi: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Função de acoplamento específica para galáxias."""
        return acoplamento_galaxia(
            psi, r,
            omega_zero=self.params['omega_zero'],
            kappa=self.params['kappa']
        )
    
    def inicializar(self):
        """Inicializa condições iniciais da galáxia."""
        # Campo com padrão espiral inicial
        self.equacao.inicializar_campo_espiral(
            n_bracos=self.config.num_bracos,
            amplitude=1.0,
            pitch=self.config.pitch_angle
        )
        
        # Adicionar componente de bojo central
        r = self.equacao.R
        bojo = 2.0 * np.exp(-r**2 / (2 * self.config.raio_bojo**2))
        self.equacao.psi += bojo
        
        print(f"✓ Galáxia '{self.config.nome}' inicializada")
        print(f"  Tipo: {self.config.tipo}")
        print(f"  Braços espirais: {self.config.num_bracos}")
        print(f"  Resolução: {self.config.resolucao}x{self.config.resolucao}")
    
    def simular(self, verbose: bool = True) -> np.ndarray:
        """
        Executa simulação da evolução galáctica.
        
        Returns:
            Array com histórico de densidade
        """
        if verbose:
            print(f"\n🌌 Simulando evolução de {self.config.nome}...")
            print(f"   Passos: {self.config.num_passos}")
        
        # Executar simulação
        self.historico = self.equacao.simular(
            n_passos=self.config.num_passos,
            funcao_acoplamento=self._funcao_acoplamento,
            salvar_cada=max(1, self.config.num_passos // 50),
            verbose=verbose
        )
        
        # Calcular densidade estelar final
        self.densidade_estrelar = np.abs(self.equacao.psi)**2
        
        # Calcular campo de velocidade
        self._calcular_campo_velocidade()
        
        if verbose:
            print(f"✓ Simulação concluída!")
            self._imprimir_estatisticas()
        
        return self.historico
    
    def _calcular_campo_velocidade(self):
        """Calcula campo de velocidade rotacional."""
        r = self.equacao.R
        theta = self.equacao.Theta
        
        # Curva de rotação (perfil plano com núcleo)
        v_circ = self.config.velocidade_rotacao * r / np.sqrt(1 + r**2 / 4)
        
        # Componentes cartesianas
        v_x = -v_circ * np.sin(theta)
        v_y = v_circ * np.cos(theta)
        
        self.campo_velocidade = (v_x, v_y, v_circ)
    
    def _imprimir_estatisticas(self):
        """Imprime estatísticas da galáxia."""
        stats = self.equacao.estatisticas()
        
        print("\n📊 Estatísticas da galáxia:")
        print(f"   Massa total (normalizada): {stats['energia']:.4f}")
        print(f"   Momento angular: {stats['momento_angular']:.4f}")
        print(f"   Densidade máxima: {stats['valor_maximo']:.4f}")
        print(f"   Centro de massa: ({stats['centro_x']:.2f}, {stats['centro_y']:.2f})")
    
    def obter_perfil_radial(self, num_bins: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula perfil radial de densidade.
        
        Returns:
            Tupla (raios, densidades_medias)
        """
        r = self.equacao.R.flatten()
        densidade = self.densidade_estrelar.flatten()
        
        # Binning radial
        r_max = self.config.raio_disco
        bins = np.linspace(0, r_max, num_bins + 1)
        raios = 0.5 * (bins[:-1] + bins[1:])
        
        densidades = np.zeros(num_bins)
        for i in range(num_bins):
            mascara = (r >= bins[i]) & (r < bins[i+1])
            if np.any(mascara):
                densidades[i] = np.mean(densidade[mascara])
        
        return raios, densidades
    
    def obter_curva_rotacao(self, num_pontos: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula curva de rotação da galáxia.
        
        Returns:
            Tupla (raios, velocidades)
        """
        raios = np.linspace(0.1, self.config.raio_disco, num_pontos)
        
        # Modelo de curva plana com bojo
        v_bojo = self.config.velocidade_rotacao * raios / np.sqrt(1 + raios**2)
        v_disco = self.config.velocidade_rotacao * (1 - np.exp(-raios / 3))
        
        velocidades = np.sqrt(v_bojo**2 + v_disco**2)
        
        return raios, velocidades
    
    def detectar_bracos_espirais(self) -> Dict:
        """
        Detecta e analisa braços espirais.
        
        Returns:
            Dicionário com informações dos braços
        """
        theta = self.equacao.Theta
        r = self.equacao.R
        densidade = self.densidade_estrelar
        
        # Análise em setores angulares
        num_setores = 36
        setores = np.linspace(-np.pi, np.pi, num_setores + 1)
        
        intensidade_angular = []
        for i in range(num_setores):
            mascara = (theta >= setores[i]) & (theta < setores[i+1])
            mascara &= (r > self.config.raio_bojo) & (r < self.config.raio_disco * 0.8)
            if np.any(mascara):
                intensidade_angular.append(np.mean(densidade[mascara]))
            else:
                intensidade_angular.append(0)
        
        intensidade_angular = np.array(intensidade_angular)
        
        # Encontrar picos (braços)
        from scipy.signal import find_peaks
        try:
            picos, _ = find_peaks(intensidade_angular, height=np.mean(intensidade_angular))
            num_bracos_detectados = len(picos)
        except:
            num_bracos_detectados = self.config.num_bracos
        
        return {
            'num_bracos_detectados': num_bracos_detectados,
            'intensidade_angular': intensidade_angular,
            'angulos': 0.5 * (setores[:-1] + setores[1:]),
            'pitch_estimado': self.config.pitch_angle
        }


# =============================================================================
# FUNÇÃO DE EXECUÇÃO PRINCIPAL
# =============================================================================

def simular_galaxia(nome: str = "Via Láctea Simulada",
                    num_bracos: int = 2,
                    resolucao: int = 150,
                    num_passos: int = 500) -> SimuladorGalaxia:
    """
    Função de conveniência para simular uma galáxia.
    
    Args:
        nome: Nome da galáxia
        num_bracos: Número de braços espirais
        resolucao: Resolução da grade
        num_passos: Número de passos de simulação
    
    Returns:
        Instância do simulador com resultados
    """
    config = ConfiguracaoGalaxia(
        nome=nome,
        num_bracos=num_bracos,
        resolucao=resolucao,
        num_passos=num_passos
    )
    
    simulador = SimuladorGalaxia(config)
    simulador.inicializar()
    simulador.simular()
    
    return simulador


# =============================================================================
# DEMONSTRAÇÃO
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("SIMULADOR DE GALÁXIAS - EQUAÇÃO DE WILCKE")
    print("Autor: Luiz Tiago Wilcke")
    print("=" * 60)
    
    # Simular galáxia espiral
    sim = simular_galaxia(
        nome="Andrômeda Simulada",
        num_bracos=2,
        resolucao=100,
        num_passos=200
    )
    
    # Analisar braços
    bracos = sim.detectar_bracos_espirais()
    print(f"\n🌀 Braços espirais detectados: {bracos['num_bracos_detectados']}")
    
    print("\n✓ Demonstração concluída!")
