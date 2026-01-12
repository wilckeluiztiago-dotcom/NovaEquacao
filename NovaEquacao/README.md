# Equação Diferencial de Wilcke

**Autor: Luiz Tiago Wilcke**

Uma equação diferencial estocástica revolucionária que unifica a modelagem de galáxias, formigueiros e mercados financeiros.

---

## A Equação

$$\frac{\partial \Psi}{\partial t} = \alpha \nabla^2 \Psi + \beta \Psi (1 - |\Psi|^2) + \gamma \nabla \cdot (f(\Psi) \nabla \Psi) + \sigma \xi(x,t)$$

### Termos da Equação

| Termo | Símbolo | Descrição |
|-------|---------|-----------|
| Difusão | $\alpha \nabla^2 \Psi$ | Espalhamento espacial (como calor) |
| Auto-interação | $\beta \Psi (1 - \|\Psi\|^2)$ | Equilíbrio entre crescimento e saturação |
| Advecção não-linear | $\gamma \nabla \cdot (f(\Psi) \nabla \Psi)$ | Transporte direcionado |
| Ruído estocástico | $\sigma \xi(x,t)$ | Flutuações aleatórias |

---

## Funções de Acoplamento

A inovação da equação está na função $f(\Psi)$ que se especializa para cada sistema:

### 🌌 Galáxias
$$f(\Psi) = \Omega(r) + \kappa \ln(1 + |\Psi|)$$

- $\Omega(r)$ = velocidade angular (curva de rotação plana)
- $\kappa$ = parâmetro de espiral (pitch angle)

### 🐜 Formigueiros
$$f(\Psi) = \tanh(\lambda|\Psi|) \cdot e^{-\mu r}$$

- $\lambda$ = intensidade de atração por feromônios
- $\mu$ = taxa de decaimento espacial

### 📈 Mercados Financeiros
$$f(\Psi) = \nu |\Psi|^{2H-1}$$

- $H$ = expoente de Hurst (memória longa, $H > 0.5$ = persistência)
- $\nu$ = parâmetro de volatilidade

---

## Estrutura do Projeto

```
NovaEquacao/
├── equacao_wilcke.py   # Equação principal
├── galaxias.py         # Simulador de galáxias
├── formigueiros.py     # Simulador de formigueiros
├── mercados.py         # Simulador financeiro
├── visualizacao.py     # Gráficos
├── constantes.py       # Parâmetros
├── utilidades.py       # Funções auxiliares
├── integradores.py     # Métodos numéricos
├── main.py             # Script principal
└── README.md           # Este arquivo
```

---

## Instalação

```bash
pip install numpy matplotlib scipy
```

---

## Uso

### Executar todas as simulações:
```bash
cd "NovaEquacao"
python3 main.py
```

### Simular apenas galáxias:
```python
from galaxias import simular_galaxia
sim = simular_galaxia(nome="Andrômeda", num_bracos=2, resolucao=100)
```

### Simular apenas formigueiros:
```python
from formigueiros import simular_formigueiro
sim = simular_formigueiro(num_formigas=50, num_passos=200)
```

### Simular apenas mercados:
```python
from mercados import simular_mercado
sim = simular_mercado(preco_inicial=100, dias=252)
stats = sim.obter_estatisticas()
```

---

## Fundamentação Teórica

A Equação de Wilcke combina elementos de:

1. **Equação de Ginzburg-Landau** (auto-interação)
2. **Equação de Fokker-Planck** (difusão estocástica)
3. **Equação de Navier-Stokes** (advecção não-linear)
4. **Movimento Browniano Fracionário** (memória longa)

### Por que funciona para todos os sistemas?

Todos compartilham propriedades fundamentais:
- **Auto-organização**: estruturas emergem de interações locais
- **Não-linearidade**: pequenas perturbações → grandes mudanças
- **Comportamento coletivo**: o todo > soma das partes
- **Padrões logarítmicos/espirais**: ubíquos na natureza

---

## Resultados Esperados

### Galáxias
- Formação de braços espirais
- Curva de rotação plana
- Núcleo brilhante

### Formigueiros
- Trilhas de feromônio emergentes
- Auto-organização de caminhos
- Convergência para fontes de alimento

### Mercados
- Volatilidade variável (clustering)
- Memória longa (Hurst > 0.5)
- Caudas pesadas na distribuição de retornos

---

## Licença

Este trabalho é disponibilizado sob licença MIT.

**© 2026 Luiz Tiago Wilcke**
