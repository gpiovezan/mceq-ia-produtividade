# Uso de assistentes de IA e horas diárias de codificação

Projeto Final de MCEQ 12576 (Métodos de Computação Experimental e Quantitativa), PUC-Campinas, 2º semestre de 2026.

**Equipe:** Guilherme Giusepe Piovezan (24014345), Talitha Barbosa Gentil (24013755), Renan Martins Lother (24006902)

## Pergunta

Em registros diários de trabalho de desenvolvedores, os dias com maior uso de assistentes de IA têm menos horas de codificação do que os dias com pouco ou nenhum uso?

- H0: μ_AltaIA ≥ μ_BaixaIA
- H1: μ_AltaIA < μ_BaixaIA (unilateral à esquerda)
- Estudo **observacional**, com 2 grupos independentes formados pela mediana de `ai_usage_hours`. As conclusões indicam associação, não causa.

## Dados

| Campo | Valor |
|---|---|
| Base | AI Developer Productivity Dataset |
| Autor | Atharva Soundankar |
| Origem | https://www.kaggle.com/datasets/atharvasoundankar/ai-developer-productivity-dataset |
| Cópia idêntica | https://github.com/prokriti11/AI-Developer-Productivity (`data/raw/ai_dev_productivity.csv`) |
| Licença | Apache 2.0 (permite redistribuição) |
| Data de acesso | 07/12/2026 |
| Tamanho | 500 registros diários × 9 variáveis; dados **simulados** (sintéticos) |

O arquivo bruto está em `dados/brutos/` e não deve ser editado à mão. O script gera `dados/limpos/`.

## Como reexecutar

```bash
pip install -r requirements.txt
python analise.py
```

Saídas:

- `resultados/testes.txt`: descritiva, pressupostos, testes, IC e tamanho de efeito (são os números do artigo)
- `resultados/descritiva.csv`
- `resultados/figura1.png`: Figura 1 do artigo

O script não tem etapas aleatórias. A única aleatoriedade é o deslocamento horizontal dos pontos na figura, que usa a semente fixa `default_rng(2026)`.

## Análises

- **Confirmatória** (prevista no protocolo): t de Welch unilateral, α = 0,05; Mann-Whitney unilateral como sensibilidade; diferença de médias com IC 95%; d de Cohen com IC 95%.
- **Exploratória** (fora do protocolo): Welch bilateral e correlação de Spearman entre `ai_usage_hours` e `hours_coding`.

Foram feitos 4 testes de hipótese: 2 confirmatórios e 2 exploratórios. Nenhuma observação foi excluída.
