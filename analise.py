"""
MCEQ 12576 - Projeto Final (PUC-Campinas, 2o sem. 2026)
Uso de assistentes de IA e horas diarias de codificacao.

Executar:  python analise.py
Entrada:   dados/brutos/ai_dev_productivity.csv (Kaggle, A. Soundankar, Apache 2.0)
Saidas:    dados/limpos/dados_limpos.csv
           resultados/descritiva.csv, resultados/testes.txt, resultados/figura1.png

Analise confirmatoria (definida no protocolo):
  H0: mu_AltaIA >= mu_BaixaIA   H1: mu_AltaIA < mu_BaixaIA  (unilateral a esquerda)
  Teste principal: t de Welch, alpha = 0,05
  Teste alternativo / sensibilidade: U de Mann-Whitney (unilateral)
  Efeito: diferenca de medias com IC 95% e d de Cohen com IC 95%
Analise exploratoria (fora do protocolo): Welch bilateral e correlacao de Spearman.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALPHA = 0.05
RAIZ = Path(__file__).resolve().parent
BRUTOS = RAIZ / "dados" / "brutos" / "ai_dev_productivity.csv"
LIMPOS = RAIZ / "dados" / "limpos" / "dados_limpos.csv"
RES = RAIZ / "resultados"
RES.mkdir(exist_ok=True)
LIMPOS.parent.mkdir(parents=True, exist_ok=True)

# 1. Carga e limpeza ---------------------------------------------------------
df = pd.read_csv(BRUTOS, encoding="utf-8-sig")
n_bruto = len(df)
df = df.dropna(subset=["hours_coding", "ai_usage_hours"])
df = df[(df.hours_coding.between(0, 24)) & (df.ai_usage_hours.between(0, 24))]
n_excluidos = n_bruto - len(df)

mediana = df.ai_usage_hours.median()
df["grupo"] = np.where(df.ai_usage_hours > mediana, "Alta IA", "Baixa IA")
df.to_csv(LIMPOS, index=False)

alta = df.loc[df.grupo == "Alta IA", "hours_coding"].to_numpy()
baixa = df.loc[df.grupo == "Baixa IA", "hours_coding"].to_numpy()

# 2. Descritiva ----------------------------------------------------------------
def descr(x):
    q1, q3 = np.percentile(x, [25, 75])
    return dict(n=len(x), media=x.mean(), dp=x.std(ddof=1), mediana=np.median(x),
                iiq=q3 - q1, minimo=x.min(), maximo=x.max())

tab = pd.DataFrame({"Alta IA": descr(alta), "Baixa IA": descr(baixa),
                    "Total": descr(df.hours_coding.to_numpy())}).T
tab.round(2).to_csv(RES / "descritiva.csv")

# 3. Pressupostos ----------------------------------------------------------------
sw_a, sw_b = stats.shapiro(alta), stats.shapiro(baixa)
lev = stats.levene(alta, baixa)

# 4. Teste confirmatorio ---------------------------------------------------------
welch = stats.ttest_ind(alta, baixa, equal_var=False, alternative="less")
mw = stats.mannwhitneyu(alta, baixa, alternative="less")
dif = alta.mean() - baixa.mean()
se = np.sqrt(alta.var(ddof=1) / len(alta) + baixa.var(ddof=1) / len(baixa))
gl = welch.df
ic_bi = (dif - stats.t.ppf(0.975, gl) * se, dif + stats.t.ppf(0.975, gl) * se)
lim_sup_uni = dif + stats.t.ppf(0.95, gl) * se

n1, n2 = len(alta), len(baixa)
sp = np.sqrt(((n1 - 1) * alta.var(ddof=1) + (n2 - 1) * baixa.var(ddof=1)) / (n1 + n2 - 2))
d = dif / sp
se_d = np.sqrt((n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2)))
ic_d = (d - 1.96 * se_d, d + 1.96 * se_d)

# 5. Exploratorio ----------------------------------------------------------------
welch_bi = stats.ttest_ind(alta, baixa, equal_var=False)
rho = stats.spearmanr(df.ai_usage_hours, df.hours_coding)

with open(RES / "testes.txt", "w", encoding="utf-8") as f:
    p = lambda *a: print(*a, file=f)
    p(f"N bruto = {n_bruto}; excluidos = {n_excluidos}; N analisado = {len(df)}")
    p(f"Mediana de ai_usage_hours (ponto de corte) = {mediana:.2f} h")
    p(f"n Alta IA = {n1}; n Baixa IA = {n2}")
    p("\nDESCRITIVA (hours_coding, h)\n" + tab.round(2).to_string())
    p("\nPRESSUPOSTOS")
    p(f"Shapiro-Wilk Alta IA: W = {sw_a.statistic:.4f}; p = {sw_a.pvalue:.4f}")
    p(f"Shapiro-Wilk Baixa IA: W = {sw_b.statistic:.4f}; p = {sw_b.pvalue:.4f}")
    p(f"Levene: F = {lev.statistic:.4f}; p = {lev.pvalue:.4f}")
    p("\nCONFIRMATORIO (H1: mu_Alta < mu_Baixa)")
    p(f"Welch unilateral: t({gl:.2f}) = {welch.statistic:.3f}; p = {welch.pvalue:.4f}")
    p(f"Decisao (alpha = {ALPHA}): {'rejeita H0' if welch.pvalue < ALPHA else 'nao rejeita H0'}")
    p(f"Mann-Whitney unilateral: U = {mw.statistic:.1f}; p = {mw.pvalue:.4f}")
    p(f"Diferenca (Alta - Baixa) = {dif:.3f} h; IC95% bilateral = [{ic_bi[0]:.3f}; {ic_bi[1]:.3f}]")
    p(f"Limite superior unilateral 95% = {lim_sup_uni:.3f} h")
    p(f"d de Cohen = {d:.3f}; IC95% = [{ic_d[0]:.3f}; {ic_d[1]:.3f}]")
    p("\nEXPLORATORIO (fora do protocolo)")
    p(f"Welch bilateral: t = {welch_bi.statistic:.3f}; p = {welch_bi.pvalue:.3e}")
    p(f"Spearman ai_usage_hours x hours_coding: rho = {rho.statistic:.3f}; p = {rho.pvalue:.3e}")

# 6. Figura ----------------------------------------------------------------------
plt.rcParams.update({"font.size": 7})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.4, 2.5), gridspec_kw={"width_ratios": [1, 1.2]})
cores = {"Baixa IA": "#8aa1c1", "Alta IA": "#d08a5a"}
ordem = ["Baixa IA", "Alta IA"]
dados = [baixa, alta]
bp = ax1.boxplot(dados, widths=0.5, patch_artist=True, showmeans=True,
                 meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=5),
                 medianprops=dict(color="black"), flierprops=dict(markersize=3))
for patch, g in zip(bp["boxes"], ordem):
    patch.set_facecolor(cores[g])
rng = np.random.default_rng(2026)
for i, x in enumerate(dados, start=1):
    ax1.scatter(i + rng.uniform(-0.15, 0.15, len(x)), x, s=1.5, color="black", alpha=0.25, zorder=3)
ax1.set_xticks([1, 2], [f"Baixa IA\n(≤{mediana:.2f} h)".replace(".", ","), f"Alta IA\n(>{mediana:.2f} h)".replace(".", ",")], fontsize=6)
ax1.set_ylabel("Horas de codificação por dia (h)")
ax1.set_ylim(0, 12.5)
ax1.set_title("(A) Distribuição", fontsize=7)

for i, x in enumerate(dados):
    m = x.mean(); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    ax2.errorbar(i, m, yerr=h, fmt="o", color=cores[ordem[i]], ecolor="black", capsize=4, markersize=5)
    ax2.annotate(f"{m:.2f} h\n[{m-h:.2f}; {m+h:.2f}]".replace(".", ","), (i, m), xytext=(9, -6),
                 textcoords="offset points", fontsize=6)
ax2.set_xticks([0, 1], ordem)
ax2.set_xlim(-0.5, 1.9)
ax2.set_ylim(0, 7)
ax2.set_ylabel("Média de horas de codificação (h)")
ax2.set_xlim(-0.5, 2.0)
ax2.set_title("(B) Médias com IC 95%", fontsize=7)
for a in (ax1, ax2):
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(RES / "figura1.png", dpi=300)

print((RES / "testes.txt").read_text(encoding="utf-8"))
