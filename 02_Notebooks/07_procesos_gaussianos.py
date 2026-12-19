# %% [markdown]
# # 07 · Procesos gaussianos (GP) de clasificación
#
# Capítulo de procesos gaussianos del libro.
#
# Un proceso gaussiano representa la probabilidad de un mes de bajo rendimiento mediante una **función latente continua** $f(x)$ de las covariables:
#
# $$f(x) \sim \mathcal{GP}\big(m(x),\, k(x, x')\big), \qquad p(y = 1 \mid x) = \sigma\big(f(x)\big)$$
#
# A diferencia del GLM, no impone una relación lineal en la escala logit: el kernel $k(x, x')$ decide qué tan parecidas son las respuestas de dos meses con covariables parecidas, y así capta relaciones no lineales e interacciones.
#
# Pasos:
# 1. División 70 % calibración / 30 % validación, estratificada por clase.
# 2. Comparación de kernels (RBF, Matérn ν = 0,5 / 1,5 / 2,5 y Rational Quadratic) por validación cruzada.
# 3. Ajuste del mejor kernel por máxima verosimilitud marginal, métricas, matrices de confusión, curvas ROC, precisión-recall y de calibración.
# 4. Matriz kernel ordenada por clase, análisis de componentes principales (PCA) y curvas de respuesta.
# 5. Extensión: GP de **regresión** del factor de planta relativo, para comparar el R² con el GLM gaussiano.

# %%
import warnings
warnings.filterwarnings("ignore")
import time, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, RBF, Matern, RationalQuadratic, WhiteKernel
from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_curve, average_precision_score, brier_score_loss,
                             log_loss, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, r2_score)
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA

import statsmodels.api as sm

from herramientas_espaciales import *

const = lambda M: sm.add_constant(pd.DataFrame(M, columns=list(VARS.values())), has_constant="add")  # matriz de diseño para statsmodels

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "07_procesos_gaussianos"
FIG.mkdir(parents=True, exist_ok=True)

pm = pd.read_csv(SALIDA / "datos" / "plantas_mes.csv")
VARS = {"nub_anom": "Anomalía de nubosidad", "pre_anom": "Anomalía de precipitación", "Ra_anom": "Anomalía de Ra",
        "nub_anual": "Nubosidad anual", "precip_anual": "Precipitación anual", "rad_ideam": "Radiación IDEAM"}
media, desv = pm[list(VARS)].mean(), pm[list(VARS)].std()
X = ((pm[list(VARS)] - media) / desv).values
y = pm["bajo_rend"].values
idx = np.arange(len(pm))
i_tr, i_te = train_test_split(idx, test_size=0.30, stratify=y, random_state=42)
X_tr, X_te, y_tr, y_te = X[i_tr], X[i_te], y[i_tr], y[i_te]
print(f"Calibración: {len(i_tr)} ({y_tr.mean() * 100:.1f} % bajo rendimiento) | Validación: {len(i_te)} ({y_te.mean() * 100:.1f} %)")

# %% [markdown]
# ## 0. Fundamentos: distribución gaussiana, conjunta, marginal y condicionada
# Antes de los procesos gaussianos, las cuatro propiedades de la distribución normal en las que se apoyan (secciones iniciales del capítulo 15 del libro), con dos variables de las plantas-mes:
# * $x_1$: anomalía de nubosidad del mes (puntos porcentuales frente a lo normal de la planta).
# * $x_2$: anomalía del factor de planta, $100\,(FP_{relativo} - 1)$, en % frente a la mediana de la planta.
#
# **Distribución gaussiana:** $x \sim \mathcal{N}(\mu, \sigma^2)$, con $p(x) = \frac{1}{\sqrt{2\pi}\,\sigma}\exp\!\big(-\frac{(x-\mu)^2}{2\sigma^2}\big)$.

# %%
from scipy import stats
x1 = pm["nub_anom"].values
x2 = (pm["fp_relativo"].values - 1) * 100
for nom, v in [("Anomalía de nubosidad (pp)", x1), ("Anomalía del factor de planta (%)", x2)]:
    print(f"{nom:36s} μ = {v.mean():7.2f}   σ = {v.std(ddof=1):6.2f}   asimetría = {stats.skew(v):5.2f}   curtosis exceso = {stats.kurtosis(v):5.2f}")

# %% [markdown]
# **Distribución conjunta:** el vector $\mathbf{x} = (x_1, x_2)$ sigue una normal bivariada $\mathcal{N}_2(\boldsymbol\mu, \Sigma)$. La covarianza fuera de la diagonal, $\sigma_{12}$, mide cómo varían juntas; $\rho = \sigma_{12} / (\sigma_1 \sigma_2)$.

# %%
mu = np.array([x1.mean(), x2.mean()])
Sig = np.cov(np.vstack([x1, x2]))
rho = Sig[0, 1] / np.sqrt(Sig[0, 0] * Sig[1, 1])
print("Vector de medias μ =", np.round(mu, 2))
print("Matriz de covarianza Σ =\n", np.round(Sig, 1))
print(f"Correlación ρ = {rho:.3f}")
normal2 = stats.multivariate_normal(mu, Sig)
g1 = np.linspace(-40, 30, 200); g2 = np.linspace(-50, 45, 200)
G1, G2 = np.meshgrid(g1, g2)
dens = normal2.pdf(np.dstack([G1, G2]))

fig = plt.figure(figsize=(17, 6))
for k, (v, nom, col) in enumerate([(x1, "Anomalía de nubosidad (pp)", "#4c72b0"), (x2, "Anomalía del factor de planta (%)", "#dd8452")]):
    ax = fig.add_subplot(1, 3, k + 1)
    ax.hist(v, bins=45, density=True, color=col, alpha=0.55, edgecolor="white", label="Plantas-mes")
    xx = np.linspace(v.min(), v.max(), 300)
    ax.plot(xx, stats.norm.pdf(xx, v.mean(), v.std(ddof=1)), color="k", lw=2.5, label=f"N({v.mean():.1f}; {v.std(ddof=1):.1f}²)")
    ax.set_xlabel(nom, fontsize=13); ax.set_ylabel("Densidad", fontsize=13); ax.tick_params(labelsize=11)
    ax.set_title(("a" if k == 0 else "b") + ". Distribución gaussiana", fontsize=14, loc="left")
    ax.legend(fontsize=11.5, frameon=False, loc="upper left")
ax = fig.add_subplot(1, 3, 3)
ax.scatter(x1, x2, s=5, color="0.55", alpha=0.35, label="Plantas-mes")
cs = ax.contour(G1, G2, dens, levels=6, cmap="viridis", linewidths=2)
ax.set_xlabel("Anomalía de nubosidad (pp)", fontsize=13); ax.set_ylabel("Anomalía del factor de planta (%)", fontsize=13)
ax.set_title(f"c. Distribución conjunta N₂(μ, Σ), ρ = {rho:.2f}", fontsize=14, loc="left"); ax.tick_params(labelsize=11)
ax.set_xlim(-40, 30); ax.set_ylim(-50, 45); ax.legend(fontsize=11.5, frameon=False, loc="upper right", markerscale=4)
plt.tight_layout(); guardar_figura(fig, FIG / "gaussiana_conjunta.png"); plt.show()

# %% [markdown]
# **Distribución marginal:** integrando la conjunta sobre la otra variable, cada marginal es otra gaussiana con la media y la varianza de su diagonal: $x_1 \sim \mathcal{N}(\mu_1, \sigma_{11})$, $x_2 \sim \mathcal{N}(\mu_2, \sigma_{22})$.
#
# **Distribución condicionada:** fijando $x_1 = a$, $x_2 \mid x_1 = a \sim \mathcal{N}\big(\mu_2 + \tfrac{\sigma_{12}}{\sigma_{11}}(a - \mu_1),\; \sigma_{22} - \tfrac{\sigma_{12}^2}{\sigma_{11}}\big)$. La media se desplaza según la correlación y la varianza se reduce. Esta es la operación con la que un proceso gaussiano predice: condiciona lo desconocido en lo observado.

# %%
print(f"Marginal x1: N({mu[0]:.2f}; {Sig[0, 0]:.1f})   Marginal x2: N({mu[1]:.2f}; {Sig[1, 1]:.1f})")
b = Sig[0, 1] / Sig[0, 0]
var_c = Sig[1, 1] - Sig[0, 1] ** 2 / Sig[0, 0]
print(f"x2 | x1 = a ~ N({mu[1]:.2f} + ({b:.3f})·(a − {mu[0]:.2f});  {var_c:.1f})")
print(f"Reducción de la varianza al condicionar: {100 * (1 - var_c / Sig[1, 1]):.1f} %  (= ρ² · 100)")
casos = [-15, 0, 15]
tabla_c = []
for a in casos:
    m_c = mu[1] + b * (a - mu[0])
    cerca = np.abs(x1 - a) <= 2.5
    tabla_c.append({"x1 = a (pp)": a, "Media condicionada (%)": m_c, "Desv. condicionada (%)": np.sqrt(var_c),
                    "Media empírica |x1 − a| ≤ 2,5": x2[cerca].mean(), "n": int(cerca.sum())})
print(pd.DataFrame(tabla_c).round(2).to_string(index=False))

# %%
fig = plt.figure(figsize=(17, 7))
gs = fig.add_gridspec(4, 9, hspace=0.05, wspace=0.05)
axc = fig.add_subplot(gs[1:, 0:3]); axt = fig.add_subplot(gs[0, 0:3], sharex=axc); axr = fig.add_subplot(gs[1:, 3], sharey=axc)
axc.contour(G1, G2, dens, levels=6, cmap="viridis", linewidths=2)
axc.scatter(x1, x2, s=4, color="0.6", alpha=0.3)
colores = {-15: "#4c72b0", 0: "0.25", 15: "#c44e52"}
for a in casos:
    axc.axvline(a, color=colores[a], ls="--", lw=1.8)
axc.set_xlim(-40, 30); axc.set_ylim(-50, 45)
axc.set_xlabel("Anomalía de nubosidad (pp)", fontsize=13); axc.set_ylabel("Anomalía del factor de planta (%)", fontsize=13); axc.tick_params(labelsize=11)
axt.hist(x1, bins=45, density=True, color="#4c72b0", alpha=0.5); axt.plot(g1, stats.norm.pdf(g1, mu[0], np.sqrt(Sig[0, 0])), "k", lw=2)
axt.axis("off"); axt.set_title("a. Conjunta con sus distribuciones marginales", fontsize=14, loc="left")
axr.hist(x2, bins=45, density=True, color="#dd8452", alpha=0.5, orientation="horizontal"); axr.plot(stats.norm.pdf(g2, mu[1], np.sqrt(Sig[1, 1])), g2, "k", lw=2)
axr.axis("off")
ax = fig.add_subplot(gs[:, 5:])
ax.plot(g2, stats.norm.pdf(g2, mu[1], np.sqrt(Sig[1, 1])), color="0.5", lw=2.5, ls=":", label=f"Marginal: N({mu[1]:.1f}; {np.sqrt(Sig[1, 1]):.1f}²)")
for a in casos:
    m_c = mu[1] + b * (a - mu[0])
    ax.plot(g2, stats.norm.pdf(g2, m_c, np.sqrt(var_c)), color=colores[a], lw=2.8, label=f"Nubosidad {a:+d} pp: N({m_c:.1f}; {np.sqrt(var_c):.1f}²)")
    ax.vlines(m_c, 0, stats.norm.pdf(0, 0, np.sqrt(var_c)), color=colores[a], lw=1.2, ls="--")
ax.set_xlabel("Anomalía del factor de planta (%)", fontsize=13); ax.set_ylabel("Densidad", fontsize=13); ax.tick_params(labelsize=11)
ax.set_title("b. Distribución condicionada del factor de planta", fontsize=14, loc="left")
ax.legend(fontsize=11.5, frameon=False, loc="upper left")
ax.set_ylim(0, stats.norm.pdf(0, 0, np.sqrt(var_c)) * 1.5)
guardar_figura(fig, FIG / "marginal_condicionada.png"); plt.show()

# %% [markdown]
# ### 0.1 Matriz de covarianza (kernel)
# Un proceso gaussiano es una gaussiana multivariada sobre los valores de una función $f(x)$. Su matriz de covarianza no se estima punto a punto: la da un **kernel** $k(x, x')$, que dice cuánto se parecen $f(x)$ y $f(x')$ según la distancia entre $x$ y $x'$. Aquí $x$ es la anomalía de nubosidad (pp) y se comparan tres kernels del libro, con $\ell = 10$ pp y $\sigma_f = 1$:
# * RBF: $k = \sigma_f^2 \exp(-d^2 / 2\ell^2)$, funciones muy suaves.
# * Matérn ν = 0,5: $k = \sigma_f^2 \exp(-d / \ell)$, funciones rugosas.
# * Rational Quadratic: $k = \sigma_f^2 (1 + d^2 / 2\alpha\ell^2)^{-\alpha}$, mezcla de escalas (α = 1).

# %%
ELL = 10.0
kern_ej = {"RBF": RBF(ELL), "Matérn ν = 0,5": Matern(ELL, nu=0.5), "Rational Quadratic": RationalQuadratic(ELL, alpha=1.0)}
col_k = {"RBF": "#4c72b0", "Matérn ν = 0,5": "#c44e52", "Rational Quadratic": "#55a868"}
xg = np.linspace(-30, 25, 56)[:, None]
d = np.linspace(0, 40, 200)
for nom, k in kern_ej.items():
    v = k(np.array([[0.0]]), np.array([[5.0], [10.0], [20.0]]))[0]
    print(f"{nom:20s} k(d = 5) = {v[0]:.3f}   k(d = 10) = {v[1]:.3f}   k(d = 20) = {v[2]:.3f}")
fig, axs = plt.subplots(1, 2, figsize=(16, 6.4), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axs[0]
for nom, k in kern_ej.items():
    ax.plot(d, k(np.array([[0.0]]), d[:, None])[0], lw=3, color=col_k[nom], label=nom)
ax.set_xlabel("Distancia entre dos meses, |x − x′| (pp de nubosidad)", fontsize=13); ax.set_ylabel("Covarianza k(x, x′)", fontsize=13)
ax.set_title(f"a. Tres kernels con ℓ = {ELL:.0f} pp", fontsize=14, loc="left"); ax.tick_params(labelsize=12)
ax.legend(fontsize=12.5, frameon=False); ax.grid(True, ls="--", alpha=0.4); ax.set_ylim(0, 1.03)
ax = axs[1]
K_rbf = kern_ej["RBF"](xg)
im = ax.imshow(K_rbf, cmap="viridis", extent=[xg.min(), xg.max(), xg.max(), xg.min()], vmin=0, vmax=1)
cb = plt.colorbar(im, ax=ax, shrink=0.85); cb.set_label("Covarianza", fontsize=12); cb.ax.tick_params(labelsize=11)
ax.set_xlabel("Anomalía de nubosidad x (pp)", fontsize=13); ax.set_ylabel("Anomalía de nubosidad x′ (pp)", fontsize=13)
ax.set_title(f"b. Matriz de covarianza K (RBF), {len(xg)} × {len(xg)}", fontsize=14, loc="left"); ax.tick_params(labelsize=12)
plt.tight_layout(); guardar_figura(fig, FIG / "kernel_matriz.png"); plt.show()

# %% [markdown]
# ### 0.2 Prior y posterior con diferentes kernels
# **Prior:** funciones que el GP considera posibles antes de ver datos (media cero, covarianza del kernel). **Posterior:** el mismo GP condicionado en los datos, con la fórmula de la distribución condicionada de la sección 0: $\bar f_* = K_*^\top (K + \sigma_n^2 I)^{-1} \mathbf{y}$, $\mathrm{cov}(f_*) = K_{**} - K_*^\top (K + \sigma_n^2 I)^{-1} K_*$.
# Se ajusta la anomalía del factor de planta ($y$, %) en función de la anomalía de nubosidad ($x$, pp) con 300 plantas-mes al azar; amplitud, longitud de escala y ruido se optimizan por verosimilitud marginal.

# %%
rng1 = np.random.default_rng(3)
i_s = rng1.choice(len(x1), 300, replace=False)
xs, ys = x1[i_s][:, None], x2[i_s]
xp = np.linspace(-40, 27, 200)[:, None]
base = {"RBF": RBF(10.0, (1, 100)), "Matérn ν = 0,5": Matern(10.0, (1, 100), nu=0.5), "Rational Quadratic": RationalQuadratic(10.0, 1.0, (1, 100), (1e-2, 1e2))}
fig, axs = plt.subplots(2, 3, figsize=(17, 9), sharex=True)
filas_pp = []
for j, (nom, kb) in enumerate(base.items()):
    kern = C(100.0, (1, 1e4)) * kb + WhiteKernel(150.0, (1, 1e4))
    g = GaussianProcessRegressor(kern, normalize_y=False, n_restarts_optimizer=2, random_state=0).fit(xs, ys)
    k_f = g.kernel_.k1
    prior_s = GaussianProcessRegressor(k_f, optimizer=None).sample_y(xp, 4, random_state=1)
    m, sd = g.predict(xp, return_std=True)
    gl = GaussianProcessRegressor(k_f, alpha=g.kernel_.k2.noise_level, optimizer=None).fit(xs, ys)
    m_f, sd_f = gl.predict(xp, return_std=True)
    post_s = gl.sample_y(xp, 4, random_state=1)
    filas_pp.append({"Kernel": nom, "Kernel optimizado": str(g.kernel_), "Log-verosimilitud marginal": g.log_marginal_likelihood_value_,
                     "Pendiente media (%/pp)": np.polyfit(xp[:, 0], m_f, 1)[0]})
    ax = axs[0, j]
    ax.fill_between(xp[:, 0], -1.96 * np.sqrt(k_f.k1.constant_value), 1.96 * np.sqrt(k_f.k1.constant_value), color=col_k[nom], alpha=0.12)
    ax.plot(xp[:, 0], prior_s, lw=1.8, alpha=0.9); ax.axhline(0, color="k", lw=1)
    ax.set_title(f"Prior · {nom}", fontsize=14, loc="left")
    ax = axs[1, j]
    ax.scatter(xs[:, 0], ys, s=8, color="0.6", alpha=0.5)
    ax.fill_between(xp[:, 0], m_f - 1.96 * sd_f, m_f + 1.96 * sd_f, color=col_k[nom], alpha=0.25)
    ax.plot(xp[:, 0], post_s, lw=1, alpha=0.7); ax.plot(xp[:, 0], m_f, color=col_k[nom], lw=3.2)
    ax.set_title(f"Posterior · {nom}", fontsize=14, loc="left")
    ax.set_xlabel("Anomalía de nubosidad (pp)", fontsize=13)
for ax in axs.ravel():
    ax.tick_params(labelsize=11); ax.grid(True, ls="--", alpha=0.4)
for ax in axs[:, 0]:
    ax.set_ylabel("Anomalía del factor de planta (%)", fontsize=12)
for ax in axs[1]:
    ax.set_ylim(-40, 35)
plt.tight_layout(); guardar_figura(fig, FIG / "prior_posterior_kernels.png"); plt.show()
pd.set_option("display.max_colwidth", 90)
print(pd.DataFrame(filas_pp).round(3).to_string(index=False))

# %% [markdown]
# ## 1. Comparación de kernels por validación cruzada (3 particiones sobre la calibración)

# %%
def kernels():
    return {
        "RBF": C(1.0, (1e-2, 1e2)) * RBF(1.0, (1e-2, 1e2)),
        "Matérn 0.5": C(1.0, (1e-2, 1e2)) * Matern(1.0, (1e-2, 1e2), nu=0.5),
        "Matérn 1.5": C(1.0, (1e-2, 1e2)) * Matern(1.0, (1e-2, 1e2), nu=1.5),
        "Matérn 2.5": C(1.0, (1e-2, 1e2)) * Matern(1.0, (1e-2, 1e2), nu=2.5),
        "Rational Quadratic": C(1.0, (1e-2, 1e2)) * RationalQuadratic(1.0, 1.0, (1e-2, 1e2), (1e-2, 1e2)),
    }

skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
filas = []
t0 = time.time()
for nom in kernels():
    for f, (a, b) in enumerate(skf.split(X_tr, y_tr)):
        gp = GaussianProcessClassifier(kernels()[nom], n_restarts_optimizer=0, random_state=0).fit(X_tr[a], y_tr[a])
        p = gp.predict_proba(X_tr[b])[:, 1]
        filas.append({"Kernel": nom, "Partición": f + 1, "AUC": roc_auc_score(y_tr[b], p), "Brier": brier_score_loss(y_tr[b], p),
                      "Log-loss": log_loss(y_tr[b], p), "Kernel ajustado": str(gp.kernel_)})
    print(f"  {nom:20s} listo ({time.time() - t0:.0f} s)")
cv = pd.DataFrame(filas)
ranking = cv.groupby("Kernel")[["AUC", "Brier", "Log-loss"]].agg(["mean", "std"])
ranking.columns = [f"{a} {b}" for a, b in ranking.columns]
ranking = ranking.sort_values("AUC mean", ascending=False)
ranking.insert(0, "Puesto", range(1, len(ranking) + 1))
ranking.round(4)

# %%
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
orden = ranking.index.tolist()
for ax, m in zip(axs, ["AUC", "Brier", "Log-loss"]):
    sns.boxplot(data=cv, x="Kernel", y=m, order=orden, ax=ax, palette="Set2")
    sns.stripplot(data=cv, x="Kernel", y=m, order=orden, ax=ax, color="k", size=4)
    ax.set_title(f"{m} en validación cruzada"); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=30)
plt.tight_layout(); guardar_figura(fig, FIG / "cv_kernels.png"); plt.show()
MEJOR = ranking.index[0]
print("Mejor kernel por AUC medio:", MEJOR)

# %% [markdown]
# ## 2. Ajuste final del mejor kernel
# Los hiperparámetros (amplitud σ_f y longitud de escala ℓ) se optimizan por máxima verosimilitud marginal (aproximación de Laplace), con 3 reinicios.

# %%
t0 = time.time()
gpc = GaussianProcessClassifier(kernels()[MEJOR], n_restarts_optimizer=3, random_state=0).fit(X_tr, y_tr)
print(f"Ajuste en {time.time() - t0:.0f} s")
print("Kernel optimizado:", gpc.kernel_)
th = dict(zip([h.name for h in gpc.kernel_.hyperparameters], np.exp(gpc.kernel_.theta)))
sigma_f = np.sqrt(th["k1__constant_value"])
ell = th.get("k2__length_scale")
print(f"Amplitud (desviación estándar a priori) σ_f = {sigma_f:.3f} | longitud de escala ℓ = {ell:.3f}")
print(f"Log-verosimilitud marginal: {gpc.log_marginal_likelihood_value_:.2f}")

p_tr = gpc.predict_proba(X_tr)[:, 1]
p_te = gpc.predict_proba(X_te)[:, 1]
fpr, tpr, umb = roc_curve(y_tr, p_tr)
U = umb[np.argmax(tpr - fpr)]      # umbral de Youden en calibración

def metricas(y, p, u):
    pred = (p >= u).astype(int)
    return {"AUC": roc_auc_score(y, p), "R²": r2_score(y, p), "Brier": brier_score_loss(y, p), "Log-loss": log_loss(y, p),
            "AP (área PR)": average_precision_score(y, p), "Exactitud": accuracy_score(y, pred),
            "Precisión": precision_score(y, pred, zero_division=0), "Sensibilidad": recall_score(y, pred), "F1": f1_score(y, pred)}

# GLM con la misma partición, como referencia
glm_tr = sm.GLM(y_tr, const(X_tr), family=sm.families.Binomial()).fit()
pg_tr = glm_tr.predict(const(X_tr))
pg_te = glm_tr.predict(const(X_te))
fg, tg, ug = roc_curve(y_tr, pg_tr); U_glm = ug[np.argmax(tg - fg)]
tabla_met = pd.DataFrame({f"GP {MEJOR} — calibración": metricas(y_tr, p_tr, U), f"GP {MEJOR} — validación": metricas(y_te, p_te, U),
                          "GLM — calibración": metricas(y_tr, pg_tr, U_glm), "GLM — validación": metricas(y_te, pg_te, U_glm)})
print(f"Umbral de Youden: GP = {U:.3f} | GLM = {U_glm:.3f}")
tabla_met.round(4)

# %% [markdown]
# ### 2.1 Matrices de confusión

# %%
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, yy, pp, tit in [(axs[0], y_tr, p_tr, "Calibración"), (axs[1], y_te, p_te, "Validación")]:
    cm = confusion_matrix(yy, (pp >= U).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, xticklabels=["Pred. normal", "Pred. bajo"], yticklabels=["Obs. normal", "Obs. bajo"])
    ax.set_title(f"{tit} (umbral {U:.3f})")
plt.suptitle(f"Matrices de confusión — GP {MEJOR}", fontweight="bold"); plt.tight_layout()
guardar_figura(fig, FIG / "confusion_gp.png"); plt.show()

# %% [markdown]
# ### 2.2 Curvas ROC, precisión-recall y de calibración

# %%
fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
ax = axs[0]
for yy, pp, tit, c, ls in [(y_tr, p_tr, "GP calibración", "#4c72b0", "-"), (y_te, p_te, "GP validación", "#c44e52", "-"),
                           (y_te, pg_te, "GLM validación", "0.4", "--")]:
    f_, t_, _ = roc_curve(yy, pp); ax.plot(f_, t_, color=c, ls=ls, lw=2, label=f"{tit} (AUC = {roc_auc_score(yy, pp):.3f})")
ax.plot([0, 1], [0, 1], "k:", lw=1); ax.set_xlabel("Falsos positivos"); ax.set_ylabel("Verdaderos positivos"); ax.set_title("Curvas ROC"); ax.legend(fontsize=8)
ax = axs[1]
for yy, pp, tit, c, ls in [(y_tr, p_tr, "GP calibración", "#4c72b0", "-"), (y_te, p_te, "GP validación", "#c44e52", "-"),
                           (y_te, pg_te, "GLM validación", "0.4", "--")]:
    pr, rc, _ = precision_recall_curve(yy, pp); ax.plot(rc, pr, color=c, ls=ls, lw=2, label=f"{tit} (AP = {average_precision_score(yy, pp):.3f})")
ax.axhline(y.mean(), color="k", ls=":", lw=1, label=f"Prevalencia = {y.mean():.3f}")
ax.set_xlabel("Sensibilidad (recall)"); ax.set_ylabel("Precisión"); ax.set_title("Curvas precisión-recall"); ax.legend(fontsize=8)
ax = axs[2]
for yy, pp, tit, c in [(y_tr, p_tr, "Calibración", "#4c72b0"), (y_te, p_te, "Validación", "#c44e52")]:
    pr_real, pr_pred = calibration_curve(yy, pp, n_bins=8, strategy="quantile")
    ax.plot(pr_pred, pr_real, "o-", color=c, label=f"{tit}, Brier = {brier_score_loss(yy, pp):.3f}")
lim = [0, max(0.5, p_te.max())]; ax.plot(lim, lim, "k--", lw=1, label="Calibración perfecta")
ax.set_xlabel("Probabilidad predicha"); ax.set_ylabel("Frecuencia observada"); ax.set_title("Curva de calibración"); ax.legend(fontsize=8)
for a in axs: a.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "roc_pr_calibracion_gp.png"); plt.show()

# %% [markdown]
# ### 2.3 Distribución de las probabilidades en validación

# %%
fig, ax = plt.subplots(figsize=(8, 4))
bins = np.linspace(0, max(p_te.max(), 0.6), 30)
ax.hist(p_te[y_te == 0], bins=bins, density=True, alpha=0.6, color="#4c72b0", label="Meses normales")
ax.hist(p_te[y_te == 1], bins=bins, density=True, alpha=0.6, color="#c44e52", label="Meses de bajo rendimiento")
ax.axvline(U, color="k", ls="--", label=f"Umbral de Youden ({U:.3f})")
ax.set_xlabel("Probabilidad predicha de bajo rendimiento"); ax.set_ylabel("Densidad"); ax.set_title("Distribución de probabilidades en validación")
ax.legend(); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "distribucion_probabilidades.png"); plt.show()

# %% [markdown]
# ## 3. Matriz kernel ordenada por clase
# La covarianza entre dos meses según el kernel optimizado. Si al ordenar por clase aparecen bloques, los meses de una misma clase tienden a tener covariables parecidas.

# %%
rng = np.random.default_rng(1)
sel = np.concatenate([rng.choice(np.where(y_tr == 0)[0], 250, replace=False), np.where(y_tr == 1)[0]])
K = gpc.kernel_(X_tr[sel])
orden_cls = np.argsort(y_tr[sel], kind="stable")
fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
im = axs[0].imshow(K, cmap="viridis"); plt.colorbar(im, ax=axs[0], shrink=0.8)
axs[0].set_title(f"Matriz kernel {MEJOR} de {len(sel)} meses")
im = axs[1].imshow(K[np.ix_(orden_cls, orden_cls)], cmap="viridis"); plt.colorbar(im, ax=axs[1], shrink=0.8)
n0 = (y_tr[sel] == 0).sum()
axs[1].axhline(n0, color="w", lw=1.5); axs[1].axvline(n0, color="w", lw=1.5)
axs[1].set_title("Ordenada por clase (normal | bajo rendimiento)")
plt.tight_layout(); guardar_figura(fig, FIG / "matriz_kernel.png"); plt.show()
k00 = K[np.ix_(orden_cls[:n0], orden_cls[:n0])].mean(); k11 = K[np.ix_(orden_cls[n0:], orden_cls[n0:])].mean(); k01 = K[np.ix_(orden_cls[:n0], orden_cls[n0:])].mean()
print(f"Covarianza media: normal-normal = {k00:.3f} | bajo-bajo = {k11:.3f} | normal-bajo = {k01:.3f}")

# %% [markdown]
# ## 4. Análisis de componentes principales (PCA)

# %%
p_todo = gpc.predict_proba(X)[:, 1]
pca = PCA(n_components=2).fit(X)
Z = pca.transform(X)
cargas = pd.DataFrame(pca.components_.T, index=list(VARS.values()), columns=["CP1", "CP2"])
print("Varianza explicada:", (pca.explained_variance_ratio_ * 100).round(1), "% | total:", round(pca.explained_variance_ratio_.sum() * 100, 1), "%")
fig, ax = plt.subplots(figsize=(9, 7))
sc = ax.scatter(Z[:, 0], Z[:, 1], c=p_todo, cmap="magma_r", s=12, alpha=0.8)
ax.scatter(Z[y == 1, 0], Z[y == 1, 1], facecolor="none", edgecolor="#2ca02c", s=30, lw=0.8, label="Mes de bajo rendimiento observado")
plt.colorbar(sc, ax=ax, label="Probabilidad predicha (GP)")
esc = np.abs(Z).max() * 0.8
for v, (a, b) in cargas.iterrows():
    ax.arrow(0, 0, a * esc, b * esc, color="#1f77b4", width=0.02, head_width=0.15)
    ax.text(a * esc * 1.12, b * esc * 1.12, v, color="#1f77b4", fontsize=9, ha="center")
ax.set_xlabel(f"CP1 ({pca.explained_variance_ratio_[0] * 100:.1f} %)"); ax.set_ylabel(f"CP2 ({pca.explained_variance_ratio_[1] * 100:.1f} %)")
ax.set_title(f"Proceso gaussiano {MEJOR} proyectado sobre los componentes principales"); ax.legend(loc="lower right", fontsize=8); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "pca_gp.png"); plt.show()
cargas.round(3)

# %% [markdown]
# ## 5. Curvas de respuesta
# Probabilidad predicha al variar una covariable entre sus percentiles 2 y 98, con las demás en su mediana. La banda es ± 1 desviación estándar de la función latente transformada. Se compara con el GLM.

# %%
fig, axs = plt.subplots(2, 3, figsize=(15, 8))
for j, (ax, (c, nom)) in enumerate(zip(axs.ravel(), VARS.items())):
    base = np.median(X, axis=0)
    g_ = np.linspace(np.percentile(X[:, j], 2), np.percentile(X[:, j], 98), 60)
    M = np.tile(base, (len(g_), 1)); M[:, j] = g_
    mu_l, var_l = gpc.latent_mean_and_variance(M)
    sd_l = np.sqrt(var_l)
    sig = lambda z: 1 / (1 + np.exp(-z))
    xx = g_ * desv[c] + media[c]
    ax.fill_between(xx, sig(mu_l - sd_l), sig(mu_l + sd_l), color="#c44e52", alpha=0.2)
    ax.plot(xx, gpc.predict_proba(M)[:, 1], color="#c44e52", lw=2, label=f"GP {MEJOR}")
    ax.plot(xx, glm_tr.predict(const(M)), color="0.3", ls="--", lw=1.5, label="GLM")
    ax.set_xlabel(nom); ax.set_ylabel("P(bajo rendimiento)"); ax.grid(True, ls="--", alpha=0.4)
    ax2 = ax.twinx(); ax2.hist(pm[c], bins=30, color="0.85", zorder=0); ax2.set_yticks([]); ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
axs[0, 0].legend(fontsize=8)
plt.suptitle("Curvas de respuesta del proceso gaussiano", fontweight="bold"); plt.tight_layout()
guardar_figura(fig, FIG / "curvas_respuesta.png"); plt.show()

# %% [markdown]
# ## 6. Extensión: GP de regresión del factor de planta relativo
# Mismas covariables y misma partición. Kernel Matérn 1,5 + ruido blanco (`WhiteKernel`).

# %%
y_fp = pm["fp_relativo"].values
t0 = time.time()
k_reg = C(0.01, (1e-4, 1)) * Matern(1.0, (1e-2, 1e2), nu=1.5) + WhiteKernel(0.01, (1e-5, 1))
gpr = GaussianProcessRegressor(k_reg, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(X_tr, y_fp[i_tr])
print(f"Ajuste en {time.time() - t0:.0f} s | kernel: {gpr.kernel_}")
yr_tr, yr_te = gpr.predict(X_tr), gpr.predict(X_te)
glm_fp = sm.GLM(y_fp[i_tr], const(X_tr), family=sm.families.Gaussian()).fit()
yg_tr = glm_fp.predict(const(X_tr))
yg_te = glm_fp.predict(const(X_te))
tab_r = pd.DataFrame({"R² calibración": [r2_score(y_fp[i_tr], yr_tr), r2_score(y_fp[i_tr], yg_tr)],
                      "R² validación": [r2_score(y_fp[i_te], yr_te), r2_score(y_fp[i_te], yg_te)],
                      "RMSE validación": [np.sqrt(np.mean((y_fp[i_te] - yr_te) ** 2)), np.sqrt(np.mean((y_fp[i_te] - yg_te) ** 2))]},
                     index=["GP regresión (Matérn 1.5)", "GLM gaussiano"])
fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
for ax, pr, tit in [(axs[0], yg_te, "GLM gaussiano"), (axs[1], yr_te, "GP regresión (Matérn 1,5)")]:
    ax.scatter(pr, y_fp[i_te], s=14, alpha=0.5, color="#4c72b0", label="Plantas-mes de validación")
    ax.plot([0.4, 1.5], [0.4, 1.5], "k--", label="1:1"); ax.set_xlabel("FP relativo predicho", fontsize=13)
    ax.set_title(f"{tit}: R² validación = {r2_score(y_fp[i_te], pr):.2f}", fontsize=14, loc="left"); ax.grid(True, ls="--", alpha=0.4)
    ax.tick_params(labelsize=12); ax.legend(fontsize=12, frameon=False, loc="upper left")
axs[0].set_ylabel("FP relativo observado", fontsize=13)
plt.tight_layout(); guardar_figura(fig, FIG / "gp_regresion_fp.png"); plt.show()
tab_r.round(4)

# %% [markdown]
# ## 7. Guardar el modelo y las predicciones

# %%
lat_mu, lat_var = gpc.latent_mean_and_variance(X)
pm_out = pm[["codigo_xm", "mes", "lon", "lat", "bajo_rend", "fp_relativo"]].copy()
pm_out["prob_gp"] = p_todo
pm_out["latente_media"] = lat_mu
pm_out["latente_sd"] = np.sqrt(lat_var)
pm_out["fp_rel_gp"] = gpr.predict(X)
pm_out["conjunto"] = np.where(np.isin(idx, i_tr), "calibración", "validación")
pm_out["residuo_gp"] = pm_out["bajo_rend"] - pm_out["prob_gp"]
pm_out.to_csv(SALIDA / "datos" / "gp_predicciones.csv", index=False)
with open(SALIDA / "datos" / "modelos_gp.pkl", "wb") as f:
    pickle.dump({"gpc": gpc, "gpr": gpr, "vars": list(VARS), "media": media, "desv": desv, "umbral": U, "kernel": MEJOR}, f)
ranking.to_csv(SALIDA / "datos" / "ranking_cv_kernels.csv")
cv.to_csv(SALIDA / "datos" / "resultados_cv_kernels.csv", index=False)
tabla_met.to_csv(SALIDA / "datos" / "gp_metricas.csv")
print("Modelo y predicciones guardados.")
