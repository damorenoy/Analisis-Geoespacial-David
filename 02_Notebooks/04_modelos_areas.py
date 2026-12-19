# %% [markdown]
# # 04 · Modelos de área: municipios con plantas solares
#
# Modelos de conteo y regresión por municipio y por planta.
#
# **Unidad de análisis:** los 49 municipios donde operan las 74 plantas del modelo.
#
# Dos variables respuesta:
# 1. **Conteo** `n_bajo`: número de meses de bajo rendimiento (todas las plantas del municipio), con *offset* log(`n_meses`) = log de las plantas-mes observadas. Modelos: Poisson, Binomial Negativa, Poisson y Binomial Negativa cero-infladas.
# 2. **Continua** `fp_medio`: factor de planta medio del municipio. Modelos de regresión espacial por máxima verosimilitud (OLS, SLX, SAR, SEM, SDM, SDEM), OLS por regímenes de lluvia y regresión geográficamente ponderada (GWR).
#
# Covariables (estandarizadas): nubosidad media anual, precipitación anual, estacionalidad de la precipitación (coeficiente de variación mensual) y radiación IDEAM.
# Matriz de pesos: 4 vecinos más cercanos entre centroides, simetrizada (`libpysal`).
#
# Librerías: `statsmodels` (modelos de conteo y OLS), `libpysal` y `esda` (pesos y Moran), `spreg` (regresión espacial y regímenes) y `mgwr` (GWR).

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import libpysal
import esda
import spreg
from mgwr.sel_bw import Sel_BW
from mgwr.gwr import GWR

from herramientas_espaciales import *
from modelos_avanzados import texto_a_imagen

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "04_areas"
FIG.mkdir(parents=True, exist_ok=True)
SAL = SALIDA / "figuras" / "salidas"

mun = leer_gpkg(PROC / "municipios.gpkg")
var_mun = pd.read_csv(SALIDA / "datos" / "municipios_variables.csv", index_col="id_mun")
mun = mun.join(var_mun.drop(columns=[c for c in var_mun.columns if c in mun.columns]))
dep = leer_gpkg(PROC / "departamentos.gpkg")
geo_dep = dep.geometry.tolist()
ma = mun[mun.tiene_plantas.fillna(False).astype(bool)].copy().reset_index()
ma["x"], ma["y"] = proyectar_magna(ma["lon_c"], ma["lat_c"])
ma["tipo_regimen"] = np.where(ma["region_regimen"].str.startswith("Mm"), "Monomodal", "Bimodal")
geo_a = ma.geometry.tolist()
w = libpysal.weights.KNN.from_array(ma[["x", "y"]].values, k=4).symmetrize()
w.transform = "r"

def escala_coef(b):
    """Paleta divergente si hay coeficientes de ambos signos; secuencial si todos tienen el mismo signo."""
    if b.min() < 0 < b.max():
        lim = np.abs(b).max()
        return "RdBu_r", -lim, lim
    return ("Blues_r" if b.max() <= 0 else "Reds"), b.min(), b.max()

COV = {"nubosidad": "Nubosidad", "precip_anual": "Precipitación anual", "estacionalidad_precip": "Estacionalidad precip.", "rad_ideam": "Radiación IDEAM"}
Xs = ((ma[list(COV)] - ma[list(COV)].mean()) / ma[list(COV)].std()).rename(columns=COV)
offset = np.log(ma["n_meses"].values)
y_cnt = ma["n_bajo"].values
print(f"Municipios: {len(ma)} | plantas-mes: {ma.n_meses.sum():.0f} | meses de bajo rendimiento: {y_cnt.sum():.0f}")
print("\nFactor de inflación de varianza (VIF):")
Xs_c = sm.add_constant(Xs).rename(columns={"const": "Constante"})
print(pd.Series([variance_inflation_factor(Xs_c.values, j) for j in range(1, Xs_c.shape[1])], index=Xs.columns, name="VIF").round(2).to_string())
ma[["shapeName", "departamento", "n_plantas", "n_meses", "n_bajo", "tasa_bajo", "fp_medio"] + list(COV)].describe().round(3)

# %% [markdown]
# ## 1. Mapas de las variables respuesta

# %%
fig, axs = plt.subplots(1, 3, figsize=(17, 7))
for ax, col, cmap, tit in [(axs[0], "n_bajo", "OrRd", "Meses de bajo rendimiento (conteo)"),
                           (axs[1], "tasa_bajo", "OrRd", "Tasa de meses de bajo rendimiento"),
                           (axs[2], "fp_medio", "YlOrRd", "Factor de planta medio")]:
    dibujar_poligonos(ax, geo_dep, facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.4)
    pc = dibujar_poligonos(ax, geo_a, valores=ma[col], cmap=cmap, edgecolor="k", linewidth=0.3, zorder=3)
    ax.scatter(ma.lon_c, ma.lat_c, s=6, color="k", zorder=4)
    plt.colorbar(pc, ax=ax, shrink=0.6)
    formato_mapa(ax, tit, extension=(-78, -70.2, 1.8, 12.3))
plt.tight_layout(); guardar_figura(fig, FIG / "mapas_respuesta.png"); plt.show()

# %% [markdown]
# ## 2. Distribución de los conteos
# Antes de añadir covariables se compara qué distribución describe mejor el número de meses de bajo rendimiento, considerando la exposición (offset). Las frecuencias esperadas se promedian sobre los municipios: P(Y = k) = (1/n) Σᵢ f(k | μᵢ).

# %%
uno = pd.DataFrame({"Constante": np.ones(len(ma))})
y_s = pd.Series(y_cnt, name="n_bajo")   # con nombre, para que el summary lo muestre
np.random.seed(12345)
m_pois0 = sm.GLM(y_s, uno, family=sm.families.Poisson(), offset=offset).fit()
m_nb0 = sm.NegativeBinomial(y_s, uno, offset=offset).fit(disp=0, maxiter=500)
m_zip0 = sm.ZeroInflatedPoisson(y_s, uno, exog_infl=uno, offset=offset).fit(disp=0, maxiter=500)
m_zinb0 = sm.ZeroInflatedNegativeBinomialP(y_s, uno, exog_infl=uno, offset=offset, p=2).fit(disp=0, maxiter=1000)

kmax = 12
ks = np.arange(kmax + 1)
logistica = lambda v: 1 / (1 + np.exp(-v))
mu_p = np.exp(m_pois0.params["Constante"] + offset)
mu_nb = np.exp(m_nb0.params["Constante"] + offset)
r_nb = 1 / m_nb0.params["alpha"]
def media_pmf(f):
    P = np.array([f(k) for k in ks]).mean(axis=1)
    P[-1] += 1 - P.sum()          # cola superior en la última categoría
    return P
P_pois = media_pmf(lambda k: stats.poisson.pmf(k, mu_p))
P_nb = media_pmf(lambda k: stats.nbinom.pmf(k, r_nb, r_nb / (r_nb + mu_nb)))
pi_zip = logistica(m_zip0.params["inflate_Constante"])
mu_zip = np.exp(m_zip0.params["Constante"] + offset)
P_zip = media_pmf(lambda k: (pi_zip * (k == 0) + (1 - pi_zip) * stats.poisson.pmf(k, mu_zip)))
pi_zinb = logistica(m_zinb0.params["inflate_Constante"])
r_zinb = 1 / m_zinb0.params["alpha"]
mu_zinb = np.exp(m_zinb0.params["Constante"] + offset)
P_zinb = media_pmf(lambda k: (pi_zinb * (k == 0) + (1 - pi_zinb) * stats.nbinom.pmf(k, r_zinb, r_zinb / (r_zinb + mu_zinb))))
obs = np.array([(np.minimum(y_cnt, kmax) == k).mean() for k in ks])

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.bar(ks, obs, color="0.75", edgecolor="0.4", label="Observado")
for P, c, lab in [(P_pois, "#4c72b0", "Poisson"), (P_nb, "#c44e52", "Binomial negativa"), (P_zip, "#55a868", "Poisson cero-inflado"), (P_zinb, "#8172b3", "BN cero-inflada")]:
    ax.plot(ks, P, "o-", color=c, label=lab)
ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks[:-1]] + [f"≥{kmax}"])
ax.set_xlabel("Meses de bajo rendimiento por municipio"); ax.set_ylabel("Proporción de municipios")
ax.set_title("Ajuste de distribuciones de conteo (con offset de exposición)"); ax.legend(); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "distribucion_conteos.png"); plt.show()

tabla_dist = pd.DataFrame({
    "Modelo": ["Poisson", "Binomial negativa", "Poisson cero-inflado", "BN cero-inflada"],
    "Log-verosimilitud": [m.llf for m in (m_pois0, m_nb0, m_zip0, m_zinb0)],
    "AIC": [m.aic for m in (m_pois0, m_nb0, m_zip0, m_zinb0)],
    "Chi² (obs vs esp.)": [len(ma) * np.sum((obs - P) ** 2 / np.maximum(P, 1e-9)) for P in (P_pois, P_nb, P_zip, P_zinb)],
})
print(f"Media de conteos: {y_cnt.mean():.2f} | varianza: {y_cnt.var(ddof=1):.2f} | razón var/media: {y_cnt.var(ddof=1) / y_cnt.mean():.1f}")
print(f"Ceros observados: {(y_cnt == 0).sum()} ({100 * (y_cnt == 0).mean():.0f} %)")
tabla_dist.round(3)

# %% [markdown]
# ## 3. Modelos de conteo con covariables
# ### 3.1 Selección de variables (eliminación hacia atrás por AIC en la Binomial Negativa, `sm.NegativeBinomial`)

# %%
def bn(cols):
    Xb = sm.add_constant(Xs[cols], has_constant="add").rename(columns={"const": "Constante"}) if cols else uno
    return sm.NegativeBinomial(y_s, Xb, offset=offset).fit(disp=0, maxiter=500)

actuales = list(Xs.columns)
historial = []
while True:
    base = bn(actuales)
    historial.append({"Variables": ", ".join(actuales) or "(solo intercepto)", "AIC": base.aic})
    if not actuales:
        break
    aic_sin = {v: bn([c for c in actuales if c != v]).aic for v in actuales}
    peor = min(aic_sin, key=aic_sin.get)
    if aic_sin[peor] < base.aic:
        actuales.remove(peor)
    else:
        break
SEL = actuales
print(pd.DataFrame(historial).round(2).to_string(index=False))
print("\nVariables seleccionadas:", SEL if SEL else "ninguna")

# %% [markdown]
# ### 3.2 Comparación de modelos de conteo

# %%
Xc = Xs_c[["Constante"] + list(COV.values())]
modelos_cnt = {
    "Poisson": sm.GLM(y_s, Xc, family=sm.families.Poisson(), offset=offset).fit(),
    "Binomial negativa": sm.NegativeBinomial(y_s, Xc, offset=offset).fit(disp=0, maxiter=500),
    "Poisson cero-inflado": sm.ZeroInflatedPoisson(y_s, Xc, exog_infl=uno, offset=offset).fit(disp=0, maxiter=1000),
    "BN cero-inflada": sm.ZeroInflatedNegativeBinomialP(y_s, Xc, exog_infl=uno, offset=offset, p=2).fit(disp=0, maxiter=2000),
}
if SEL:
    modelos_cnt["BN (variables seleccionadas)"] = bn(SEL)

filas, resid_pearson, mu_cnt = [], {}, {}
for nom, m in modelos_cnt.items():
    mu = np.asarray(m.predict() if nom != "Poisson" else m.fittedvalues)
    a = float(m.params["alpha"]) if "alpha" in m.params.index else 0.0
    if nom == "Poisson cero-inflado" or nom == "BN cero-inflada":
        rp = (y_cnt - mu) / np.sqrt(np.maximum(mu + a * mu**2, 1e-9))
    else:
        rp = (y_cnt - mu) / np.sqrt(mu + a * mu**2)
    mi = esda.Moran(rp, w, permutations=999)
    k = len(m.params)
    met = metricas_conteo(y_cnt, mu, k - 1)
    filas.append({"Modelo": nom, "k": k, "Log-verosimilitud": m.llf, "AIC": m.aic, "BIC": m.bic, **met,
                  "Moran residuos": mi.I, "p Moran": mi.p_sim})
    resid_pearson[nom], mu_cnt[nom] = rp, mu
tabla_cnt = pd.DataFrame(filas)
tabla_cnt.round(3)

# %% [markdown]
# **Cuidado al leer el R² de los conteos.** El R² entre conteos observados y predichos es alto (≈ 0,7–0,8) sobre todo porque los municipios con más plantas-mes acumulan más meses de bajo rendimiento: lo explica el *offset* de exposición, no el clima. El pseudo R² de McFadden (mejora de la verosimilitud frente al modelo con solo intercepto y offset) mide lo que aportan las covariables, y es bajo.
#
# Salidas de `statsmodels`: el GLM de Poisson y el GLM binomial negativo con el α estimado por `sm.NegativeBinomial`.

# %%
alpha_bn = float(modelos_cnt["Binomial negativa"].params["alpha"])
glm_p = modelos_cnt["Poisson"]
glm_nb = sm.GLM(y_s, Xc, family=sm.families.NegativeBinomial(alpha=alpha_bn), offset=offset).fit()
print(glm_p.summary())
print()
print(glm_nb.summary())
print(f"\nalpha (sm.NegativeBinomial, NB2) = {alpha_bn:.4f}")
texto_a_imagen(str(glm_p.summary()), SAL / "04_glm_poisson.png")
texto_a_imagen(str(glm_nb.summary()), SAL / "04_glm_binomial_negativa.png")
print()
print(modelos_cnt["BN cero-inflada"].summary())
irr = pd.DataFrame({"Coeficiente": glm_nb.params, "Razón de tasas (IRR)": np.exp(glm_nb.params), "p-value": glm_nb.pvalues})
print("\nRazón de tasas: cambio multiplicativo en la tasa de meses de bajo rendimiento por cada desviación estándar de la covariable")
print(irr.round(3).to_string())

# %%
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
mejor_cnt = tabla_cnt.sort_values("AIC").Modelo.iloc[0]
for ax, nom in zip(axs[:2], ["Poisson", mejor_cnt]):
    mu = mu_cnt[nom]
    ax.scatter(mu, y_cnt, s=40, color="#4c72b0", edgecolor="k", linewidth=0.4)
    lim = [0, max(y_cnt.max(), mu.max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("Conteo predicho"); ax.set_ylabel("Conteo observado")
    ax.set_title(f"{nom}\nR² = {tabla_cnt.set_index('Modelo').loc[nom, 'R²']:.3f}"); ax.grid(True, ls="--", alpha=0.4)
mi_mejor = esda.Moran(resid_pearson[mejor_cnt], w, permutations=999)
grafica_moran_esda(axs[2], mi_mejor, titulo=f"Moran de los residuos ({mejor_cnt})", etiqueta="Residuo de Pearson")
plt.tight_layout(); guardar_figura(fig, FIG / "conteo_obs_pred.png"); plt.show()

# %% [markdown]
# ### 3.3 Binomial negativa en el mapa: observado, predicho y residuos
# Conteo observado de meses de bajo rendimiento, conteo predicho por la binomial negativa con offset log(plantas-mes) y residuo de Pearson por municipio.

# %%
mu_bn = mu_cnt[mejor_cnt]
rp_bn = resid_pearson[mejor_cnt]
vmax_c = max(y_cnt.max(), mu_bn.max())
lim_r = np.abs(rp_bn).max()
fig, axs = plt.subplots(1, 3, figsize=(17, 7.2))
for ax, val, cmap, vmin, vmax, tit, lab in [
        (axs[0], y_cnt, "viridis", 0, vmax_c, "Observado", "Meses de bajo rendimiento"),
        (axs[1], mu_bn, "viridis", 0, vmax_c, "Predicho por la binomial negativa", "Meses de bajo rendimiento"),
        (axs[2], rp_bn, "RdBu_r", -lim_r, lim_r, "Residuo de Pearson", "Residuo (0 = ajuste perfecto)")]:
    dibujar_poligonos(ax, geo_dep, facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.4)
    pc = dibujar_poligonos(ax, geo_a, valores=val, cmap=cmap, vmin=vmin, vmax=vmax, edgecolor="k", linewidth=0.3, zorder=3)
    cb = plt.colorbar(pc, ax=ax, shrink=0.6); cb.set_label(lab, fontsize=12); cb.ax.tick_params(labelsize=11)
    formato_mapa(ax, None, ejes=False, extension=(-78, -70.2, 1.8, 12.3))
    ax.set_title(tit, fontsize=14)
mi_bn = esda.Moran(rp_bn, w, permutations=999)
fig.suptitle(f"Binomial negativa con offset de exposición · Moran de los residuos I = {mi_bn.I:.3f} (p = {mi_bn.p_sim:.3f})", fontsize=15)
plt.tight_layout(); guardar_figura(fig, FIG / "mapa_bn_obs_pred.png"); plt.show()
r2_bn = tabla_cnt.set_index("Modelo").loc[mejor_cnt, "R²"]
print(f"Modelo: {mejor_cnt} | R² obs-pred = {r2_bn:.3f} | media de conteos {y_cnt.mean():.2f}, varianza {y_cnt.var(ddof=1):.2f}, razón {y_cnt.var(ddof=1) / y_cnt.mean():.1f}")
print(f"Moran de los residuos de Pearson (esda): I = {mi_bn.I:.3f}, p = {mi_bn.p_sim:.3f}")

# %% [markdown]
# ## 4. Regresión espacial del factor de planta medio (`spreg`)
# Primero se revisa si los residuos de un OLS tienen autocorrelación espacial. Después se comparan modelos que la incorporan en la variable respuesta (SAR), en el error (SEM) o en las covariables de los vecinos (SLX, SDM, SDEM).

# %%
y_fp = ma[["fp_medio"]].values
Xf = Xs[list(COV.values())]
nx = list(Xf.columns)
kw = dict(w=w, name_y="fp_medio", name_x=nx, name_w="KNN4 simétrica", name_ds="municipios")
modelos_fp = {
    "OLS": spreg.OLS(y_fp, Xf.values, **kw),
    "SLX": spreg.OLS(y_fp, Xf.values, slx_lags=1, **kw),
    "SAR": spreg.ML_Lag(y_fp, Xf.values, method="full", **kw),
    "SEM": spreg.ML_Error(y_fp, Xf.values, method="full", **kw),
    "SDM": spreg.ML_Lag(y_fp, Xf.values, slx_lags=1, method="full", **kw),
    "SDEM": spreg.ML_Error(y_fp, Xf.values, slx_lags=1, method="full", **kw),
}
filas = []
for nom, m in modelos_fp.items():
    resid = m.e_filtered if hasattr(m, "e_filtered") else m.u
    mi = esda.Moran(np.ravel(resid), w, permutations=999)
    r2 = getattr(m, "pr2", None)
    filas.append({"Modelo": nom, "k": m.k, "Log-verosimilitud": float(m.logll), "AIC": float(m.aic), "BIC": float(m.schwarz),
                  "R² / pseudo R²": float(m.r2 if r2 is None else r2),
                  "Parámetro espacial": float(np.ravel(m.rho)[0]) if hasattr(m, "rho") else (float(np.ravel(m.lam)[0]) if hasattr(m, "lam") else np.nan),
                  "Moran residuos": mi.I, "p Moran": mi.p_sim})
tabla_fp = pd.DataFrame(filas)
tabla_fp.round(4)

# %%
mejor_esp = tabla_fp[tabla_fp.Modelo.isin(["SAR", "SEM", "SDM", "SDEM"])].sort_values("AIC").Modelo.iloc[0]
for nom in ["OLS", mejor_esp]:
    print(modelos_fp[nom].summary)

# %%
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, nom in zip(axs[:2], ["OLS", mejor_esp]):
    m = modelos_fp[nom]
    ax.scatter(np.ravel(m.predy), y_fp, s=40, color="#dd8452", edgecolor="k", linewidth=0.4)
    lim = [y_fp.min() * 0.95, y_fp.max() * 1.03]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("FP predicho"); ax.set_ylabel("FP observado"); ax.set_title(f"Observado vs predicho — {nom}"); ax.grid(True, ls="--", alpha=0.4)
grafica_moran_esda(axs[2], esda.Moran(np.ravel(modelos_fp["OLS"].u), w, permutations=999), titulo="Moran de los residuos del OLS", etiqueta="Residuo")
plt.tight_layout(); guardar_figura(fig, FIG / "regresion_espacial_fp.png"); plt.show()

# %% [markdown]
# ## 5. OLS por regímenes de lluvia (`spreg.OLS_Regimes`)
# Responde la segunda parte de la pregunta de investigación: **¿cambia la relación entre el clima y el factor de planta entre regiones climáticas?** Se estima un OLS con coeficientes distintos para los municipios de régimen monomodal (una temporada de lluvias) y bimodal (dos temporadas), y la prueba de Chow contrasta si los coeficientes son iguales.

# %%
print(ma["tipo_regimen"].value_counts().to_string())
X_reg = Xs[["Nubosidad", "Precipitación anual", "Radiación IDEAM"]]
m_reg = spreg.OLS_Regimes(y_fp, X_reg.values, list(ma["tipo_regimen"]), w=w, name_y="fp_medio", name_x=list(X_reg.columns),
                          name_regimes="Régimen", name_w="KNN4 simétrica", name_ds="municipios")
print(m_reg.summary)
mi = esda.Moran(np.ravel(m_reg.u), w, permutations=999)
print(f"Moran de los residuos (esda): I = {mi.I:.3f}, p = {mi.p_sim:.3f}")

def tabla_regimenes(m):
    tab = pd.DataFrame({"término": m.name_x, "Coeficiente": np.ravel(m.betas), "Error est.": np.sqrt(np.diag(m.vm))})
    tab["Régimen"] = tab["término"].str.split("_").str[0]
    tab["Variable"] = tab["término"].str.split("_", n=1).str[1]
    return tab[~tab.Variable.isin(["CONSTANT", "Constante"])]

tab = tabla_regimenes(m_reg)
fig, ax = plt.subplots(figsize=(8, 4))
for k, (reg, c) in enumerate([("Bimodal", "#4c72b0"), ("Monomodal", "#dd8452")]):
    d = tab[tab["Régimen"] == reg]
    yy = np.arange(len(d)) + (k - 0.5) * 0.25
    ax.errorbar(d["Coeficiente"], yy, xerr=1.96 * d["Error est."], fmt="o", color=c, capsize=4, label=reg)
ax.set_yticks(range(len(d))); ax.set_yticklabels(d["Variable"])
ax.axvline(0, color="k", ls="--", lw=0.8)
ax.set_xlabel("Efecto sobre el factor de planta (por 1 desv. est.)"); ax.set_title("OLS por regímenes: coeficientes e IC 95 %")
ax.legend(); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "ols_regimenes.png"); plt.show()

# %% [markdown]
# ### 5.2 Regímenes en el ciclo estacional (plantas-mes)
# A escala anual el clima medio explica poco de las diferencias de factor de planta entre municipios. La relación sí aparece en el **ciclo estacional**: se modela el factor de planta relativo de cada mes (FP del mes / FP típico de la planta) con las anomalías de nubosidad, precipitación y radiación extraterrestre, con coeficientes distintos por régimen.

# %%
pm = pd.read_csv(SALIDA / "datos" / "plantas_mes.csv")
cov_m = {"nub_anom": "Anomalía de nubosidad", "pre_anom": "Anomalía de precipitación", "Ra_anom": "Anomalía de Ra"}
Xm = ((pm[list(cov_m)] - pm[list(cov_m)].mean()) / pm[list(cov_m)].std()).rename(columns=cov_m)
Xm_c = sm.add_constant(Xm).rename(columns={"const": "Constante"})
m_comun = sm.OLS(pm["fp_relativo"], Xm_c).fit()
print(m_comun.summary())
m_reg_m = spreg.OLS_Regimes(pm[["fp_relativo"]].values, Xm.values, list(pm["tipo_regimen"]), name_y="fp_relativo",
                            name_x=list(Xm.columns), name_regimes="Régimen", name_ds="plantas-mes")
print(m_reg_m.summary)

tab = tabla_regimenes(m_reg_m)
fig, ax = plt.subplots(figsize=(8, 3.6))
for k, (reg, c) in enumerate([("Bimodal", "#4c72b0"), ("Monomodal", "#dd8452")]):
    d = tab[tab["Régimen"] == reg]
    yy = np.arange(len(d)) + (k - 0.5) * 0.25
    ax.errorbar(d["Coeficiente"], yy, xerr=1.96 * d["Error est."], fmt="o", color=c, capsize=4, label=reg)
ax.set_yticks(range(len(d))); ax.set_yticklabels(d["Variable"])
ax.axvline(0, color="k", ls="--", lw=0.8)
ax.set_xlabel("Efecto sobre el FP relativo (por 1 desv. est.)"); ax.set_title("Ciclo estacional: coeficientes por régimen (IC 95 %)")
ax.legend(); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "ols_regimenes_estacional.png"); plt.show()

# %% [markdown]
# ## 6. Regresión geográficamente ponderada (GWR, `mgwr`)
# Con solo 49 municipios el GWR tiene muy pocos datos por vecindario, así que se ajusta con las **74 plantas** (factor de planta medio de cada planta frente a la nubosidad, la precipitación y la radiación en su ubicación). El ancho de banda adaptativo (número de vecinos con kernel bicuadrado) se elige minimizando el AICc.

# %%
pl = pd.read_csv(SALIDA / "datos" / "plantas.csv")
pl["x"], pl["y"] = proyectar_magna(pl["lon"], pl["lat"])
cov_p = {"nub_anual": "Nubosidad", "precip_anual": "Precipitación anual", "rad_ideam": "Radiación IDEAM"}
Xp = ((pl[list(cov_p)] - pl[list(cov_p)].mean()) / pl[list(cov_p)].std()).rename(columns=cov_p)
coords_km = pl[["x", "y"]].values / 1000
yp = pl[["fp_medio"]].values
ols_p = sm.OLS(pl["fp_medio"], sm.add_constant(Xp).rename(columns={"const": "Constante"})).fit()
print(ols_p.summary())
sel_p = Sel_BW(coords_km, yp, Xp.values, kernel="bisquare", fixed=False)
bw_p = sel_p.search(criterion="AICc")
g = GWR(coords_km, yp, Xp.values, bw_p, kernel="bisquare", fixed=False, name_x=list(Xp.columns)).fit()
g.summary()
w_pl = libpysal.weights.KNN.from_array(pl[["x", "y"]].values, k=5); w_pl.transform = "r"
mi_ols = esda.Moran(ols_p.resid.values, w_pl, permutations=999); mi_gwr = esda.Moran(np.ravel(g.resid_response), w_pl, permutations=999)
n_ = len(pl); v_ = len(ols_p.params)
aicc_ols = ols_p.aic + 2 * v_ * (v_ + 1) / (n_ - v_ - 1)
t_crit_p = float(np.ravel(g.critical_tval())[0])
betas_p = pd.DataFrame(g.params[:, 1:], columns=list(Xp.columns))
t_p = pd.DataFrame(g.tvalues[:, 1:], columns=list(Xp.columns))
print(f"\nGWR: ancho de banda = {bw_p:.0f} vecinos | tr(S) = {g.tr_S:.1f} | R² = {g.R2:.3f} | R² ajustado = {g.adj_R2:.3f} | AICc = {g.aicc:.2f}")
print(f"OLS: R² = {ols_p.rsquared:.3f} | AICc = {aicc_ols:.2f}")
print(f"Moran de los residuos: OLS I = {mi_ols.I:.3f} (p = {mi_ols.p_sim:.3f}) | GWR I = {mi_gwr.I:.3f} (p = {mi_gwr.p_sim:.3f})")
print(f"Valor t crítico corregido por pruebas múltiples: {t_crit_p:.2f}")
print("\nResumen de los coeficientes locales:")
print(betas_p.describe().round(4).to_string())

# %%
fig, ax = plt.subplots(figsize=(7, 3.5))
hist = pd.DataFrame([(float(np.ravel(b_)[0]), float(np.ravel(s_)[0])) for b_, s_ in sel_p.sel_hist], columns=["bw", "AICc"]).sort_values("bw")
ax.plot(hist.bw, hist.AICc, "o-", color="#4c72b0", ms=3)
ax.axvline(bw_p, color="#c44e52", ls="--", label=f"Óptimo: {bw_p:.0f} vecinos")
ax.set_xlabel("Ancho de banda (número de vecinos)"); ax.set_ylabel("AICc"); ax.set_title("Selección del ancho de banda del GWR (sección dorada de mgwr)"); ax.legend(); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); plt.show()

fig, axs = plt.subplots(1, 4, figsize=(20, 7))
for ax, col in zip(axs[:3], list(cov_p.values())):
    bet = betas_p[col].values
    sig = np.abs(t_p[col].values) > t_crit_p
    cm_, v0, v1 = escala_coef(bet)
    dibujar_poligonos(ax, geo_dep, facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.4)
    sc = ax.scatter(pl.lon, pl.lat, c=bet, cmap=cm_, vmin=v0, vmax=v1, s=np.where(sig, 70, 30),
                    edgecolor=np.where(sig, "k", "0.6"), linewidth=np.where(sig, 1.0, 0.3), zorder=3)
    plt.colorbar(sc, ax=ax, shrink=0.6, label="Coeficiente local")
    formato_mapa(ax, f"GWR: efecto local de {col.lower()}\n(borde negro: significativo)", extension=(-78, -70.2, 1.8, 12.3))
ax = axs[3]
dibujar_poligonos(ax, geo_dep, facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.4)
sc = ax.scatter(pl.lon, pl.lat, c=g.localR2.ravel(), cmap="viridis", s=45, edgecolor="k", linewidth=0.3, zorder=3)
plt.colorbar(sc, ax=ax, shrink=0.6, label="R² local")
formato_mapa(ax, "GWR: R² local", extension=(-78, -70.2, 1.8, 12.3))
plt.tight_layout(); guardar_figura(fig, FIG / "gwr_coeficientes.png"); plt.show()

# %% [markdown]
# El ancho de banda óptimo es prácticamente todo el conjunto de plantas, así que el GWR se reduce al OLS global: **la relación entre el clima medio anual y el factor de planta medio no cambia de forma apreciable en el espacio** (y el AICc del OLS es menor).
#
# ### 6.2 GWR del ciclo estacional
# Se repite el GWR con las 1 929 plantas-mes: factor de planta relativo frente a las anomalías de nubosidad, precipitación y Ra. Así cada planta tiene su propia **sensibilidad estacional a la nubosidad**. El ancho de banda se cuenta en observaciones (plantas-mes) y se busca entre 150 y 1 929.

# %%
pm["x"], pm["y"] = proyectar_magna(pm["lon"], pm["lat"])
coords_m = pm[["x", "y"]].values / 1000
ym = pm[["fp_relativo"]].values
sel_m = Sel_BW(coords_m, ym, Xm.values, kernel="bisquare", fixed=False)
bw_m = sel_m.search(criterion="AICc", bw_min=150, bw_max=len(pm) - 1)
g2 = GWR(coords_m, ym, Xm.values, bw_m, kernel="bisquare", fixed=False, name_x=list(Xm.columns)).fit()
k_c = len(m_comun.params)
aicc_ols_m = m_comun.aic + 2 * k_c * (k_c + 1) / (len(pm) - k_c - 1)
t_crit_m = float(np.ravel(g2.critical_tval())[0])
print(f"GWR estacional: ancho de banda = {bw_m:.0f} plantas-mes | tr(S) = {g2.tr_S:.1f} | R² = {g2.R2:.3f} | R² aj. = {g2.adj_R2:.3f} | AICc = {g2.aicc:.1f}")
print(f"OLS común:      R² = {m_comun.rsquared:.3f} | AICc = {aicc_ols_m:.1f}")
betas_m = pd.DataFrame(g2.params[:, 1:], columns=list(cov_m.values()))
tvals_m = pd.DataFrame(g2.tvalues[:, 1:], columns=list(cov_m.values())).add_prefix("t_")
loc = pd.concat([pm[["codigo_xm", "lon", "lat", "tipo_regimen"]], betas_m, tvals_m, pd.Series(g2.localR2.ravel(), name="R2_local")], axis=1)
por_planta = loc.groupby("codigo_xm").first()
print("\nCoeficientes locales por planta:")
print(por_planta[list(cov_m.values()) + ["R2_local"]].describe().round(4).to_string())
print("\nMedia por régimen:")
print(por_planta.groupby("tipo_regimen")[list(cov_m.values()) + ["R2_local"]].mean().round(4).to_string())

fig, axs = plt.subplots(1, 3, figsize=(17, 7))
for j, (ax, col) in enumerate(zip(axs[:2], ["Anomalía de nubosidad", "Anomalía de precipitación"])):
    bet = por_planta[col].values
    sig = np.abs(por_planta["t_" + col].values) > t_crit_m
    cm_, v0, v1 = escala_coef(bet)
    dibujar_poligonos(ax, geo_dep, facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.4)
    sc = ax.scatter(por_planta.lon, por_planta.lat, c=bet, cmap=cm_, vmin=v0, vmax=v1, s=np.where(sig, 70, 30),
                    edgecolor=np.where(sig, "k", "0.6"), linewidth=np.where(sig, 1.0, 0.3), zorder=3)
    plt.colorbar(sc, ax=ax, shrink=0.6, label="Coeficiente local (por 1 desv. est.)")
    formato_mapa(ax, f"GWR estacional: {col.lower()}\n(borde negro: significativo)", extension=(-78, -70.2, 1.8, 12.3))
ax = axs[2]
dibujar_poligonos(ax, geo_dep, facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.4)
sc = ax.scatter(por_planta.lon, por_planta.lat, c=por_planta["R2_local"], cmap="viridis", s=45, edgecolor="k", linewidth=0.3, zorder=3)
plt.colorbar(sc, ax=ax, shrink=0.6, label="R² local")
formato_mapa(ax, "GWR estacional: R² local", extension=(-78, -70.2, 1.8, 12.3))
plt.tight_layout(); guardar_figura(fig, FIG / "gwr_estacional.png"); plt.show()

# %%
por_planta.to_csv(SALIDA / "datos" / "gwr_estacional_plantas.csv")
tabla_cnt.to_csv(SALIDA / "datos" / "modelos_conteo_municipios.csv", index=False)
tabla_fp.to_csv(SALIDA / "datos" / "modelos_espaciales_fp_municipios.csv", index=False)
pd.concat([pl[["codigo_xm", "nombre"]], betas_p.add_prefix("b_"), t_p.add_prefix("t_"),
           pd.Series(g.localR2.ravel(), name="R2_local")], axis=1).to_csv(SALIDA / "datos" / "gwr_plantas.csv", index=False)
print("Resultados guardados.")
