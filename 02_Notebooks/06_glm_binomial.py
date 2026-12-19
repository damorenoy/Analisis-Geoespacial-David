# %% [markdown]
# # 06 · Modelo lineal generalizado (GLM) para los meses de bajo rendimiento
#
# Capítulo de GLM del libro: GLM binomial con enlace logit como línea base.
#
# **Unidad:** planta-mes (1 929 observaciones de 74 plantas). **Respuesta:** mes de bajo rendimiento (1) o normal (0).
#
# $$\ln\left(\frac{p_i}{1-p_i}\right) = \beta_0 + \sum_k \beta_k X_{ik}$$
#
# **Covariables** (estandarizadas):
#
# | Variable | Qué representa |
# |---|---|
# | `nub_anom` | nubosidad del mes − nubosidad media anual de la planta (pp) |
# | `pre_anom` | precipitación del mes − precipitación mensual media de la planta (mm) |
# | `Ra_anom` | radiación extraterrestre del mes − su media anual en esa latitud (ciclo astronómico) |
# | `nub_anual` | nubosidad media anual en la planta (%) |
# | `precip_anual` | precipitación anual en la planta (mm) |
# | `rad_ideam` | radiación global media multianual del IDEAM (kWh/m²/día) |
#
# Como complemento se ajusta un GLM gaussiano del **factor de planta relativo** (continuo), que responde directamente *cuánto* de la variación estacional explican la nubosidad y la lluvia.

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (roc_curve, roc_auc_score, confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score, mean_squared_error, mean_absolute_error, r2_score, brier_score_loss)

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import libpysal
import esda

from herramientas_espaciales import *
from modelos_avanzados import texto_a_imagen

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "06_glm"
FIG.mkdir(parents=True, exist_ok=True)
SAL = SALIDA / "figuras" / "salidas"   # capturas de las salidas de texto, para las diapositivas

pm = pd.read_csv(SALIDA / "datos" / "plantas_mes.csv")
VARS = {"nub_anom": "Anomalía de nubosidad", "pre_anom": "Anomalía de precipitación", "Ra_anom": "Anomalía de Ra",
        "nub_anual": "Nubosidad anual", "precip_anual": "Precipitación anual", "rad_ideam": "Radiación IDEAM"}
media, desv = pm[list(VARS)].mean(), pm[list(VARS)].std()
X = ((pm[list(VARS)] - media) / desv).rename(columns=VARS)
y = pm["bajo_rend"].values
print(f"Observaciones: {len(pm)} | meses de bajo rendimiento: {y.sum()} ({100 * y.mean():.1f} %)")
Xc = sm.add_constant(X).rename(columns={"const": "Constante"})
vif_tabla = pd.Series([variance_inflation_factor(Xc.values, j) for j in range(1, Xc.shape[1])], index=X.columns, name="VIF")
print("\nVIF:"); print(vif_tabla.round(2).to_string())
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(pm[list(VARS) + ["fp_relativo", "bajo_rend"]].rename(columns={**VARS, "fp_relativo": "FP relativo", "bajo_rend": "Bajo rendimiento"}).corr(),
            annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": 0.7})
ax.set_title("Correlaciones entre variables"); plt.tight_layout(); guardar_figura(fig, FIG / "correlaciones.png"); plt.show()

# %% [markdown]
# ## 1. GLM Binomial (logit)

# %%
modelo = sm.Logit(pm["bajo_rend"], Xc).fit(disp=0)
print(modelo.summary())
texto_a_imagen(str(modelo.summary()), SAL / "06_glm_logit.png")
prob = modelo.predict(Xc).values

# %% [markdown]
# ### 1.1 Curva ROC y umbral de clasificación
# Con solo 9,5 % de meses de bajo rendimiento, el umbral de 0,5 casi nunca clasifica un mes como bajo. Se usa además el umbral que maximiza el índice de Youden (sensibilidad + especificidad − 1).

# %%
fpr, tpr, umb = roc_curve(y, prob)
auc = roc_auc_score(y, prob)
k_y = np.argmax(tpr - fpr)
u_youden = umb[k_y]
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, color="#4c72b0", lw=2, label=f"GLM Binomial (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.scatter(fpr[k_y], tpr[k_y], color="#c44e52", zorder=5, label=f"Umbral de Youden = {u_youden:.3f}")
ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Tasa de verdaderos positivos"); ax.set_title("Curva ROC")
ax.legend(); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "roc_glm.png"); plt.show()

# %%
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, u, tit in [(axs[0], 0.5, "Umbral 0,5"), (axs[1], u_youden, f"Umbral de Youden ({u_youden:.3f})")]:
    cm = confusion_matrix(y, (prob >= u).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred. normal", "Pred. bajo"], yticklabels=["Obs. normal", "Obs. bajo"])
    ax.set_title(f"Matriz de confusión — {tit}")
plt.tight_layout(); guardar_figura(fig, FIG / "confusion_glm.png"); plt.show()

# %% [markdown]
# ### 1.2 Métricas de ajuste

# %%
def metricas_clasificacion(y, p, u, k):
    pred = (p >= u).astype(int)
    n = len(y)
    r2 = r2_score(y, p)
    return {"RMSE": np.sqrt(mean_squared_error(y, p)), "MAE": mean_absolute_error(y, p), "R²": r2,
            "R² ajustado": 1 - (1 - r2) * (n - 1) / (n - k - 1), "AUC": roc_auc_score(y, p), "Brier": brier_score_loss(y, p),
            "Exactitud": accuracy_score(y, pred), "Precisión": precision_score(y, pred, zero_division=0),
            "Sensibilidad (recall)": recall_score(y, pred), "F1": f1_score(y, pred)}

met_glm = metricas_clasificacion(y, prob, u_youden, X.shape[1])
met_glm.update({"Log-verosimilitud": modelo.llf, "AIC": modelo.aic, "BIC": modelo.bic,
                "Pseudo R² McFadden": modelo.prsquared})
from sklearn.metrics import classification_report
reporte = classification_report(y, (prob >= u_youden).astype(int), target_names=["Normal (0)", "Bajo rendimiento (1)"], digits=3)
print(reporte)
texto_a_imagen("classification_report (umbral de Youden = %.3f)\n\n" % u_youden + reporte, SAL / "06_glm_classification_report.png")
pd.Series(met_glm, name="GLM Binomial").round(4).to_frame()

# %% [markdown]
# ### 1.3 Razones de probabilidades (odds ratios)
# Cambio multiplicativo en la probabilidad relativa (odds) de un mes de bajo rendimiento por cada desviación estándar de la covariable.

# %%
ic = modelo.conf_int()
tabla_coef = pd.DataFrame({"Coeficiente": modelo.params, "Error est.": modelo.bse, "z": modelo.tvalues,
                           "p-value": modelo.pvalues, "IC 2.5%": ic[0], "IC 97.5%": ic[1]})
or_df = tabla_coef.iloc[1:].copy()
or_df["OR"] = np.exp(or_df["Coeficiente"])
or_df["OR 2.5%"] = np.exp(or_df["IC 2.5%"]); or_df["OR 97.5%"] = np.exp(or_df["IC 97.5%"])
or_df["Desv. est. de la variable"] = desv.values
or_df = or_df.sort_values("OR")
fig, ax = plt.subplots(figsize=(8, 4.5))
cols = np.where(or_df["p-value"] < 0.05, "#c44e52", "0.6")
ax.barh(or_df.index, or_df["OR"] - 1, left=1, color=cols, alpha=0.85)
ax.errorbar(or_df["OR"], np.arange(len(or_df)), xerr=[or_df["OR"] - or_df["OR 2.5%"], or_df["OR 97.5%"] - or_df["OR"]], fmt="none", color="k", capsize=3)
ax.axvline(1, color="k", ls="--", label="OR = 1 (sin efecto)")
ax.set_xlabel("Odds ratio (por 1 desv. est.)"); ax.set_title("Odds ratios del GLM Binomial (rojo: p < 0,05)"); ax.legend(); ax.grid(True, axis="x", ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "odds_ratios.png"); plt.show()
or_df[["Coeficiente", "OR", "OR 2.5%", "OR 97.5%", "p-value", "Desv. est. de la variable"]].round(3)

# %% [markdown]
# ### 1.4 Residuos frente a cada covariable

# %%
resid = y - prob
fig, axs = plt.subplots(2, 3, figsize=(15, 8))
for ax, (c, nom) in zip(axs.ravel(), VARS.items()):
    ax.scatter(pm.loc[y == 0, c], resid[y == 0], s=10, color="#4c72b0", alpha=0.4, label="Mes normal")
    ax.scatter(pm.loc[y == 1, c], resid[y == 1], s=14, color="#c44e52", alpha=0.7, label="Mes de bajo rendimiento")
    ax.axhline(0, color="k", ls="--"); ax.set_xlabel(nom); ax.set_ylabel("Residuo (y − p)"); ax.grid(True, ls="--", alpha=0.35)
axs[0, 0].legend(fontsize=8)
plt.tight_layout(); guardar_figura(fig, FIG / "residuos_glm.png"); plt.show()

# %% [markdown]
# ### 1.5 ¿Quedó estructura espacial en los residuos?
# Se promedian los residuos de cada planta y se calcula el Moran con KNN k = 5.

# %%
res_pl = pm.assign(res=resid).groupby("codigo_xm").agg(res=("res", "mean"), lon=("lon", "first"), lat=("lat", "first"), n=("res", "size")).reset_index()
res_pl["x"], res_pl["y"] = proyectar_magna(res_pl["lon"], res_pl["lat"])
w5 = libpysal.weights.KNN.from_array(res_pl[["x", "y"]].values, k=5); w5.transform = "r"
np.random.seed(12345)
mi = esda.Moran(res_pl["res"].values, w5, permutations=999)
print(f"Moran de los residuos medios: I = {mi.I:.4f}, E[I] = {mi.EI:.4f}, z = {mi.z_sim:.3f}, p (999 permutaciones) = {mi.p_sim:.3f}")
dep = leer_gpkg(RAIZ / "datos" / "procesados" / "departamentos.gpkg")
fig, axs = plt.subplots(1, 2, figsize=(13, 6))
dibujar_poligonos(axs[0], dep.geometry.tolist(), facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.4)
lim = np.abs(res_pl.res).max()
sc = axs[0].scatter(res_pl.lon, res_pl.lat, c=res_pl.res, cmap="RdBu_r", vmin=-lim, vmax=lim, s=20 + res_pl.n, edgecolor="k", linewidth=0.4, zorder=3)
plt.colorbar(sc, ax=axs[0], shrink=0.6, label="Residuo medio (observado − predicho)")
formato_mapa(axs[0], "Residuo medio del GLM por planta", extension=(-78, -70.2, 1.8, 12.3))
grafica_moran_esda(axs[1], mi, titulo=f"Moran de los residuos medios\nI = {mi.I:.3f}, p = {mi.p_sim:.3f}", etiqueta="Residuo medio")
plt.tight_layout(); guardar_figura(fig, FIG / "residuos_espaciales_glm.png"); plt.show()

# %% [markdown]
# ## 2. GLM gaussiano del factor de planta relativo
# ¿Cuánto de la variación mes a mes del factor de planta (respecto a lo normal de cada planta) explican el clima y el ciclo astronómico? La contribución de cada variable se mide como la caída del R² al quitarla del modelo.

# %%
y_fp = pm["fp_relativo"]
m_fp = sm.GLM(y_fp, Xc, family=sm.families.Gaussian()).fit()
print(m_fp.summary())
ols_fp = sm.OLS(y_fp, Xc).fit()
texto_a_imagen(str(ols_fp.summary()), SAL / "06_glm_ols_fp_relativo.png")
r2_total = ols_fp.rsquared
r2_sin = lambda cols: sm.OLS(y_fp, Xc.drop(columns=cols)).fit().rsquared
contrib = {}
for v in X.columns:
    contrib[v] = r2_total - r2_sin([v])
grupos = {"Nubosidad (anomalía + media)": ["Anomalía de nubosidad", "Nubosidad anual"],
          "Precipitación (anomalía + media)": ["Anomalía de precipitación", "Precipitación anual"],
          "Nubosidad y precipitación juntas": ["Anomalía de nubosidad", "Nubosidad anual", "Anomalía de precipitación", "Precipitación anual"]}
for g, vs in grupos.items():
    contrib[g] = r2_total - r2_sin(vs)
contrib_df = pd.Series(contrib, name="Caída del R² al quitarla").to_frame()
contrib_df["% del R² total"] = 100 * contrib_df.iloc[:, 0] / r2_total
print(f"R² total = {r2_total:.3f}")
contrib_df.round(4)

# %%
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
ax = axs[0]
ax.scatter(m_fp.fittedvalues.values, pm["fp_relativo"], s=8, alpha=0.4, color="#4c72b0")
lim = [0.4, 1.5]; ax.plot(lim, lim, "k--", lw=1)
ax.set_xlabel("FP relativo predicho"); ax.set_ylabel("FP relativo observado"); ax.set_title(f"GLM gaussiano (R² = {r2_total:.3f})"); ax.grid(True, ls="--", alpha=0.4)
ax = axs[1]
ciclo = pm.assign(pred=m_fp.fittedvalues.values).groupby(["tipo_regimen", "mes_num"])[["fp_relativo", "pred"]].mean().reset_index()
for reg, c in [("Bimodal", "#4c72b0"), ("Monomodal", "#dd8452")]:
    d = ciclo[ciclo.tipo_regimen == reg]
    ax.plot(d.mes_num, d.fp_relativo, "o-", color=c, label=f"{reg} observado")
    ax.plot(d.mes_num, d.pred, "s--", color=c, alpha=0.7, label=f"{reg} predicho")
ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("EFMAMJJASOND")); ax.set_ylabel("FP relativo medio")
ax.set_title("Ciclo anual observado y predicho"); ax.legend(fontsize=8); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "glm_gaussiano_fp_relativo.png"); plt.show()

# %%
pm.assign(prob_glm=prob, res_glm=resid, fp_rel_pred_glm=m_fp.fittedvalues.values)[["codigo_xm", "mes", "bajo_rend", "prob_glm", "res_glm", "fp_relativo", "fp_rel_pred_glm"]].to_csv(
    SALIDA / "datos" / "glm_predicciones.csv", index=False)
tabla_coef.to_csv(SALIDA / "datos" / "glm_binomial_coeficientes.csv")
pd.Series(met_glm).to_csv(SALIDA / "datos" / "glm_binomial_metricas.csv", header=["valor"])
print("Resultados del GLM guardados.")
