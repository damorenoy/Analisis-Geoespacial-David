# %% [markdown]
# # 11 · Regresión espacial: OLS, SLX, SAR, SEM, SDM, SDEM, SAC y GNS
#
# Capítulos «Regresión espacial» (`09_SpatialRegression`) y «SAR» (`10_SAR`) del libro.
#
# Unidad de análisis: las **74 plantas** (no los municipios, que ya se modelaron en el cuaderno 04). Respuesta: **factor de planta medio** de cada planta. Explicativas: nubosidad media anual, precipitación anual y zona de radiación IDEAM. Matriz de pesos: **KNN 5** estandarizada por filas.
#
# Flujo del libro:
# 1. OLS con `statsmodels` y con `spreg` (diagnósticos de multicolinealidad, normalidad, heterocedasticidad y **dependencia espacial**: Moran de residuos y pruebas de multiplicadores de Lagrange).
# 2. Árbol de decisión de Anselin con las pruebas LM para escoger entre rezago (SAR) y error (SEM).
# 3. Familia de modelos de `spreg`: SLX, SAR, SEM, SDM y SDEM por máxima verosimilitud, y SAC y GNS por GMM (`GM_Combo`, que es como los estima spreg).
# 4. **Impactos directos, indirectos y totales** (LeSage y Pace) del SAR y del SDM.
# 5. Tabla comparativa (log-verosimilitud, AIC, pseudo R², Moran de residuos) y pruebas de razón de verosimilitud.
# 6. OLS por regímenes (bimodal / monomodal) con prueba de Chow.
#
# Librerías: `statsmodels`, `libpysal`, `esda` y `spreg`. Las salidas son los `summary` de cada librería.

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

import statsmodels.api as sm
import libpysal
import esda
import spreg

from herramientas_espaciales import *
from modelos_avanzados import texto_a_imagen

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "11_regresion_espacial"
SAL = SALIDA / "figuras" / "salidas"
FIG.mkdir(parents=True, exist_ok=True); SAL.mkdir(parents=True, exist_ok=True)

dep = leer_gpkg(PROC / "departamentos.gpkg")
pl = pd.read_csv(SALIDA / "datos" / "plantas.csv")
pl["x"], pl["y"] = proyectar_magna(pl["lon"], pl["lat"])
pl["precip_m"] = pl["precip_anual"] / 1000
y = pl["fp_medio"].values
X = pl[["nub_anual", "precip_m", "rad_ideam"]].rename(columns={"nub_anual": "Nubosidad", "precip_m": "Precip_m", "rad_ideam": "Radiacion"})
w = libpysal.weights.KNN.from_array(pl[["x", "y"]].values, k=5)
w.transform = "r"
print(f"Plantas: {len(pl)} | W = KNN 5, {w.n} observaciones, {w.mean_neighbors:.0f} vecinos cada una")
print(pd.concat([pl[["fp_medio"]].rename(columns={"fp_medio": "FP medio"}), X], axis=1).describe().round(3).to_string())

# %% [markdown]
# ## 1. OLS (`statsmodels.api.OLS(y, sm.add_constant(X)).fit().summary()`)

# %%
X_c = sm.add_constant(X).rename(columns={"const": "Constante"})
ols_sm = sm.OLS(pd.Series(y, name="FP_medio"), X_c).fit()
print(ols_sm.summary())
_ = texto_a_imagen(str(ols_sm.summary()), SAL / "11_ols_statsmodels.png")

# %% [markdown]
# ## 2. OLS con diagnósticos espaciales (`spreg.OLS(y, X, w=w, spat_diag=True, moran=True)`)

# %%
yv, Xv, nx = y.reshape(-1, 1), X.values, list(X.columns)
kw = dict(w=w, name_y="FP_medio", name_x=nx, name_w="KNN5", name_ds="plantas")
ols = spreg.OLS(yv, Xv, spat_diag=True, moran=True, **kw)
print(ols.summary)
_ = texto_a_imagen(ols.summary, SAL / "11_ols_spreg.png")
# Versión para la diapositiva: el mismo OLS sin las pruebas LM, con el Moran de los residuos de esda
ols_sin = spreg.OLS(yv, Xv, spat_diag=False, **kw)
np.random.seed(12345)
mi = esda.Moran(np.ravel(ols.u), w, permutations=999)
linea_moran = (f"\nMoran's I de los residuos (esda.Moran, W = KNN5, 999 permutaciones)\n"
               f"I = {mi.I:.4f}   E[I] = {mi.EI:.4f}   z = {mi.z_norm:.3f}   p (normal) = {mi.p_norm:.4f}   p (permutaciones) = {mi.p_sim:.4f}")
print(linea_moran)
_ = texto_a_imagen(ols_sin.summary + linea_moran, SAL / "11_ols_spreg_sin_lm.png")

# %% [markdown]
# ### Árbol de decisión de Anselin
# Si ni LM-lag ni LM-error son significativos se queda el OLS; si solo uno lo es, se escoge ese; si ambos, se comparan las versiones robustas.

# %%
lm = pd.DataFrame({"Estadístico": [ols.lm_lag[0], ols.lm_error[0], ols.rlm_lag[0], ols.rlm_error[0]],
                   "p-value": [ols.lm_lag[1], ols.lm_error[1], ols.rlm_lag[1], ols.rlm_error[1]]},
                  index=["Lagrange Multiplier (lag)", "Lagrange Multiplier (error)", "Robust LM (lag)", "Robust LM (error)"])
p_lag, p_err = lm.loc["Lagrange Multiplier (lag)", "p-value"], lm.loc["Lagrange Multiplier (error)", "p-value"]
p_rlag, p_rerr = lm.loc["Robust LM (lag)", "p-value"], lm.loc["Robust LM (error)", "p-value"]
if p_lag > 0.05 and p_err > 0.05:
    decision = "Ninguna prueba LM es significativa al 5 %: el OLS es suficiente."
elif p_lag <= 0.05 and p_err > 0.05:
    decision = "Solo LM-lag es significativa: modelo de rezago espacial (SAR)."
elif p_err <= 0.05 and p_lag > 0.05:
    decision = "Solo LM-error es significativa: modelo de error espacial (SEM)."
else:
    decision = "Ambas significativas: " + ("SAR (robusta lag menor)" if p_rlag < p_rerr else "SEM (robusta error menor)")
print(lm.round(4).to_string())
print("\nDecisión:", decision)

# %% [markdown]
# ### Residuos del OLS: mapa, diagrama de Moran y Moran local (`esda.Moran_Local`)

# %%
res_ols = np.ravel(ols.u)
lisa = esda.Moran_Local(res_ols, w, permutations=999, seed=12345)
etiquetas = {1: "Alto-Alto", 2: "Bajo-Alto", 3: "Bajo-Bajo", 4: "Alto-Bajo"}
cluster = pd.Series([etiquetas[q] if p < 0.05 else "No significativo" for q, p in zip(lisa.q, lisa.p_sim)])
fig, axs = plt.subplots(1, 3, figsize=(18, 6))
dibujar_poligonos(axs[0], dep.geometry.tolist(), facecolor="#f4f4f4", edgecolor="0.6", linewidth=0.3)
lim = np.abs(res_ols).max()
sc = axs[0].scatter(pl["lon"], pl["lat"], c=res_ols, cmap="RdBu_r", vmin=-lim, vmax=lim, s=45, edgecolor="k", linewidth=0.4, zorder=4)
plt.colorbar(sc, ax=axs[0], shrink=0.6, label="Residuo OLS (FP)")
formato_mapa(axs[0], "Residuos del OLS", extension=(-78, -71, 1, 12.5))
grafica_moran_esda(axs[1], mi, titulo=f"Moran de los residuos: I = {mi.I:.3f} (p = {mi.p_sim:.3f})", etiqueta="Residuo OLS")
dibujar_poligonos(axs[2], dep.geometry.tolist(), facecolor="#f4f4f4", edgecolor="0.6", linewidth=0.3)
axs[2].scatter(pl["lon"], pl["lat"], c=[COLORES_LISA[c] for c in cluster], s=45, edgecolor="k", linewidth=0.4, zorder=4)
from matplotlib.patches import Patch
cnt = cluster.value_counts().to_dict()
axs[2].legend(handles=[Patch(facecolor=v, label=f"{k} ({cnt.get(k, 0)})") for k, v in COLORES_LISA.items()], fontsize=8, loc="lower left")
formato_mapa(axs[2], "LISA de los residuos del OLS", extension=(-78, -71, 1, 12.5))
plt.tight_layout(); guardar_figura(fig, FIG / "residuos_ols.png"); plt.show()

# %% [markdown]
# ## 3. Familia de modelos espaciales (`spreg`)
# * **SLX**: y = Xβ + WXθ + ε (efectos de contagio de las explicativas, sin parámetro autorregresivo).
# * **SAR / ML_Lag**: y = ρWy + Xβ + ε.
# * **SEM / ML_Error**: y = Xβ + u, u = λWu + ε.
# * **SDM**: SAR + WX. **SDEM**: SEM + WX (argumento `slx_lags=1`).
# * **SAC (SARAR)**: ρWy y λWu a la vez. **GNS (Manski)**: SAC + WX. spreg los estima por GMM con `GM_Combo`.

# %%
modelos = {
    "SLX": spreg.OLS(yv, Xv, slx_lags=1, **kw),
    "SAR": spreg.ML_Lag(yv, Xv, method="full", **kw),
    "SEM": spreg.ML_Error(yv, Xv, method="full", **kw),
    "SDM": spreg.ML_Lag(yv, Xv, slx_lags=1, method="full", **kw),
    "SDEM": spreg.ML_Error(yv, Xv, slx_lags=1, method="full", **kw),
    "SAC": spreg.GM_Combo(yv, Xv, **kw),
    "GNS": spreg.GM_Combo(yv, Xv, slx_lags=1, **kw),
}
for nom, m in modelos.items():
    print(m.summary)
    texto_a_imagen(m.summary, SAL / f"11_{nom.lower()}.png")

# %% [markdown]
# ## 4. Impactos directos, indirectos y totales
# En un SAR el coeficiente β no es el efecto marginal: un cambio en la nubosidad de una planta afecta su propio FP (efecto directo) y, a través de ρ, el de sus vecinas (efecto indirecto o de derrame). spreg los calcula en el `summary` del ML_Lag (arriba). Para su incertidumbre se toman 1 000 simulaciones de los coeficientes de spreg con su matriz de covarianza (como `spatialreg::impacts(..., R = 1000)`).

# %%
W_d = w.full()[0]
def impactos_sim(m, durbin, n_sim=1000, semilla=12345):
    rng = np.random.default_rng(semilla)
    b, V = np.ravel(m.betas), np.asarray(m.vm)
    k = len(nx)
    sims = rng.multivariate_normal(b, V, size=n_sim)
    n = W_d.shape[0]; I_n = np.eye(n)
    filas = []
    for s in np.vstack([b, sims]):
        rho = s[-1]
        A = np.linalg.inv(I_n - rho * W_d)
        fila = []
        for j in range(k):
            beta = s[1 + j]
            theta = s[1 + k + j] if durbin else 0.0
            S = A @ (beta * I_n + theta * W_d)
            d = np.trace(S) / n; tot = S.sum() / n
            fila += [d, tot - d, tot]
        filas.append(fila)
    filas = np.array(filas)
    est, sd = filas[0], filas[1:].std(axis=0)
    out = []
    for j, v in enumerate(nx):
        for q, imp in enumerate(["Directo", "Indirecto", "Total"]):
            e, s_ = est[3 * j + q], sd[3 * j + q]
            out.append({"Variable": v, "Impacto": imp, "Valor": e, "Desv. est.": s_, "p-value": 2 * stats.norm.sf(abs(e / s_))})
    return pd.DataFrame(out)

imp_sar = impactos_sim(modelos["SAR"], durbin=False)
imp_sdm = impactos_sim(modelos["SDM"], durbin=True)
for nom, imp in [("SAR", imp_sar), ("SDM", imp_sdm)]:
    t = imp.pivot(index="Variable", columns="Impacto", values="Valor")[["Directo", "Indirecto", "Total"]]
    p = imp.pivot(index="Variable", columns="Impacto", values="p-value")[["Directo", "Indirecto", "Total"]]
    tabla = t.round(5).astype(str) + " (p=" + p.round(3).astype(str) + ")"
    print(f"Impactos del {nom}:\n{tabla.to_string()}\n")
    _ = texto_a_imagen(f"Impacts measures ({nom}, 1000 simulaciones de los coeficientes de spreg)\n\n" + tabla.to_string(), SAL / f"11_impactos_{nom.lower()}.png")

fig, axs = plt.subplots(1, 2, figsize=(13, 4))
for ax, (nom, imp) in zip(axs, [("SAR", imp_sar), ("SDM", imp_sdm)]):
    piv = imp.pivot(index="Variable", columns="Impacto", values="Valor")[["Directo", "Indirecto", "Total"]]
    err = imp.pivot(index="Variable", columns="Impacto", values="Desv. est.")[["Directo", "Indirecto", "Total"]] * 1.96
    piv.plot.bar(ax=ax, yerr=err, capsize=3, color=["#4c72b0", "#dd8452", "#55a868"], rot=0)
    ax.axhline(0, color="k", lw=0.8); ax.set_title(f"Impactos del {nom} (IC 95 %)"); ax.set_ylabel("Cambio en FP por unidad"); ax.grid(True, axis="y", ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "impactos.png"); plt.show()

# %% [markdown]
# ## 5. Comparación de modelos
# Tabla resumen de los modelos: ajuste, parámetro espacial y autocorrelación que queda en los residuos (Moran con 999 permutaciones). Los modelos por GMM (SAC y GNS) no tienen log-verosimilitud ni AIC.

# %%
todos = {"OLS": ols, **modelos}
filas = []
for nom, r in todos.items():
    resid = r.e_filtered if hasattr(r, "e_filtered") else r.u
    np.random.seed(12345)  # la misma semilla del Moran del OLS de arriba
    mi_r = esda.Moran(np.ravel(resid), w, permutations=999)
    num = lambda v: float(np.ravel(v)[0])
    rho = num(r.rho) if hasattr(r, "rho") else (num(r.betas[-2]) if nom in ("SAC", "GNS") else np.nan)
    lam = num(r.lam) if hasattr(r, "lam") else (num(r.betas[-1]) if nom in ("SAC", "GNS") else np.nan)
    pr2 = getattr(r, "pr2", None)
    filas.append({"Modelo": nom, "Log-lik": num(r.logll) if hasattr(r, "logll") else np.nan,
                  "AIC": num(r.aic) if hasattr(r, "aic") else np.nan, "SC": num(r.schwarz) if hasattr(r, "schwarz") else np.nan,
                  "Pseudo R²": num(r.r2 if pr2 is None else pr2), "rho": rho, "lambda": lam,
                  "Moran resid.": mi_r.I, "p Moran": mi_r.p_sim})
comp = pd.DataFrame(filas).set_index("Modelo")
print(comp.round(4).to_string())
_ = texto_a_imagen("Resumen de modelos — FP medio de 74 plantas, W = KNN 5 (spreg)\n\n" + comp.round(4).to_string(), SAL / "11_comparacion_modelos.png")

# Pruebas de razón de verosimilitud entre modelos anidados estimados por máxima verosimilitud
gl = {"OLS": 4, "SLX": 7, "SAR": 5, "SEM": 5, "SDM": 8, "SDEM": 8}
pares = [("SAR", "OLS"), ("SEM", "OLS"), ("SDM", "SAR"), ("SDM", "SLX"), ("SDM", "SEM"), ("SDEM", "SEM"), ("SDEM", "SLX")]
lr = []
for a, b in pares:
    LR = 2 * (comp.loc[a, "Log-lik"] - comp.loc[b, "Log-lik"])
    lr.append({"Completo": a, "Restringido": b, "LR": LR, "gl": gl[a] - gl[b], "p-value": stats.chi2.sf(max(LR, 0), gl[a] - gl[b])})
lr = pd.DataFrame(lr)
print("\nPruebas de razón de verosimilitud:\n", lr.round(4).to_string(index=False))
_ = texto_a_imagen("Likelihood Ratio Tests\n\n" + lr.round(4).to_string(index=False), SAL / "11_razon_verosimilitud.png")

ml = comp.dropna(subset=["AIC"])
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
axs[0].bar(ml.index, ml["AIC"], color="#4c72b0"); axs[0].set_title("AIC (menor es mejor)")
axs[0].set_ylim(ml["AIC"].min() - 5, ml["AIC"].max() + 3)
axs[1].bar(comp.index, comp["Moran resid."], color=["#c44e52" if p < 0.05 else "#55a868" for p in comp["p Moran"]])
axs[1].axhline(0, color="k", lw=0.8); axs[1].set_title("Moran de los residuos (rojo: p < 0,05)")
for a in axs: a.grid(True, axis="y", ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "comparacion_modelos.png"); plt.show()

# %% [markdown]
# ## 6. OLS por regímenes de precipitación (`spreg.OLS_Regimes`)
# Los coeficientes se estiman por separado para las plantas de régimen bimodal y monomodal; la prueba de Chow contrasta si son iguales.

# %%
m_reg = spreg.OLS_Regimes(yv, Xv, list(pl["tipo_regimen"]), w=w, regime_err_sep=False, name_y="FP_medio", name_x=nx,
                          name_regimes="tipo_regimen", name_w="KNN5", name_ds="plantas")
print(m_reg.summary)
_ = texto_a_imagen(m_reg.summary, SAL / "11_ols_regimenes.png")

# %% [markdown]
# ## 7. Conclusiones
# Los números están en las salidas de arriba. Lo que hay que leer en ellas:
# * El OLS: cuánto de la diferencia de FP medio entre plantas explican la nubosidad, la precipitación y la radiación, y con qué signo.
# * El Moran de los residuos y las pruebas LM: si queda dependencia espacial que justifique un SAR o un SEM.
# * El ρ del SAR y el λ del SEM, y la tabla comparativa: si los modelos espaciales mejoran el AIC del OLS, y si lo hace agregar **WX** (SLX, SDM, SDEM).
# * Los impactos del SDM: el signo del efecto directo e indirecto de la nubosidad.
# * La prueba de Chow: si los coeficientes cambian entre regímenes de lluvia.

# %%
comp.to_csv(SALIDA / "datos" / "regresion_espacial_plantas_comparacion.csv")
pd.concat([imp_sar.assign(Modelo="SAR"), imp_sdm.assign(Modelo="SDM")]).to_csv(SALIDA / "datos" / "impactos_sar_sdm.csv", index=False)
