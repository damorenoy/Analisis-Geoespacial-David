# %% [markdown]
# # 05 · Modelo condicional autorregresivo (CAR) de Leroux
#
# Modelo CAR de Leroux **en Python**: el modelo bayesiano se estima con un muestreador MCMC propio (función `car_leroux` del módulo `herramientas_espaciales.py`), que reproduce la especificación de `CARBayes::S.CARleroux`.
#
# **Modelo** (municipio *i*):
#
# $$y_i \sim \text{Poisson}(\mu_i), \qquad \log(\mu_i) = \log(E_i) + \beta_0 + \sum_k \beta_k X_{ik} + \phi_i$$
#
# $$\phi_i \mid \phi_{-i} \sim \mathcal{N}\left(\frac{\rho \sum_j w_{ij}\phi_j}{\rho\, n_i + 1 - \rho},\; \frac{\tau^2}{\rho\, n_i + 1 - \rho}\right)$$
#
# * $y_i$: meses de bajo rendimiento en el municipio; $E_i$: plantas-mes observadas (offset, normaliza por exposición).
# * $\phi_i$: efecto aleatorio espacial; $\rho \in (0,1)$ mide qué parte de la variación no explicada es **espacialmente estructurada** ($\rho = 0$: efectos independientes; $\rho = 1$: CAR intrínseco, ICAR).
# * Priors (como CARBayes): $\beta \sim N(0, 10^5)$, $\tau^2 \sim \text{IG}(1; 0{,}01)$, $\rho \sim U(0,1)$.
#
# Se usa la verosimilitud **Poisson** (la opción por defecto de CARBayes para conteos): la sobredispersión queda recogida por $\phi$. Como verificación se ajusta también la versión Binomial Negativa.
# Matriz de vecindad: 4 vecinos más cercanos entre centroides, simetrizada.

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from herramientas_espaciales import *

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "05_car_leroux"
FIG.mkdir(parents=True, exist_ok=True)

mun = leer_gpkg(PROC / "municipios.gpkg")
var_mun = pd.read_csv(SALIDA / "datos" / "municipios_variables.csv", index_col="id_mun")
mun = mun.join(var_mun.drop(columns=[c for c in var_mun.columns if c in mun.columns]))
dep = leer_gpkg(PROC / "departamentos.gpkg")
geo_dep = dep.geometry.tolist()
ma = mun[mun.tiene_plantas.fillna(False).astype(bool)].copy().reset_index()
ma["x"], ma["y"] = proyectar_magna(ma["lon_c"], ma["lat_c"])
geo_a = ma.geometry.tolist()
w = pesos_knn(ma[["x", "y"]].values, k=4).simetrica()
w.transform = "R"

COV = {"nubosidad": "Nubosidad", "precip_anual": "Precipitación anual", "estacionalidad_precip": "Estacionalidad precip.", "rad_ideam": "Radiación IDEAM"}
X = ((ma[list(COV)] - ma[list(COV)].mean()) / ma[list(COV)].std()).rename(columns=COV)
y = ma["n_bajo"].values
E = ma["n_meses"].values
off = np.log(E)
print(f"{len(ma)} municipios | {y.sum():.0f} meses de bajo rendimiento en {E.sum():.0f} plantas-mes | matriz: {w}")

# %%
fig, ax = plt.subplots(figsize=(7, 8))
dibujar_poligonos(ax, geo_dep, facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.4)
dibujar_poligonos(ax, geo_a, facecolor="#9ecae1", edgecolor="k", linewidth=0.3, zorder=2)
for i in range(w.n):
    for j in w.vecinos[i]:
        if j > i:
            ax.plot([ma.lon_c[i], ma.lon_c[j]], [ma.lat_c[i], ma.lat_c[j]], color="#c44e52", lw=0.7, zorder=3)
ax.scatter(ma.lon_c, ma.lat_c, s=12, color="k", zorder=4)
formato_mapa(ax, "Grafo de vecindad usado en el CAR\n(4 vecinos más cercanos, simétrico)", extension=(-78, -70.2, 1.8, 12.3))
guardar_figura(fig, FIG / "grafo_vecindad.png"); plt.show()

# %% [markdown]
# ## 1. Modelos de referencia sin dependencia espacial

# %%
glm_p = glm(y, X, familia="poisson", offset=off, nombre="GLM Poisson con offset")
glm_nb = glm(y, X, familia="negbin", offset=off, nombre="GLM Binomial negativa con offset")
glm_p.resumen()
rp = (y - glm_p.fittedvalues) / np.sqrt(glm_p.fittedvalues)
mi = moran(rp, w)
print(f"Dispersión (Pearson χ² / gl): {np.sum(rp ** 2) / (len(y) - glm_p.k):.2f}  → sobredispersión")
print(f"Moran de los residuos de Pearson del GLM Poisson: I = {mi['I']:.3f}, p = {mi['p_sim']:.3f}")

# %% [markdown]
# ## 2. CAR de Leroux: tres cadenas MCMC
# Cada cadena: 150 000 iteraciones, 50 000 de calentamiento (*burn-in*) y adelgazamiento cada 50 → 2 000 muestras por cadena, 6 000 en total. La convergencia se revisa con el estadístico de Gelman-Rubin ($\hat R$ < 1,1) y las trazas.

# %%
cadenas = []
for s in (11, 22, 33):
    print(f"Cadena con semilla {s}")
    cadenas.append(car_leroux(y, X, w, offset=off, familia="poisson", n_iter=150_000, burnin=50_000, thin=50, semilla=s))

def gelman_rubin(ch):
    ch = np.asarray(ch); n = ch.shape[1]
    B = n * ch.mean(axis=1).var(ddof=1); W = ch.var(axis=1, ddof=1).mean()
    return np.sqrt(((n - 1) / n * W + B / n) / W)

nombres = cadenas[0]["nombres"]
param = {nm: np.array([c["muestras"]["beta"][:, j] for c in cadenas]) for j, nm in enumerate(nombres)}
param["tau2"] = np.array([c["muestras"]["tau2"] for c in cadenas])
param["rho"] = np.array([c["muestras"]["rho"] for c in cadenas])
filas = []
for nm, ch in param.items():
    todo = ch.ravel()
    filas.append({"Parámetro": nm, "Media": todo.mean(), "Mediana": np.median(todo), "Desv. est.": todo.std(),
                  "IC 2.5%": np.percentile(todo, 2.5), "IC 97.5%": np.percentile(todo, 97.5),
                  "P(>0)": (todo > 0).mean() if nm in nombres else np.nan, "R-hat": gelman_rubin(ch)})
tabla_leroux = pd.DataFrame(filas).set_index("Parámetro")
tabla_leroux["exp(Media)"] = np.where(tabla_leroux.index.isin(nombres), np.exp(tabla_leroux["Media"]), np.nan)
print("\nTasas de aceptación (cadena 1):", {k: round(v, 3) for k, v in cadenas[0]["tasas_aceptacion"].items()})
tabla_leroux.round(3)

# %%
fig, axs = plt.subplots(len(param), 2, figsize=(13, 2.0 * len(param)), gridspec_kw={"width_ratios": [2.2, 1]})
colores = ["#4c72b0", "#dd8452", "#55a868"]
for fila, (nm, ch) in enumerate(param.items()):
    for k, c in enumerate(ch):
        axs[fila, 0].plot(c, lw=0.4, color=colores[k], alpha=0.8)
        axs[fila, 1].hist(c, bins=40, density=True, histtype="step", color=colores[k], lw=1.3)
    axs[fila, 0].set_ylabel(nm, fontsize=9)
    axs[fila, 1].axvline(np.median(ch), color="k", ls="--", lw=0.8)
    if nm in nombres:
        axs[fila, 1].axvline(0, color="#c44e52", lw=0.8)
axs[0, 0].set_title("Trazas de las 3 cadenas"); axs[0, 1].set_title("Densidad posterior")
axs[-1, 0].set_xlabel("Muestra (después del burn-in y adelgazamiento)")
plt.tight_layout(); guardar_figura(fig, FIG / "trazas_posteriores.png"); plt.show()

# %% [markdown]
# ## 3. Comparación de modelos
# * **GLM Poisson / BN**: sin efectos aleatorios.
# * **Efectos independientes** ($\rho = 0$): sobredispersión sin estructura espacial.
# * **ICAR** ($\rho = 1$): efecto espacial puro.
# * **Leroux** ($\rho$ libre): combina ambos. También se ajusta en versión Binomial Negativa y con la covariable que retuvo la selección por AIC del notebook 04 (estacionalidad de la precipitación).
#
# Para los GLM el DIC coincide con el AIC. Menor DIC / WAIC = mejor equilibrio entre ajuste y complejidad.

# %%
def combinar(lista):
    """Une varias cadenas en un solo resultado para las métricas."""
    r = dict(lista[0])
    r["ajustados"] = np.mean([c["ajustados"] for c in lista], axis=0)
    r["phi"] = np.mean([c["phi"] for c in lista], axis=0)
    r["DIC"] = np.mean([c["DIC"] for c in lista]); r["WAIC"] = np.mean([c["WAIC"] for c in lista])
    r["pD"] = np.mean([c["pD"] for c in lista])
    return r

leroux = combinar(cadenas)
kw = dict(offset=off, n_iter=150_000, burnin=50_000, thin=50, semilla=7, verbose=False)
modelos = {
    "Efectos independientes (ρ = 0)": car_leroux(y, X, w, familia="poisson", rho_fijo=0.0, **kw),
    "ICAR (ρ = 1)": car_leroux(y, X, w, familia="poisson", rho_fijo=1.0, **kw),
    "Leroux Poisson": leroux,
    "Leroux Binomial negativa": car_leroux(y, X, w, familia="negbin", **kw),
    "Leroux Poisson (solo estacionalidad)": car_leroux(y, X[["Estacionalidad precip."]], w, familia="poisson", **kw),
}

def fila_modelo(nombre, mu, dic, waic, pd_, rho=np.nan):
    rp = (y - mu) / np.sqrt(mu)
    mi = moran(rp, w)
    met = metricas_conteo(y, mu, X.shape[1])
    return {"Modelo": nombre, "DIC": dic, "WAIC": waic, "pD": pd_, "ρ (media)": rho, "R²": met["R²"],
            "R² ajustado": met["R² ajustado"], "RMSE": met["RMSE"], "Moran residuos": mi["I"], "p Moran": mi["p_sim"]}

filas = [fila_modelo("GLM Poisson", glm_p.fittedvalues, glm_p.aic, np.nan, glm_p.k),
         fila_modelo("GLM Binomial negativa", glm_nb.fittedvalues, glm_nb.aic, np.nan, glm_nb.k)]
for nom, r in modelos.items():
    rho = r["muestras"]["rho"].mean() if "ρ =" not in nom else (0.0 if "ρ = 0" in nom else 1.0)
    if nom == "Leroux Poisson":
        rho = tabla_leroux.loc["rho", "Media"]
    filas.append(fila_modelo(nom, r["ajustados"], r["DIC"], r["WAIC"], r["pD"], rho))
comparacion = pd.DataFrame(filas)
comparacion.round(3)

# %%
print("Leroux Binomial negativa:")
print(modelos["Leroux Binomial negativa"]["tabla"].round(3).to_string())
print("\nLeroux Poisson con solo la estacionalidad de la precipitación:")
print(modelos["Leroux Poisson (solo estacionalidad)"]["tabla"].round(3).to_string())

# %% [markdown]
# ## 4. Ajuste, efectos espaciales y residuos del modelo de Leroux

# %%
mu = leroux["ajustados"]
phi = leroux["phi"]
res_p = (y - mu) / np.sqrt(mu)
mi_res = moran(res_p, w)
fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
ax = axs[0]
ax.scatter(glm_p.fittedvalues, y, s=30, facecolor="none", edgecolor="0.5", label=f"GLM Poisson (R² = {comparacion.iloc[0]['R²']:.3f})")
ax.scatter(mu, y, s=40, color="#c44e52", edgecolor="k", linewidth=0.4, label=f"Leroux (R² = {comparacion.set_index('Modelo').loc['Leroux Poisson', 'R²']:.3f})")
lim = [0, y.max() * 1.05]; ax.plot(lim, lim, "k--", lw=1)
ax.set_xlabel("Meses de bajo rendimiento predichos"); ax.set_ylabel("Observados"); ax.set_title("Ajuste del número de eventos"); ax.legend(fontsize=8); ax.grid(True, ls="--", alpha=0.4)
ax = axs[1]
tasa_obs = y / E; tasa_fit = mu / E
ax.scatter(tasa_fit, tasa_obs, s=20 + E / 3, color="#4c72b0", edgecolor="k", linewidth=0.4, alpha=0.8)
lim = [0, max(tasa_obs.max(), tasa_fit.max()) * 1.05]; ax.plot(lim, lim, "k--", lw=1)
ax.set_xlabel("Tasa ajustada (μ / E)"); ax.set_ylabel("Tasa observada (y / E)"); ax.set_title("Tasa de bajo rendimiento\n(tamaño: plantas-mes)"); ax.grid(True, ls="--", alpha=0.4)
grafica_moran(axs[2], res_p, w, mi_res, titulo=f"Moran de los residuos del Leroux\nI = {mi_res['I']:.3f}, p = {mi_res['p_sim']:.3f}", etiqueta="Residuo de Pearson")
plt.tight_layout(); guardar_figura(fig, FIG / "ajuste_leroux.png"); plt.show()

# %%
fig, axs = plt.subplots(1, 4, figsize=(21, 7))
paneles = [(tasa_obs, "OrRd", "Tasa observada de meses de bajo rendimiento", None),
           (tasa_fit, "OrRd", "Tasa ajustada por el modelo de Leroux", None),
           (phi, "RdBu_r", "Efecto aleatorio espacial φ (escala log)", np.abs(phi).max()),
           (res_p, "RdBu_r", "Residuos de Pearson", np.abs(res_p).max())]
vmax_t = max(tasa_obs.max(), tasa_fit.max())
for ax, (v, cmap, tit, lim) in zip(axs, paneles):
    dibujar_poligonos(ax, geo_dep, facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.4)
    if lim is None:
        pc = dibujar_poligonos(ax, geo_a, valores=v, cmap=cmap, vmin=0, vmax=vmax_t, edgecolor="k", linewidth=0.3, zorder=3)
    else:
        pc = dibujar_poligonos(ax, geo_a, valores=v, cmap=cmap, vmin=-lim, vmax=lim, edgecolor="k", linewidth=0.3, zorder=3)
    sc = ax.scatter(ma.lon_c, ma.lat_c, c=v, cmap=cmap, vmin=(0 if lim is None else -lim), vmax=(vmax_t if lim is None else lim),
                    s=25, edgecolor="k", linewidth=0.3, zorder=4)
    plt.colorbar(pc, ax=ax, shrink=0.6)
    formato_mapa(ax, tit, extension=(-78, -70.2, 1.8, 12.3))
plt.tight_layout(); guardar_figura(fig, FIG / "mapas_leroux.png"); plt.show()
print("Municipios con mayor efecto espacial positivo (más meses de bajo rendimiento de lo que explican las covariables):")
print(ma.assign(phi=phi, tasa_obs=tasa_obs, tasa_fit=tasa_fit).sort_values("phi", ascending=False)[["shapeName", "departamento", "n_meses", "n_bajo", "tasa_obs", "tasa_fit", "phi"]].head(8).round(3).to_string(index=False))

# %% [markdown]
# ## 5. Interpretación de ρ
# La media posterior de ρ indica qué fracción de la variación aleatoria es espacialmente estructurada. Con 49 municipios dispersos el intervalo creíble de ρ es muy ancho: los datos no alcanzan para precisar cuánta de la variación es regional y cuánta es propia de cada municipio.

# %%
rho_t = param["rho"].ravel()
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(rho_t, bins=40, density=True, color="#8172b3", alpha=0.8, label="Posterior")
ax.axhline(1, color="k", ls="--", lw=1, label="Prior U(0, 1)")
ax.axvline(rho_t.mean(), color="#c44e52", lw=2, label=f"Media = {rho_t.mean():.2f}")
ax.set_xlabel("ρ"); ax.set_ylabel("Densidad"); ax.set_title("Distribución posterior de ρ"); ax.legend(); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "posterior_rho.png"); plt.show()
print(f"ρ: media {rho_t.mean():.3f}, IC 95 % [{np.percentile(rho_t, 2.5):.3f}, {np.percentile(rho_t, 97.5):.3f}]")
print(f"P(ρ > 0,5) = {(rho_t > 0.5).mean():.2f}")

# %%
tabla_leroux.to_csv(SALIDA / "datos" / "leroux_parametros.csv")
comparacion.to_csv(SALIDA / "datos" / "leroux_comparacion_modelos.csv", index=False)
ma.assign(mu_leroux=mu, phi=phi, residuo=res_p)[["shapeName", "departamento", "n_meses", "n_bajo", "mu_leroux", "phi", "residuo"]].to_csv(
    SALIDA / "datos" / "leroux_municipios.csv", index=False)
print("Resultados del CAR guardados.")
