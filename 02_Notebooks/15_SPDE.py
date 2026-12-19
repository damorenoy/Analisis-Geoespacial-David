# %% [markdown]
# # 15 · Proceso gaussiano con el enfoque SPDE (estilo R-INLA)
#
# Capítulo «GP INLA SPDE» (`16_GP`) del libro.
#
# El enfoque SPDE (Lindgren, Rue y Lindström, 2011) representa un campo gaussiano de Matérn como la solución de una ecuación diferencial estocástica sobre una **malla triangular**. Así la matriz de precisión es dispersa y el modelo escala a muchos puntos. En R se hace con `inla.mesh.2d` → `inla.spde2.matern` → `inla.spde.make.A` → `inla.stack` → `inla()`. Aquí se replica cada paso:
#
# 1. Malla triangular con los puntos de observación como nodos más un borde exterior.
# 2. Matrices de elementos finitos C (masa) y G (rigidez): Q = τ²(κ⁴C + 2κ²G + GC⁻¹G), con ν = 1.
# 3. Matriz de proyección A (cada planta es una combinación lineal de los 3 nodos de su triángulo).
# 4. Modelo: FP medio = β₀ + β₁·nubosidad (por 10 puntos %) + β₂·radiación + w(s) + ε, con w ~ Matérn(rango, σ_w).
#    Hiperparámetros por máxima verosimilitud marginal restringida (la aproximación de Laplace es exacta en el caso gaussiano).
# 5. Resumen con el formato de `summary(inla_model)`, mapas de la media y la desviación posteriores del campo y del predictor, y **probabilidad de excedencia**.

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.spatial import cKDTree

from herramientas_espaciales import *
from modelos_avanzados import (malla_spde, matrices_fem, matriz_proyeccion, ajustar_spde, predecir_spde, resumen_inla,
                               resumen_ols, texto_a_imagen)

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "15_spde"
SAL = SALIDA / "figuras" / "salidas"
RAS = SALIDA / "rasters"
for d in (FIG, SAL, RAS):
    d.mkdir(parents=True, exist_ok=True)
EXT = (-78, -70.2, 1.8, 12.3)
dep = leer_gpkg(PROC / "departamentos.gpkg")
geo_dep = dep.geometry.tolist()

pl = pd.read_csv(SALIDA / "datos" / "plantas.csv")
pl["x"], pl["y"] = proyectar_magna(pl["lon"], pl["lat"])
xy = pl[["x", "y"]].values / 1000
y = pl["fp_medio"].values
X = pd.DataFrame({"Nubosidad_10pct": pl["nub_anual"] / 10, "Radiacion": pl["rad_ideam"]})   # nubosidad en unidades de 10 puntos %
print(f"{len(pl)} plantas | FP medio {y.mean():.4f} ± {y.std(ddof=1):.4f}")

# %% [markdown]
# ## 1. Malla (`inla.mesh.2d`)

# %%
malla = malla_spde(xy, espaciado=80)   # nodos interiores cada 80 km (≈ max.edge de inla.mesh.2d)
C, G = matrices_fem(malla)
A = matriz_proyeccion(malla, xy)
print(f"Nodos: {len(malla['nodos'])} ({malla['n_obs_nodos']} en ubicaciones de plantas) | triángulos: {len(malla['triangulos'])} | "
      f"espaciado interior ≈ {malla['espaciado']:.0f} km | A: {A.shape}, filas suman {A.sum(1).min():.2f}–{A.sum(1).max():.2f}")

# Bordes de los departamentos en km para dibujar
def poligonos_km(geoms):
    out = []
    for g in geoms:
        for poli in g:
            for anillo in poli:
                a = np.asarray(anillo)
                xx, yy = proyectar_magna(a[:, 0], a[:, 1])
                out.append(np.column_stack([xx, yy]) / 1000)
    return out
bordes = poligonos_km(geo_dep)
fig, ax = plt.subplots(figsize=(8, 9))
for b in bordes:
    ax.plot(b[:, 0], b[:, 1], color="0.6", lw=0.4)
ax.triplot(malla["nodos"][:, 0], malla["nodos"][:, 1], malla["triangulos"], color="#4c72b0", lw=0.4)
ax.scatter(xy[:, 0], xy[:, 1], s=14, c="#c44e52", zorder=4, label="Plantas")
ax.set_aspect("equal"); ax.set_xlabel("Este (km, MAGNA-SIRGAS Origen Nacional)"); ax.set_ylabel("Norte (km)")
mx = malla["nodos"]; ax.set_xlim(mx[:, 0].min(), mx[:, 0].max()); ax.set_ylim(mx[:, 1].min(), mx[:, 1].max())
ax.set_title(f"Malla SPDE: {len(mx)} nodos, {len(malla['triangulos'])} triángulos"); ax.legend(loc="lower left")
plt.tight_layout(); guardar_figura(fig, FIG / "malla_spde.png"); plt.show()

# %% [markdown]
# ## 2. Ajuste y resumen (`summary(inla(y ~ 0 + b0 + Nubosidad + Radiacion + f(s, model = spde), ...))`)

# %%
t0 = time.time()
res = ajustar_spde(y, X, A, C, G, verbose=False)
print(f"[{time.time() - t0:.0f} s]\n")
llamada = ("Call:\n   inla(formula = y ~ 0 + b0 + Nubosidad_10pct + Radiacion + f(s, model = spde),\n"
           "        family = \"gaussian\", data = inla.stack.data(stk), control.predictor = list(A = inla.stack.A(stk)))")
t_inla = resumen_inla(res["fijos"], res["hiper"], llamada,
                      [f"Marginal log-Likelihood (REML): {res['llf']:.2f}", f"kappa = {res['kappa']:.4f} 1/km, tau = {res['tau']:.3f}"])
_ = texto_a_imagen(t_inla, SAL / "15_spde_inla.png")

# Modelo sin campo espacial para comparar
print()
d_ols = resumen_ols(y, X, "FP_medio")

# %% [markdown]
# ### Validación cruzada de 10 grupos: SPDE frente a OLS

# %%
rng = np.random.default_rng(1)
grupo = rng.permutation(np.arange(len(y)) % 10)
p_spde, p_ols = np.empty(len(y)), np.empty(len(y))
t0 = time.time()
for g in range(10):
    te, trn = grupo == g, grupo != g
    r_ = ajustar_spde(y[trn], X[trn], A[trn], C, G, verbose=False)
    p_spde[te], _ = predecir_spde(r_, A[te], X[te])
    Xd = np.column_stack([np.ones(trn.sum()), X[trn]]); b = np.linalg.lstsq(Xd, y[trn], rcond=None)[0]
    p_ols[te] = np.column_stack([np.ones(te.sum()), X[te]]) @ b
cvt = pd.DataFrame({m: {"RMSE": np.sqrt(np.mean((p - y) ** 2)), "MAE": np.mean(np.abs(p - y)), "R² (CV)": 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)}
                    for m, p in [("OLS", p_ols), ("SPDE (OLS + campo de Matérn)", p_spde)]}).T
print(cvt.round(5).to_string()); print(f"[{time.time() - t0:.0f} s]")
_ = texto_a_imagen("Validación cruzada de 10 grupos — FP medio de 74 plantas\n\n" + cvt.round(5).to_string(), SAL / "15_spde_cv.png")

# %% [markdown]
# ## 3. Mapas posteriores
# Malla de 0,05°, celdas a menos de 150 km de una planta. Se muestran la media y la desviación estándar posteriores del **campo espacial** w(s) (lo que el clima no explica) y del **predictor** completo, y la probabilidad de que el FP esperado supere 0,24 (cuartil superior de las plantas).

# %%
S = np.load(SALIDA / "datos" / "superficies_malla_005.npz")
mask, tr = S["mascara"], tuple(S["transform"])
ny, nx = mask.shape
ext = (tr[0], tr[0] + tr[1] * nx, tr[2] + tr[3] * ny, tr[2])
nub_g = np.nanmean(S["nubosidad"], axis=0); rad_g = S["rad_ideam"]
xg, yg = proyectar_magna(S["lon"][mask], S["lat"][mask])
P = np.column_stack([xg, yg]) / 1000
sel = (cKDTree(xy).query(P)[0] <= 150) & np.isfinite(nub_g[mask]) & np.isfinite(rad_g[mask])
Ap = matriz_proyeccion(malla, P[sel])
Xg = pd.DataFrame({"Nubosidad_10pct": nub_g[mask][sel] / 10, "Radiacion": rad_g[mask][sel]})
mu, sd = predecir_spde(res, Ap, Xg)
w_mu = Ap @ res["w_media"]
from scipy import linalg
Vw = linalg.solve_triangular(res["Lp"], Ap.T, lower=True)
w_sd = np.sqrt(np.sum(Vw**2, axis=0))
UMBRAL = 0.24
p_exc = 1 - stats.norm.cdf((UMBRAL - mu) / sd)

def a_malla(v):
    g = np.full(mask.shape, np.nan); t = np.full(mask.sum(), np.nan); t[sel] = v; g[mask] = t
    return g

fig, axs = plt.subplots(2, 3, figsize=(20, 14))
lim = np.abs(w_mu).max()
paneles = [(axs[0, 0], w_mu, "Campo espacial w(s): media posterior", "RdBu_r", -lim, lim),
           (axs[0, 1], w_sd, "Campo espacial w(s): desv. est. posterior", "Purples", None, None),
           (axs[0, 2], np.abs(w_mu) / w_sd, "|media| / desv. est. del campo", "viridis", 0, 2),
           (axs[1, 0], mu, "Predictor: FP medio esperado", "viridis", np.percentile(y, 2), np.percentile(y, 98)),
           (axs[1, 1], sd, "Predictor: desv. est. posterior", "Purples", None, None),
           (axs[1, 2], p_exc, f"Probabilidad de que el FP esperado > {UMBRAL}", "RdYlGn", 0, 1)]
for ax, v, tit, cm, a, b in paneles:
    im = ax.imshow(a_malla(v), extent=ext, cmap=cm, vmin=a, vmax=b)
    dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.3", linewidth=0.3)
    ax.scatter(pl.lon, pl.lat, s=7, c="k", zorder=4)
    plt.colorbar(im, ax=ax, shrink=0.6); formato_mapa(ax, tit, ejes=False, extension=EXT); ax.title.set_fontsize(11)
plt.tight_layout(); guardar_figura(fig, FIG / "mapas_posteriores_spde.png"); plt.show()
guardar_geotiff(RAS / "spde_fp_media.tif", a_malla(mu), tr)
guardar_geotiff(RAS / "spde_fp_sd.tif", a_malla(sd), tr)
guardar_geotiff(RAS / "spde_prob_fp_mayor_024.tif", a_malla(p_exc), tr)

# %% [markdown]
# ## 4. Función de covarianza de Matérn estimada

# %%
hh = np.linspace(0.1, 300, 300)
from scipy.special import kv
cor = (res["kappa"] * hh) * kv(1, res["kappa"] * hh)
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.plot(hh, res["sigma_w"] ** 2 * cor, color="#4c72b0", lw=2, label="Covarianza del campo")
ax.axvline(res["rango"], color="#c44e52", ls="--", label=f"Rango = {res['rango']:.0f} km (correlación ≈ 0,13)")
ax.axhline(res["sigma2_e"], color="0.5", ls=":", label=f"Varianza del ruido ε = {res['sigma2_e']:.1e}")
ax.set_xlabel("Distancia (km)"); ax.set_ylabel("Covarianza"); ax.set_title("Matérn (ν = 1) estimada"); ax.legend(fontsize=8); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "covarianza_matern.png"); plt.show()
print(f"Varianza del campo σ²_w = {res['sigma_w']**2:.2e} | ruido σ²_ε = {res['sigma2_e']:.2e} | fracción espacial = {res['sigma_w']**2 / (res['sigma_w']**2 + res['sigma2_e']):.2f}")

# %% [markdown]
# ## 5. Conclusiones
# * Con el campo espacial los efectos fijos casi no cambian frente al OLS: −0,007 de FP por cada 10 puntos de nubosidad y +0,022 por kWh/m²/día de radiación, ambos con intervalos que no incluyen el cero.
# * El rango del campo es muy corto (≈ 17 km, IC 3–109 km), menor que el espaciado de la malla: el campo w(s) captura lo que comparten las plantas de una misma ubicación o de ubicaciones muy cercanas (la mayoría están en cabeceras municipales), no un patrón regional. Por eso la «fracción espacial» de la varianza (0,64) es alta pero no se traslada a predicción: en validación cruzada el SPDE (RMSE 0,0267) no mejora al OLS (0,0262).
# * Es el mismo diagnóstico del variograma (cuaderno 14) y de la regresión espacial (11): entre plantas separadas más de unas decenas de km no queda estructura espacial después de controlar el clima. Los mapas de desviación estándar muestran que fuera de los núcleos de plantas la predicción depende solo del clima.

# %%
pd.concat([res["fijos"], res["hiper"]]).to_csv(SALIDA / "datos" / "spde_resumen.csv")
