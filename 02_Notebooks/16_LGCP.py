# %% [markdown]
# # 16 · Proceso de Cox log-gaussiano (LGCP): ¿dónde se instalan las plantas solares?
#
# Capítulo «LGCP» (`17_LGCP`) del libro.
#
# El cuaderno 01 mostró que las plantas están muy agrupadas (Clark-Evans R = 0,34; funciones G, F y K por encima de la aleatoriedad completa). Aquí se modela la **intensidad** del patrón de puntos (plantas por km²) en función del clima:
#
# 1. **Proceso de Poisson inhomogéneo (IPP)**: λ(s) = exp(β₀ + β₁·nubosidad + β₂·radiación). Equivale a un GLM de Poisson sobre una malla con offset log(área).
# 2. **LGCP**: λ(s) = exp(β₀ + β₁·nubosidad + β₂·radiación + S(s)), con S un campo gaussiano de Matérn. El campo recoge lo que el clima no explica: cercanía a la red de transmisión, a las ciudades, disponibilidad de tierra, incentivos regionales.
#
# Como en R-INLA, el campo se integra con la aproximación de Laplace y sus hiperparámetros (κ, τ) se eligen por verosimilitud marginal aproximada en una rejilla. Malla de 0,25° (≈ 28 km).

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from herramientas_espaciales import *
from modelos_avanzados import lgcp_malla, resumen_inla, resumen_glm, texto_a_imagen

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "16_lgcp"
SAL = SALIDA / "figuras" / "salidas"
RAS = SALIDA / "rasters"
for d in (FIG, SAL, RAS):
    d.mkdir(parents=True, exist_ok=True)
dep = leer_gpkg(PROC / "departamentos.gpkg")
geo_dep = dep.geometry.tolist()
todas = leer_gpkg(PROC / "plantas_solares.gpkg")
print(f"Plantas solares ubicadas: {len(todas)}")

# %% [markdown]
# ## 1. Malla de 0,25° con covariables y conteos
# Las superficies de 0,05° se agregan en bloques de 5 × 5 celdas; una celda entra si al menos la mitad de su área está en Colombia continental.

# %%
S = np.load(SALIDA / "datos" / "superficies_malla_005.npz")
mask, tr = S["mascara"], tuple(S["transform"])
nub = np.nanmean(S["nubosidad"], axis=0); rad = S["rad_ideam"].copy()
F = 5
ny, nx = (mask.shape[0] // F) * F, (mask.shape[1] // F) * F
bloque = lambda a: a[:ny, :nx].reshape(ny // F, F, nx // F, F)
frac = bloque(mask.astype(float)).mean(axis=(1, 3))
with np.errstate(all="ignore"):
    nub_b = np.nanmean(np.where(bloque(mask), bloque(nub), np.nan), axis=(1, 3))
    rad_b = np.nanmean(np.where(bloque(mask), bloque(rad), np.nan), axis=(1, 3))
lon_b = bloque(S["lon"]).mean(axis=(1, 3)); lat_b = bloque(S["lat"]).mean(axis=(1, 3))
celda = (frac >= 0.5) & np.isfinite(nub_b) & np.isfinite(rad_b) & (lon_b > -80)
idx = -np.ones(celda.shape, int); idx[celda] = np.arange(celda.sum())
h = 0.25 * 111.32                                        # lado de la celda (km), en el ecuador
area = (h * h * np.cos(np.radians(lat_b)) * frac)[celda]  # km² dentro de Colombia
# vecinos rook
vecinos = []
for (i, j) in zip(*np.where(celda)):
    v = [idx[a, b] for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)) if 0 <= a < celda.shape[0] and 0 <= b < celda.shape[1] and celda[a, b]]
    vecinos.append(v)
# conteo de plantas por celda
tr_b = (tr[0], tr[1] * F, tr[2], tr[3] * F)
ci = ((todas["lat"].values - tr[2]) / tr_b[3]).astype(int); cj = ((todas["lon"].values - tr[0]) / tr_b[1]).astype(int)
dentro = (ci >= 0) & (ci < celda.shape[0]) & (cj >= 0) & (cj < celda.shape[1])
dentro[dentro] &= celda[ci[dentro], cj[dentro]]
conteo = np.bincount(idx[ci[dentro], cj[dentro]], minlength=celda.sum())
Xc = pd.DataFrame({"Nubosidad": nub_b[celda], "Radiacion": rad_b[celda]})
Xs = (Xc - Xc.mean()) / Xc.std()
print(f"Celdas: {celda.sum()} | plantas dentro de la malla: {conteo.sum()} de {len(todas)} | celdas con plantas: {(conteo > 0).sum()} | máximo por celda: {conteo.max()}")

def a_malla(v):
    g = np.full(celda.shape, np.nan); g[celda] = v
    return g
ext_b = (tr_b[0], tr_b[0] + tr_b[1] * celda.shape[1], tr_b[2] + tr_b[3] * celda.shape[0], tr_b[2])

fig, axs = plt.subplots(1, 3, figsize=(19, 7))
for ax, v, tit, cm in [(axs[0], np.where(conteo > 0, conteo, np.nan), "Plantas por celda de 0,25°", "Reds"),
                       (axs[1], Xc["Nubosidad"].values, "Nubosidad media anual (%)", "Blues"),
                       (axs[2], Xc["Radiacion"].values, "Radiación IDEAM (kWh/m²/día)", "YlOrRd")]:
    im = ax.imshow(a_malla(v), extent=ext_b, cmap=cm)
    dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.35", linewidth=0.35)
    plt.colorbar(im, ax=ax, shrink=0.6); formato_mapa(ax, tit, ejes=False, extension=EXT_COLOMBIA)
plt.tight_layout(); guardar_figura(fig, FIG / "malla_conteos_covariables.png"); plt.show()

# %% [markdown]
# ## 2. Proceso de Poisson inhomogéneo (GLM Poisson con offset log(área))

# %%
ipp = glm(conteo, Xs, familia="poisson", offset=np.log(area), nombre="Proceso de Poisson inhomogéneo")
t_ipp = resumen_glm(ipp, "n_plantas")
_ = texto_a_imagen(t_ipp, SAL / "16_ipp_glm.png")
rp = (conteo - ipp.fittedvalues) / np.sqrt(ipp.fittedvalues)
print(f"\nPearson χ²/gl = {np.sum(rp**2) / (len(conteo) - ipp.k):.1f} → el IPP no explica el agrupamiento (sobredispersión)")

# %% [markdown]
# ## 3. LGCP: búsqueda de los hiperparámetros del campo
# κ fija el rango (√8/κ) y τ la varianza del campo.

# %%
t0 = time.time()
kappas = [0.004, 0.008, 0.016, 0.032]
taus = [100, 300, 1000, 3000]
lg = lgcp_malla(conteo, area, Xs, vecinos, h, kappas, taus, verbose=False)
print(f"[{time.time() - t0:.0f} s]")
busq = lg["busqueda"].pivot(index="kappa", columns="tau", values="log-verosimilitud marginal")
busq.index = [f"κ={k} (rango {np.sqrt(8) / k:.0f} km)" for k in busq.index]
print(busq.round(1).to_string())
print(f"\nMáximo: κ = {lg['kappa']}, τ = {lg['tau']}")

fig, ax = plt.subplots(figsize=(7, 4))
im = ax.imshow(busq.values, cmap="viridis", aspect="auto")
ax.set_xticks(range(len(taus))); ax.set_xticklabels(taus); ax.set_yticks(range(len(kappas))); ax.set_yticklabels(busq.index, fontsize=8)
ax.set_xlabel("τ"); ax.set_title("Log-verosimilitud marginal aproximada"); plt.colorbar(im, ax=ax)
for a in range(busq.shape[0]):
    for b in range(busq.shape[1]):
        ax.text(b, a, f"{busq.values[a, b]:.0f}", ha="center", va="center", color="w", fontsize=8)
plt.tight_layout(); guardar_figura(fig, FIG / "busqueda_hiperparametros.png"); plt.show()

# %% [markdown]
# ## 4. Resumen del LGCP (`summary(inla(n ~ Nubosidad + Radiacion + f(s, model = spde), family = "poisson", E = area))`)

# %%
t_lg = resumen_inla(lg["fijos"], lg["hiper"],
                    "Call:\n   inla(n_plantas ~ Nubosidad + Radiacion + f(s, model = spde), family = \"poisson\", E = area)",
                    [f"Marginal log-Likelihood (Laplace): {lg['lml']:.2f}", f"kappa = {lg['kappa']} 1/km, tau = {lg['tau']}"])
_ = texto_a_imagen(t_lg, SAL / "16_lgcp_inla.png")
comp = pd.DataFrame({"IPP (GLM Poisson)": ipp.params, "LGCP": lg["fijos"]["mean"]})
comp["Razón de intensidad IPP"] = np.exp(comp["IPP (GLM Poisson)"])
comp["Razón de intensidad LGCP"] = np.exp(comp["LGCP"])
print("\nCoeficientes (covariables estandarizadas) y razones de intensidad por 1 SD:\n", comp.round(3).to_string())
_ = texto_a_imagen("Coeficientes: proceso de Poisson inhomogéneo frente a LGCP\n(covariables estandarizadas; razón = exp(β) por 1 SD)\n\n" + comp.round(3).to_string(), SAL / "16_ipp_vs_lgcp.png")

# %% [markdown]
# ## 5. Mapas de intensidad
# Intensidad en plantas por 10 000 km² (para el LGCP, la mediana posterior de λ).

# %%
lam_ipp = ipp.fittedvalues / area * 1e4
lam_lg = np.exp(lg["eta"]) / area * 1e4   # mediana posterior de λ (la media exp(η + var/2) explota donde no hay datos)
fig, axs = plt.subplots(2, 2, figsize=(15, 16))
vmax = np.percentile(np.r_[lam_ipp, lam_lg], 99.5)
from matplotlib.colors import LogNorm
for ax, v, tit in [(axs[0, 0], lam_ipp, "Proceso de Poisson inhomogéneo: λ(s) solo con clima"),
                   (axs[0, 1], lam_lg, "LGCP: λ(s) con clima + campo espacial")]:
    im = ax.imshow(a_malla(v), extent=ext_b, cmap="magma_r", norm=LogNorm(vmin=max(np.nanmin(lam_lg), 1e-3), vmax=vmax))
    dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.4", linewidth=0.35)
    ax.scatter(todas.lon, todas.lat, s=5, c="#2ca02c", zorder=4)
    plt.colorbar(im, ax=ax, shrink=0.55, label="Plantas por 10 000 km²"); formato_mapa(ax, tit, ejes=False, extension=EXT_COLOMBIA)
lim = np.abs(lg["S"]).max()
im = axs[1, 0].imshow(a_malla(lg["S"]), extent=ext_b, cmap="RdBu_r", vmin=-lim, vmax=lim)
plt.colorbar(im, ax=axs[1, 0], shrink=0.55, label="S(s)")
im = axs[1, 1].imshow(a_malla(lg["sd_S"]), extent=ext_b, cmap="Purples", vmax=np.percentile(lg["sd_S"], 98))
plt.colorbar(im, ax=axs[1, 1], shrink=0.55, label="Desv. est. de S(s)")
for ax, tit in [(axs[1, 0], "Campo latente S(s): lo que el clima no explica"), (axs[1, 1], "Incertidumbre del campo")]:
    dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.4", linewidth=0.35)
    ax.scatter(todas.lon, todas.lat, s=4, c="k", zorder=4)
    formato_mapa(ax, tit, ejes=False, extension=EXT_COLOMBIA)
plt.tight_layout(); guardar_figura(fig, FIG / "intensidad_ipp_lgcp.png"); plt.show()
guardar_geotiff(RAS / "lgcp_intensidad.tif", a_malla(lam_lg), tr_b)
guardar_geotiff(RAS / "lgcp_campo_latente.tif", a_malla(lg["S"]), tr_b)

# %% [markdown]
# ## 6. Ajuste: conteos observados frente a esperados por departamento

# %%
dep_celda = puntos_en_poligonos(lon_b[celda], lat_b[celda], geo_dep)
nom_dep = np.array([dep["shapeName"].iloc[i] if i >= 0 else "—" for i in dep_celda])
tab = pd.DataFrame({"Departamento": nom_dep, "Observadas": conteo, "Esperadas IPP": ipp.fittedvalues,
                    "Esperadas LGCP": np.exp(lg["eta"])}).groupby("Departamento").sum()
tab = tab[tab["Observadas"] > 0].sort_values("Observadas", ascending=False)
print(tab.round(1).to_string())
err = {m: np.sqrt(np.mean((tab["Observadas"] - tab[m]) ** 2)) for m in ["Esperadas IPP", "Esperadas LGCP"]}
print(f"\nRMSE por departamento: IPP {err['Esperadas IPP']:.2f} | LGCP {err['Esperadas LGCP']:.2f}")
_ = texto_a_imagen("Plantas observadas y esperadas por departamento\n\n" + tab.round(1).to_string()
                   + f"\n\nRMSE: IPP {err['Esperadas IPP']:.2f} | LGCP {err['Esperadas LGCP']:.2f}", SAL / "16_observado_esperado.png")

# %% [markdown]
# ## 7. Conclusiones
# * Con el proceso de Poisson inhomogéneo la nubosidad baja la intensidad (−0,49 por SD, razón 0,62) y la radiación la sube (+0,30, razón 1,35), pero hay sobredispersión (Pearson χ²/gl = 2,8): las plantas se agrupan mucho más de lo que el clima predice. Por departamento el IPP falla mucho (Tolima: 23 observadas frente a 2 esperadas; Valle del Cauca 18 frente a 1).
# * El LGCP elige un campo con rango ≈ 350 km y desviación estándar grande (≈ 3 en escala log): el agrupamiento es regional. Con él la **nubosidad sigue siendo significativa** (−0,68, razón 0,50 por SD), pero el efecto de la **radiación desaparece** (0,06, IC −0,65 a 0,78): en el IPP la radiación estaba confundida con la ubicación de los focos de desarrollo.
# * El campo latente S(s) marca los focos que el clima no explica (Tolima, Valle del Cauca, Córdoba–Sucre, Cesar), asociados a red eléctrica, demanda, tierra disponible y políticas regionales, y el conteo esperado por departamento se acerca mucho más al observado.

# %%
comp.to_csv(SALIDA / "datos" / "lgcp_coeficientes.csv")
