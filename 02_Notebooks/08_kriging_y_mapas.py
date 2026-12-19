# %% [markdown]
# # 08 · Kriging de residuos y mapas de predicción
#
# Kriging de residuos y mapas de probabilidad.
#
# 1. **Semivariograma de los residuos** del proceso gaussiano (promedio por planta) y **kriging ordinario**, para ver si queda estructura espacial que el modelo no explicó.
# 2. **Aplicación del modelo a las superficies** (malla de 0,05° ≈ 5 km) de nubosidad, precipitación y radiación para cada mes del año:
#    * mapa de **probabilidad de mes de bajo rendimiento** (mensual y media anual) y su clasificación,
#    * número de meses al año con probabilidad por encima del umbral,
#    * mapa de **incertidumbre** (desviación estándar posterior de la función latente),
#    * **área de aplicabilidad** del modelo (dónde el clima se parece al de las plantas y dónde el modelo extrapola),
#    * con el GP de regresión: **caída esperada del factor de planta en el peor mes** y mes en que ocurre.
#
# Los rásteres se guardan como GeoTIFF en `resultados/analisis_espacial/rasters/` para abrirlos en QGIS o ArcGIS.

# %%
import warnings
warnings.filterwarnings("ignore")
import pickle, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from herramientas_espaciales import *

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "08_mapas"
RAS = SALIDA / "rasters"
FIG.mkdir(parents=True, exist_ok=True); RAS.mkdir(parents=True, exist_ok=True)

pred = pd.read_csv(SALIDA / "datos" / "gp_predicciones.csv")
with open(SALIDA / "datos" / "modelos_gp.pkl", "rb") as f:
    M = pickle.load(f)
gpc, gpr, VARS, media, desv, U = M["gpc"], M["gpr"], M["vars"], M["media"], M["desv"], M["umbral"]
dep = leer_gpkg(RAIZ / "datos" / "procesados" / "departamentos.gpkg")
geo_dep = dep.geometry.tolist()
print(f"Kernel: {M['kernel']} → {gpc.kernel_} | umbral de Youden = {U:.3f}")

# %% [markdown]
# ## 1. Residuos del proceso gaussiano
# Residuo = observado (0/1) − probabilidad predicha, promediado por planta. Las plantas que comparten coordenadas (ubicadas en la cabecera municipal) se agrupan en un solo punto, ponderando por su número de meses, para que el kriging no tenga puntos repetidos.

# %%
res = pred.groupby(["lon", "lat"]).agg(residuo=("residuo_gp", "mean"), n=("residuo_gp", "size"), plantas=("codigo_xm", "nunique")).reset_index()
res["x"], res["y"] = proyectar_magna(res["lon"], res["lat"])
xy_km = res[["x", "y"]].values / 1000
print(f"{len(res)} ubicaciones únicas ({pred.codigo_xm.nunique()} plantas) | residuo medio {res.residuo.mean():.4f}, desv. est. {res.residuo.std():.4f}")
w5 = pesos_knn(res[["x", "y"]].values, k=5); w5.transform = "R"
mi = moran(res["residuo"].values, w5)
print(f"Moran de los residuos medios: I = {mi['I']:.3f}, p = {mi['p_sim']:.3f}")

fig, ax = plt.subplots(figsize=(7, 8))
dibujar_poligonos(ax, geo_dep, facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.4)
lim = np.abs(res.residuo).max()
sc = ax.scatter(res.lon, res.lat, c=res.residuo, cmap="RdBu_r", vmin=-lim, vmax=lim, s=15 + 2 * res.n, edgecolor="k", linewidth=0.4, zorder=3)
plt.colorbar(sc, ax=ax, shrink=0.6, label="Residuo medio (observado − predicho)")
formato_mapa(ax, "Distribución espacial de los residuos del GP\n(rojo: más meses bajos de lo predicho)", extension=(-78, -70.2, 1.8, 12.3))
guardar_figura(fig, FIG / "residuos_gp.png"); plt.show()

# %% [markdown]
# ## 2. Semivariograma de los residuos

# %%
h, gam, npar = semivariograma_empirico(xy_km, res["residuo"].values, n_clases=14, d_max=600)
ajustes = {t: ajustar_variograma(h, gam, npar, t) for t in ["esferico", "exponencial", "gaussiano"]}
tab_v = pd.DataFrame(ajustes).T[["nugget", "meseta_parcial", "meseta", "rango", "R2"]].astype(float)
tab_v["Nugget / meseta"] = tab_v["nugget"] / tab_v["meseta"]
MODELO_V = tab_v["R2"].idxmax()
vario = ajustes[MODELO_V]
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.scatter(h, gam, s=npar / npar.max() * 120 + 15, color="k", zorder=3, label="Semivarianza experimental (tamaño: n.º de pares)")
hh = np.linspace(0, 600, 300)
for t, c in zip(ajustes, ["#c44e52", "#4c72b0", "#55a868"]):
    a = ajustes[t]
    ax.plot(hh, modelo_variograma(hh, a["nugget"], a["meseta_parcial"], a["rango"], t), color=c, lw=2 if t == MODELO_V else 1.2,
            ls="-" if t == MODELO_V else "--", label=f"{t.capitalize()} (R² = {a['R2']:.2f}, rango = {a['rango']:.0f} km)")
ax.axhline(res["residuo"].var(), color="0.5", ls=":", label="Varianza de los residuos")
ax.set_xlabel("Distancia (km)"); ax.set_ylabel("Semivarianza γ(h)"); ax.set_title("Semivariograma de los residuos del proceso gaussiano")
ax.legend(fontsize=8); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "semivariograma_residuos.png"); plt.show()
print("Modelo seleccionado:", MODELO_V)
tab_v.round(5)

# %% [markdown]
# Si la semivarianza experimental no crece con la distancia (curva plana alrededor de la varianza de los residuos), el semivariograma es un **efecto pepita puro**: los residuos de plantas cercanas no se parecen más que los de plantas lejanas. Eso quiere decir que la estructura espacial del fenómeno ya quedó recogida por las covariables (nubosidad, precipitación y radiación), y que el kriging de los residuos solo devuelve, en esencia, su media.
#
# ### 2.1 Validación cruzada del kriging (dejando uno fuera)

# %%
cv_k = validacion_cruzada_kriging(xy_km, res["residuo"].values, vario)
err = res["residuo"].values - cv_k
r_cv = np.corrcoef(res["residuo"], cv_k)[0, 1]
print(f"Kriging LOO: RMSE = {np.sqrt(np.mean(err ** 2)):.4f} (desv. est. de los residuos = {res.residuo.std():.4f}) | correlación obs-pred = {r_cv:.3f}")
print("El RMSE es igual a la desviación estándar de los residuos: el kriging no mejora a la media. Con un efecto pepita puro la predicción")
print("en cada punto es la media de los demás puntos, por eso la correlación sale −1. Conclusión: no queda estructura espacial residual.")

# %% [markdown]
# ### 2.2 Coherencia espacial mes a mes antes y después del modelo
# En el notebook 03 se vio que, en la mayoría de los meses, plantas vecinas tienen anomalías parecidas de factor de planta. Aquí se repite el Moran mensual (KNN k = 5) para el factor de planta relativo observado y para los residuos del GP de regresión: si el modelo captura el clima regional, la autocorrelación debe bajar.

# %%
pm_ = pd.read_csv(SALIDA / "datos" / "plantas_mes.csv")[["codigo_xm", "mes"]].merge(pred, on=["codigo_xm", "mes"])
pm_["res_fp"] = pm_["fp_relativo"] - pm_["fp_rel_gp"]
pm_["x"], pm_["y"] = proyectar_magna(pm_["lon"], pm_["lat"])
filas = []
for mes, d in pm_.groupby("mes"):
    if len(d) < 25:
        continue
    wm = pesos_knn(d[["x", "y"]].values, k=5); wm.transform = "R"
    a, b = moran(d["fp_relativo"].values, wm, permutaciones=499), moran(d["res_fp"].values, wm, permutaciones=499)
    filas.append({"mes": mes, "I FP relativo": a["I"], "p FP": a["p_sim"], "I residuos": b["I"], "p residuos": b["p_sim"]})
mm = pd.DataFrame(filas)
fig, ax = plt.subplots(figsize=(14, 4))
t = pd.to_datetime(mm.mes)
ax.bar(t - pd.Timedelta(days=7), mm["I FP relativo"], width=13, color="#c44e52", label="FP relativo observado")
ax.bar(t + pd.Timedelta(days=7), mm["I residuos"], width=13, color="#4c72b0", label="Residuos del GP de regresión")
ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("I de Moran mensual"); ax.legend(); ax.grid(True, ls="--", alpha=0.4)
ax.set_title("Autocorrelación espacial mensual antes y después del modelo")
plt.tight_layout(); guardar_figura(fig, FIG / "moran_mensual_residuos.png"); plt.show()
print(f"Meses con autocorrelación significativa (p ≤ 0,05, I > 0): FP relativo {((mm['p FP'] <= 0.05) & (mm['I FP relativo'] > 0)).sum()} de {len(mm)} | residuos {((mm['p residuos'] <= 0.05) & (mm['I residuos'] > 0)).sum()} de {len(mm)}")
print(f"I mediano: FP relativo {mm['I FP relativo'].median():.3f} → residuos {mm['I residuos'].median():.3f}")

# %% [markdown]
# ### 2.3 Superficie de residuos por kriging ordinario
# Solo se muestra donde hay plantas a menos de una vez el rango del variograma (más allá el kriging devuelve la media).

# %%
S = np.load(SALIDA / "datos" / "superficies_malla_005.npz")
mask, tr = S["mascara"], tuple(S["transform"])
LON, LAT = S["lon"], S["lat"]
ny, nx = mask.shape
ext = (tr[0], tr[0] + tr[1] * nx, tr[2] + tr[3] * ny, tr[2])
xg, yg = proyectar_magna(LON[mask], LAT[mask])
P = np.column_stack([xg, yg]) / 1000
from scipy.spatial import cKDTree
d_min = cKDTree(xy_km).query(P)[0]
k_pred, k_var = kriging_ordinario(xy_km, res["residuo"].values, P, vario)
krig = np.full(mask.shape, np.nan); krig[mask] = np.where(d_min <= vario["rango"], k_pred, np.nan)
krig_sd = np.full(mask.shape, np.nan); krig_sd[mask] = np.where(d_min <= vario["rango"], np.sqrt(np.maximum(k_var, 0)), np.nan)
fig, axs = plt.subplots(1, 2, figsize=(14, 7.5))
lim = np.nanmax(np.abs(krig))
im = axs[0].imshow(krig, extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim)
plt.colorbar(im, ax=axs[0], shrink=0.6, label="Residuo interpolado")
im2 = axs[1].imshow(krig_sd, extent=ext, cmap="Purples")
plt.colorbar(im2, ax=axs[1], shrink=0.6, label="Desviación estándar del kriging")
for ax, tit in zip(axs, [f"Kriging ordinario de los residuos ({MODELO_V})", "Incertidumbre del kriging"]):
    dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.4", linewidth=0.4)
    ax.scatter(res.lon, res.lat, s=8, color="k", zorder=3)
    formato_mapa(ax, tit, extension=EXT_COLOMBIA)
plt.tight_layout(); guardar_figura(fig, FIG / "kriging_residuos.png"); plt.show()
guardar_geotiff(RAS / "kriging_residuos_gp.tif", krig, tr)

# %% [markdown]
# ## 3. Aplicación del proceso gaussiano a las superficies
# Para cada mes se construyen las mismas seis covariables en cada celda de la malla y se estandarizan con la media y desviación de los datos de calibración.

# %%
nub, pre, rad, Ra = S["nubosidad"], S["precip"], S["rad_ideam"], S["Ra"]
nub_anual = np.nanmean(nub, axis=0); pre_anual = np.nansum(pre, axis=0); Ra_media = np.nanmean(Ra, axis=0)
ok = mask & np.isfinite(nub_anual) & np.isfinite(rad) & np.isfinite(pre_anual) & (pre_anual > 0)
print(f"Celdas con todas las covariables: {ok.sum():,}")
X_tr_ref = ((pd.read_csv(SALIDA / "datos" / "plantas_mes.csv")[VARS] - media) / desv).values
lo, hi = X_tr_ref.min(axis=0), X_tr_ref.max(axis=0)

PROB = np.full((12,) + mask.shape, np.nan); SD = np.full_like(PROB, np.nan); FPR = np.full_like(PROB, np.nan)
EXTRA = np.zeros(mask.shape, dtype=int)
t0 = time.time()
for m in range(12):
    F = np.column_stack([
        (nub[m] - nub_anual)[ok], (pre[m] - pre_anual / 12)[ok], (Ra[m] - Ra_media)[ok],
        nub_anual[ok], pre_anual[ok], rad[ok]])
    Z = (F - media.values) / desv.values
    fuera = ((Z < lo) | (Z > hi)).any(axis=1)
    EXTRA[ok] += fuera
    p_m = np.empty(len(Z)); sd_m = np.empty(len(Z)); fp_m = np.empty(len(Z))
    for s in range(0, len(Z), 8000):
        b = Z[s:s + 8000]
        mu_l, var_l = latente_gpc(gpc, b)
        # Probabilidad promediando la sigmoide sobre la incertidumbre latente (aproximación probit, como sklearn)
        p_m[s:s + 8000] = 1 / (1 + np.exp(-mu_l / np.sqrt(1 + np.pi * var_l / 8)))
        sd_m[s:s + 8000] = np.sqrt(var_l)
        fp_m[s:s + 8000] = gpr.predict(b)
    PROB[m][ok], SD[m][ok], FPR[m][ok] = p_m, sd_m, fp_m
    print(f"  mes {m + 1:2d}: P media = {p_m.mean():.3f} | {time.time() - t0:.0f} s")
p_anual = np.nanmean(PROB, axis=0)
sd_anual = np.nanmean(SD, axis=0)
meses_riesgo = np.where(ok, (PROB >= U).sum(axis=0), np.nan)
fp_min = np.nanmin(FPR, axis=0)
mes_min = np.where(ok, np.nanargmin(np.where(np.isfinite(FPR), FPR, np.inf), axis=0) + 1, np.nan)
extrapola = np.where(ok, EXTRA > 0, False)
print(f"Celdas con alguna covariable fuera del rango de las plantas en al menos un mes: {100 * extrapola[ok].mean():.1f} %")

# Área de aplicabilidad (Meyer y Pebesma, 2021): índice de disimilitud (DI) en el espacio de las covariables
# climáticas fijas (nubosidad anual, precipitación anual, radiación IDEAM). DI = distancia al clima de la planta más
# parecida / distancia media entre plantas. Umbral: bigote superior (Q3 + 1,5 RIC) del DI de cada planta respecto a las demás.
from scipy.spatial import cKDTree
pl_ = pd.read_csv(SALIDA / "datos" / "plantas.csv")
est = ["nub_anual", "precip_anual", "rad_ideam"]
Zp = ((pl_[est] - media[est]) / desv[est]).drop_duplicates().values
d_med = np.mean([np.linalg.norm(a - b) for i, a in enumerate(Zp) for b in Zp[i + 1:]])
di_tr = cKDTree(Zp).query(Zp, k=2)[0][:, 1] / d_med
q1, q3 = np.percentile(di_tr, [25, 75]); UMBRAL_DI = q3 + 1.5 * (q3 - q1)
Zg = (np.column_stack([nub_anual[ok], pre_anual[ok], rad[ok]]) - media[est].values) / desv[est].values
DI = np.full(mask.shape, np.nan); DI[ok] = cKDTree(Zp).query(Zg)[0] / d_med
fuera_aoa = ok & ((DI > UMBRAL_DI) | extrapola)
print(f"Umbral del índice de disimilitud = {UMBRAL_DI:.3f} | territorio fuera del área de aplicabilidad: {100 * fuera_aoa[ok].mean():.1f} %")

# Verificación: la probabilidad aproximada coincide con predict_proba de sklearn en los datos
X_pts = ((pd.read_csv(SALIDA / "datos" / "plantas_mes.csv")[VARS] - media) / desv).values[:500]
mu_c, var_c = latente_gpc(gpc, X_pts)
print(f"Diferencia máxima con predict_proba: {np.abs(1 / (1 + np.exp(-mu_c / np.sqrt(1 + np.pi * var_c / 8))) - gpc.predict_proba(X_pts)[:, 1]).max():.4f}")

# %% [markdown]
# ### 3.1 Probabilidad mensual de un mes de bajo rendimiento

# %%
MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"]
plantas = pd.read_csv(SALIDA / "datos" / "plantas.csv")
vmax = np.nanpercentile(PROB, 99)
fig, axs = plt.subplots(3, 4, figsize=(17, 17))
for m, ax in enumerate(axs.ravel()):
    im = ax.imshow(PROB[m], extent=ext, cmap="magma_r", vmin=0, vmax=vmax)
    dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.4", linewidth=0.3)
    ax.scatter(plantas.lon, plantas.lat, s=3, color="#1f77b4", zorder=3)
    formato_mapa(ax, MESES[m], ejes=False, extension=EXT_COLOMBIA)
fig.colorbar(im, ax=axs, shrink=0.4, label="Probabilidad de mes de bajo rendimiento", location="bottom", pad=0.02)
fig.suptitle("Probabilidad mensual de bajo rendimiento según el proceso gaussiano", fontsize=15, fontweight="bold", y=0.92)
guardar_figura(fig, FIG / "probabilidad_mensual.png"); plt.show()

# %% [markdown]
# ### 3.2 Probabilidad media anual, clases y meses en riesgo
# Como solo 9,5 % de los meses observados son de bajo rendimiento, las probabilidades son bajas en términos absolutos. Las clases se definen respecto a esa tasa base:
#
# | Clase | Probabilidad media anual |
# |---|---|
# | Muy baja | < 0,05 |
# | Baja | 0,05 – 0,08 |
# | Media | 0,08 – 0,11 (alrededor de la tasa base) |
# | Alta | 0,11 – 0,15 |
# | Muy alta | > 0,15 |

# %%
bordes = [0, 0.05, 0.08, 0.11, 0.15, 1.0]
clases = ["Muy baja", "Baja", "Media", "Alta", "Muy alta"]
cmap_c = ListedColormap(["#1a9641", "#a6d96a", "#ffffbf", "#fdae61", "#d7191c"])
norm_c = BoundaryNorm(bordes, cmap_c.N)
fig, axs = plt.subplots(1, 3, figsize=(19, 8))
im = axs[0].imshow(p_anual, extent=ext, cmap="magma_r", vmin=0, vmax=np.nanpercentile(p_anual, 99))
plt.colorbar(im, ax=axs[0], shrink=0.6, label="Probabilidad media anual")
dentro = ok & ~fuera_aoa
axs[1].imshow(np.where(dentro, p_anual, np.nan), extent=ext, cmap=cmap_c, norm=norm_c)
axs[1].imshow(np.where(fuera_aoa, 1.0, np.nan), extent=ext, cmap=ListedColormap(["0.72"]))
axs[1].legend(handles=[Patch(facecolor=cmap_c(i), edgecolor="0.4", label=f"{c} ({100 * np.mean((p_anual[dentro] >= bordes[i]) & (p_anual[dentro] < bordes[i + 1])):.0f} %)") for i, c in enumerate(clases)]
              + [Patch(facecolor="0.72", edgecolor="0.4", label="Fuera del área de aplicabilidad")],
              loc="lower left", fontsize=9, title="Clase (% del área de aplicabilidad)")
cm3 = plt.get_cmap("YlOrRd", 13)
im3 = axs[2].imshow(np.where(dentro, meses_riesgo, np.nan), extent=ext, cmap=cm3, vmin=-0.5, vmax=12.5)
axs[2].imshow(np.where(fuera_aoa, 1.0, np.nan), extent=ext, cmap=ListedColormap(["0.72"]))
plt.colorbar(im3, ax=axs[2], shrink=0.6, label="Meses al año", ticks=range(0, 13))
for ax, tit in zip(axs, ["Probabilidad media anual de un mes de bajo rendimiento", "Clases de probabilidad (área de aplicabilidad)",
                         f"Meses al año con probabilidad ≥ umbral ({U:.2f})"]):
    dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.35", linewidth=0.4)
    ax.scatter(plantas.lon, plantas.lat, s=5, color="#1f77b4", zorder=3)
    formato_mapa(ax, tit, extension=EXT_COLOMBIA)
flecha_norte(axs[1])
plt.tight_layout(); guardar_figura(fig, FIG / "probabilidad_anual_clases.png"); plt.show()
tab_c = pd.Series({c: 100 * np.mean((p_anual[dentro] >= bordes[i]) & (p_anual[dentro] < bordes[i + 1])) for i, c in enumerate(clases)}, name="% del área de aplicabilidad")
tab_c.round(1).to_frame()

# %% [markdown]
# ### 3.3 Incertidumbre y área de aplicabilidad
# La desviación estándar posterior de la función latente es baja donde hay plantas con combinaciones de clima parecidas y se acerca a la amplitud a priori del kernel (σ_f) donde el modelo no tiene datos de respaldo.
#
# Además se calcula el **área de aplicabilidad** del modelo (Meyer y Pebesma, 2021): una celda queda fuera si su clima (nubosidad anual, precipitación anual, radiación) se parece menos a cualquier planta de lo que las plantas se parecen entre sí, o si alguna covariable mensual cae fuera del rango observado. Allí (Amazonia, Pacífico, cordilleras altas) las predicciones son extrapolaciones y no deben interpretarse.

# %%
sigma_f = np.sqrt(np.exp(gpc.kernel_.theta[0]))
fig, axs = plt.subplots(1, 2, figsize=(14, 8))
im = axs[0].imshow(sd_anual, extent=ext, cmap="viridis", vmin=np.nanmin(sd_anual), vmax=sigma_f)
plt.colorbar(im, ax=axs[0], shrink=0.6, label=f"Desv. est. posterior de f(x) (σ_f a priori = {sigma_f:.2f})")
im_di = axs[1].imshow(np.where(ok, DI, np.nan), extent=ext, cmap="cividis_r", vmin=0, vmax=np.nanpercentile(DI, 98))
plt.colorbar(im_di, ax=axs[1], shrink=0.6, label="Índice de disimilitud climática (DI)")
axs[1].contour(LON, LAT, np.where(ok, fuera_aoa.astype(float), np.nan), levels=[0.5], colors="#d62728", linewidths=0.9)
axs[1].legend(handles=[plt.Line2D([], [], color="#d62728", label=f"Límite del área de aplicabilidad (DI = {UMBRAL_DI:.2f})")] +
              [], loc="lower left", fontsize=8)
for ax, tit in zip(axs, ["Incertidumbre posterior del proceso gaussiano", "Disimilitud climática respecto a las plantas"]):
    dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.35", linewidth=0.4)
    ax.scatter(plantas.lon, plantas.lat, s=5, color="#d62728", zorder=3)
    formato_mapa(ax, tit, extension=EXT_COLOMBIA)
plt.tight_layout(); guardar_figura(fig, FIG / "incertidumbre_extrapolacion.png"); plt.show()

# %% [markdown]
# ### 3.4 Caída esperada del factor de planta en el peor mes (GP de regresión)
# El GP de regresión predice el factor de planta relativo de cada mes (1 = mes típico de la planta). El mapa muestra el valor del mes más desfavorable y en qué mes ocurre. Ejemplo: 0,85 significa que en el peor mes una planta produciría ~15 % menos que en un mes típico.

# %%
fig, axs = plt.subplots(1, 2, figsize=(15, 8))
im = axs[0].imshow(np.where(ok & ~fuera_aoa, fp_min, np.nan), extent=ext, cmap="RdYlGn", vmin=np.nanpercentile(fp_min[ok & ~fuera_aoa], 1), vmax=1.0)
axs[0].imshow(np.where(fuera_aoa, 1.0, np.nan), extent=ext, cmap=ListedColormap(["0.75"]))
plt.colorbar(im, ax=axs[0], shrink=0.6, label="FP relativo del peor mes")
cm_m = ListedColormap(plt.get_cmap("tab20").colors[:12])
im2 = axs[1].imshow(np.where(ok & ~fuera_aoa, mes_min, np.nan), extent=ext, cmap=cm_m, vmin=0.5, vmax=12.5)
axs[1].imshow(np.where(fuera_aoa, 1.0, np.nan), extent=ext, cmap=ListedColormap(["0.75"]))
cb = plt.colorbar(im2, ax=axs[1], shrink=0.6, ticks=range(1, 13)); cb.ax.set_yticklabels(MESES)
for ax, tit in zip(axs, ["Factor de planta relativo esperado en el peor mes\n(gris: fuera del área de aplicabilidad)", "Mes de menor factor de planta esperado"]):
    dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.35", linewidth=0.4)
    ax.scatter(plantas.lon, plantas.lat, s=5, color="k", zorder=3)
    formato_mapa(ax, tit, extension=EXT_COLOMBIA)
plt.tight_layout(); guardar_figura(fig, FIG / "fp_peor_mes.png"); plt.show()

# %% [markdown]
# ### 3.5 Valores en las plantas por región

# %%
plantas["p_anual"] = muestrear_raster(p_anual, tr, plantas.lon, plantas.lat)
plantas["meses_riesgo"] = muestrear_raster(meses_riesgo, tr, plantas.lon, plantas.lat)
plantas["fp_peor_mes"] = muestrear_raster(fp_min, tr, plantas.lon, plantas.lat)
plantas["mes_peor"] = muestrear_raster(mes_min, tr, plantas.lon, plantas.lat)
resumen = plantas.groupby("departamento").agg(plantas=("codigo_xm", "size"), p_anual=("p_anual", "mean"), tasa_obs=("tasa_bajo", "mean"),
                                              meses_riesgo=("meses_riesgo", "mean"), fp_peor_mes=("fp_peor_mes", "mean"),
                                              mes_peor=("mes_peor", lambda s: MESES[int(s.mode().iat[0]) - 1] if s.notna().any() else "")).sort_values("p_anual", ascending=False)
v_ = plantas[["p_anual", "tasa_bajo"]].dropna()
print(f"Correlación entre probabilidad media predicha (mapa) y tasa observada por planta: {np.corrcoef(v_.p_anual, v_.tasa_bajo)[0, 1]:.3f} (n = {len(v_)})")
resumen.round(3)

# %% [markdown]
# ## 4. Guardar rásteres

# %%
guardar_geotiff(RAS / "probabilidad_bajo_rendimiento_anual.tif", np.where(ok, p_anual, np.nan), tr)
guardar_geotiff(RAS / "incertidumbre_sd_latente_anual.tif", np.where(ok, sd_anual, np.nan), tr)
guardar_geotiff(RAS / "meses_en_riesgo.tif", meses_riesgo, tr)
guardar_geotiff(RAS / "fp_relativo_peor_mes.tif", np.where(ok, fp_min, np.nan), tr)
guardar_geotiff(RAS / "mes_menor_fp.tif", mes_min, tr)
guardar_geotiff(RAS / "fuera_area_aplicabilidad.tif", np.where(ok, fuera_aoa.astype(float), np.nan), tr)
guardar_geotiff(RAS / "indice_disimilitud.tif", DI, tr)
for m in range(12):
    guardar_geotiff(RAS / f"probabilidad_bajo_rendimiento_mes_{m + 1:02d}.tif", PROB[m], tr)
plantas.to_csv(SALIDA / "datos" / "plantas_predicciones_mapa.csv", index=False)
tab_v.to_csv(SALIDA / "datos" / "variograma_residuos.csv")
print("Rásteres guardados en", RAS.resolve())
for f_ in sorted(RAS.iterdir())[:8]:
    print("  ", f_.name)
