# %% [markdown]
# # 14 · Interpolación espacial y kriging del factor de planta
#
# Capítulo «Kriging» (`14_Kriging`) del libro.
#
# El cuaderno 08 hizo kriging de los **residuos** del proceso gaussiano y encontró efecto pepita puro. Aquí se interpola la variable original, el **factor de planta medio**, que entre plantas tiene algo de autocorrelación (Moran I = 0,17 con KNN 5, p = 0,02), y se comparan los métodos del capítulo:
#
# | Método | Equivalente en Python |
# |---|---|
# | Vecino más cercano / polígonos de Voronoi | `scipy.interpolate.NearestNDInterpolator` |
# | Distancia inversa ponderada (IDW, p = 1, 2, 3) | — |
# | Interpolación lineal en triángulos de Delaunay | `scipy.interpolate.LinearNDInterpolator` |
# | Kriging ordinario (OK) | `pykrige.ok.OrdinaryKriging` |
# | Kriging universal con deriva externa (UK) | `pykrige.uk.UniversalKriging(drift_terms=["external_Z"])` |
# | Kriging de regresión (RK) | OLS + kriging ordinario de los residuos |
#
# Todos se evalúan con **validación cruzada dejando uno fuera** (RMSE, MAE, R², sesgo). Al final se muestra que el kriging ordinario y un **proceso gaussiano** con el kernel equivalente dan la misma predicción.

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree, Voronoi, Delaunay
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel

import contextlib, io
import skgstat as skg
from sklearn.linear_model import LinearRegression
from pykrige.ok import OrdinaryKriging
from pykrige.uk import UniversalKriging
from pykrige.rk import RegressionKriging

from herramientas_espaciales import *
from modelos_avanzados import interp_vecinos, texto_a_imagen

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "14_interpolacion"
SAL = SALIDA / "figuras" / "salidas"
RAS = SALIDA / "rasters"
for d in (FIG, SAL, RAS):
    d.mkdir(parents=True, exist_ok=True)
EXT = (-78, -70.2, 1.8, 12.3)
dep = leer_gpkg(PROC / "departamentos.gpkg")
geo_dep = dep.geometry.tolist()

pl = pd.read_csv(SALIDA / "datos" / "plantas.csv")
# Plantas en la misma ubicación (cabecera municipal): se promedian, porque el kriging no admite puntos repetidos
u = pl.groupby(["lon", "lat"]).agg(fp=("fp_medio", "mean"), n=("fp_medio", "size"), nub=("nub_anual", "mean"),
                                   rad=("rad_ideam", "mean"), pre=("precip_anual", "mean")).reset_index()
u["x"], u["y"] = proyectar_magna(u["lon"], u["lat"])
xy = u[["x", "y"]].values / 1000
z = u["fp"].values
print(f"{len(pl)} plantas en {len(u)} ubicaciones únicas | FP medio: media {z.mean():.4f}, desv. est. {z.std(ddof=1):.4f}")

# %% [markdown]
# ## 1. Datos y polígonos de Voronoi (vecino más cercano)

# %%
from matplotlib.collections import LineCollection
fig, axs = plt.subplots(1, 2, figsize=(14, 7.5))
for ax in axs:
    dibujar_poligonos(ax, geo_dep, facecolor="#f4f4f4", edgecolor="0.6", linewidth=0.3)
sc = axs[0].scatter(u.lon, u.lat, c=z, cmap="viridis", s=25 + 15 * u.n, edgecolor="k", linewidth=0.4, zorder=4)
plt.colorbar(sc, ax=axs[0], shrink=0.6, label="Factor de planta medio")
formato_mapa(axs[0], "Factor de planta medio por ubicación\n(tamaño: número de plantas)", extension=EXT)
vor = Voronoi(np.column_stack([u.lon, u.lat]))
segs = [vor.vertices[r] for r in vor.ridge_vertices if -1 not in r]
axs[1].add_collection(LineCollection(segs, colors="#c44e52", linewidths=0.6, zorder=3))
tri = Delaunay(np.column_stack([u.lon, u.lat]))
axs[1].triplot(u.lon, u.lat, tri.simplices, color="#4c72b0", lw=0.4, zorder=2)
axs[1].scatter(u.lon, u.lat, s=12, c="k", zorder=5)
formato_mapa(axs[1], "Polígonos de Voronoi (rojo) y triangulación de Delaunay (azul)", extension=EXT)
plt.tight_layout(); guardar_figura(fig, FIG / "voronoi_delaunay.png"); plt.show()

# %% [markdown]
# ## 2. Semivariograma experimental y modelos teóricos
# El semivariograma se calcula y se ajusta con `skgstat.Variogram` (12 clases hasta 600 km); sus parámetros pasan a los kriging de `pykrige`.

# %%
MODELOS = {"esferico": "spherical", "exponencial": "exponential", "gaussiano": "gaussian"}
N_CLASES, D_MAX = 12, 600     # 12 clases de distancia hasta 600 km (cerca de la mitad de la distancia máxima entre sitios)


def variograma(xy_, v_, modelo):
    """Semivariograma experimental y modelo ajustado con scikit-gstat (skgstat.Variogram)."""
    return skg.Variogram(xy_, v_, n_lags=N_CLASES, maxlag=D_MAX, model=modelo, use_nugget=True)


def parametros(V):
    """Parámetros de skgstat en el formato de variogram_parameters de pykrige. Los dos usan el rango efectivo
    (práctico) en el esférico y el exponencial; en el gaussiano skgstat escala la distancia con r/2 y pykrige con
    4r/7, así que el rango se convierte para que las dos curvas sean la misma."""
    d = V.describe()
    rango = d["effective_range"] * (7 / 8 if "gaussian" in str(d.get("model", "")) else 1)
    return {"psill": d["sill"], "range": rango, "nugget": d["nugget"]}


aj = {t_: variograma(xy, z, m_) for t_, m_ in MODELOS.items()}
V0 = aj["esferico"]
h, gam, npar = V0.bins, V0.experimental, V0.bin_count        # límite superior de cada clase, semivarianza, pares


def resumen_ajuste(V):
    d = V.describe()
    pred = V.fitted_model(V.bins)
    return {"nugget": d["nugget"], "meseta_parcial": d["sill"], "meseta": d["sill"] + d["nugget"], "rango": d["effective_range"],
            "R2": 1 - np.sum((V.experimental - pred) ** 2) / np.sum((V.experimental - V.experimental.mean()) ** 2)}


tab_v = pd.DataFrame({t_: resumen_ajuste(V) for t_, V in aj.items()}).T.astype(float)
tab_v["pepita / meseta"] = tab_v["nugget"] / tab_v["meseta"]
print(pd.DataFrame({"h (km, límite de la clase)": h, "semivarianza": gam, "pares": npar}).round(6).to_string(index=False))
print()
print(tab_v.to_string(float_format=lambda v: f"{v:.3g}"))
MOD = tab_v["R2"].idxmax()
vario = parametros(aj[MOD])
print(f"\nModelo seleccionado: {MOD} | pepita {tab_v.loc[MOD, 'nugget']:.2e}, meseta {tab_v.loc[MOD, 'meseta']:.2e}, rango {tab_v.loc[MOD, 'rango']:.0f} km")
_ = texto_a_imagen(f"Semivariograma del factor de planta medio ({len(u)} ubicaciones, skgstat)\n\n" + tab_v.to_string(float_format=lambda v: f"{v:.3g}")
                   + f"\n\nModelo seleccionado: {MOD}  (rango {tab_v.loc[MOD, 'rango']:.0f} km)", SAL / "14_variograma.png")
# Versión corta para la diapositiva: solo la tabla de los tres modelos y el seleccionado
_ = texto_a_imagen(tab_v.to_string(float_format=lambda v: f"{v:.3g}")
                   + f"\n\nModelo seleccionado: {MOD} | pepita {tab_v.loc[MOD, 'nugget']:.2e}, meseta {tab_v.loc[MOD, 'meseta']:.2e}, rango {tab_v.loc[MOD, 'rango']:.0f} km",
                   SAL / "14_variograma_modelos.png")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.scatter(h, gam, s=npar / npar.max() * 120 + 10, color="k", zorder=3, label="Experimental (tamaño = pares)")
hh = np.linspace(0, D_MAX * 1.03, 300)
for (t_, V), c in zip(aj.items(), ["#4c72b0", "#dd8452", "#55a868"]):
    ax.plot(hh, V.fitted_model(hh), color=c, lw=2.2 if t_ == MOD else 1.2,
            ls="-" if t_ == MOD else "--", label=f"{t_} (R² {tab_v.loc[t_, 'R2']:.2f}, rango {tab_v.loc[t_, 'rango']:.0f} km)")
ax.axhline(z.var(ddof=1), color="0.5", ls=":", label="Varianza de los datos")
ax.set_xlabel("Distancia (km)"); ax.set_ylabel("Semivarianza"); ax.set_title("Semivariograma del factor de planta medio"); ax.legend(fontsize=8); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "variograma_fp.png"); plt.show()

# %% [markdown]
# ## 3. Validación cruzada dejando uno fuera
# Deriva externa del UK y covariables del RK: nubosidad media anual y zona de radiación (las dos explicativas significativas del cuaderno 11).

# %%
F = u[["nub", "rad"]].values
n = len(z)

def loo(fun):
    p = np.empty(n)
    for i in range(n):
        m = np.arange(n) != i
        p[i] = fun(m, i)
    return p

def ok_pred(xy_tr, z_tr, xy_te, params, modelo=None):
    """Kriging ordinario de pykrige con un variograma dado; devuelve predicción y varianza."""
    ok = OrdinaryKriging(xy_tr[:, 0], xy_tr[:, 1], z_tr, variogram_model=modelo or MODELOS[MOD],
                         variogram_parameters=params, enable_plotting=False)
    zz, ss = ok.execute("points", xy_te[:, 0], xy_te[:, 1])
    return np.asarray(zz), np.asarray(ss)


def uk_pred(xy_tr, z_tr, F_tr, xy_te, F_te, params):
    """Kriging universal de pykrige con deriva especificada (nubosidad y radiación en cada punto)."""
    uk = UniversalKriging(xy_tr[:, 0], xy_tr[:, 1], z_tr, variogram_model=MODELOS[MOD], variogram_parameters=params,
                          drift_terms=["specified"], specified_drift=[F_tr[:, 0], F_tr[:, 1]], enable_plotting=False)
    zz, ss = uk.execute("points", xy_te[:, 0], xy_te[:, 1], specified_drift_arrays=[F_te[:, 0], F_te[:, 1]])
    return np.asarray(zz), np.asarray(ss)


def rk_ajustado(xy_tr, z_tr, F_tr):
    """pykrige.rk.RegressionKriging: regresión lineal sobre las covariables y kriging ordinario de sus residuos.
    El variograma de los residuos se ajusta con skgstat (como el resto del cuaderno) y se le pasa a pykrige."""
    reg = LinearRegression().fit(F_tr, z_tr)
    p_res = parametros(variograma(xy_tr, z_tr - reg.predict(F_tr), MODELOS[MOD]))
    rk = RegressionKriging(regression_model=LinearRegression(), method="ordinary", variogram_model=MODELOS[MOD],
                           variogram_parameters=p_res, n_closest_points=None, verbose=False)
    with contextlib.redirect_stdout(io.StringIO()):     # RegressionKriging imprime su avance
        rk.fit(F_tr, xy_tr, z_tr)
    return rk


def rk_predecir(xy_tr, z_tr, F_tr, xy_te, F_te):
    rk = rk_ajustado(xy_tr, z_tr, F_tr)
    with contextlib.redirect_stdout(io.StringIO()):
        return rk.predict(F_te, xy_te)


# Variograma de los residuos del OLS (para el kriging universal)
res_ols = z - np.column_stack([np.ones(n), F]) @ np.linalg.lstsq(np.column_stack([np.ones(n), F]), z, rcond=None)[0]
V_res = variograma(xy, res_ols, MODELOS[MOD])
vario_res = parametros(V_res)
d_res = V_res.describe()
print(f"Variograma de los residuos del OLS ({MOD}): pepita/meseta = {d_res['nugget'] / (d_res['sill'] + d_res['nugget']):.2f}, rango = {d_res['effective_range']:.0f} km")

cv = {
    "Media global": loo(lambda m, i: z[m].mean()),
    "Vecino más cercano (Voronoi)": loo(lambda m, i: interp_vecinos(xy[m], z[m], xy[i:i + 1], k=1)[0]),
    "IDW p=1 (k=10)": loo(lambda m, i: interp_vecinos(xy[m], z[m], xy[i:i + 1], k=10, potencia=1)[0]),
    "IDW p=2 (k=10)": loo(lambda m, i: interp_vecinos(xy[m], z[m], xy[i:i + 1], k=10, potencia=2)[0]),
    "IDW p=3 (k=10)": loo(lambda m, i: interp_vecinos(xy[m], z[m], xy[i:i + 1], k=10, potencia=3)[0]),
    "Delaunay lineal": loo(lambda m, i: LinearNDInterpolator(xy[m], z[m])(xy[i:i + 1])[0]),
    "OLS (nubosidad + radiación)": loo(lambda m, i: np.r_[1, F[i]] @ np.linalg.lstsq(np.column_stack([np.ones(m.sum()), F[m]]), z[m], rcond=None)[0]),
    f"Kriging ordinario ({MOD})": loo(lambda m, i: ok_pred(xy[m], z[m], xy[i:i + 1], vario)[0][0]),
    "Kriging universal (deriva externa)": loo(lambda m, i: uk_pred(xy[m], z[m], F[m], xy[i:i + 1], F[i:i + 1], vario_res)[0][0]),
    "Kriging de regresión (OLS + OK)": loo(lambda m, i: rk_predecir(xy[m], z[m], F[m], xy[i:i + 1], F[i:i + 1])[0]),
}
filas = []
for nom, p in cv.items():
    ok = np.isfinite(p)
    e = p[ok] - z[ok]
    filas.append({"Método": nom, "n evaluados": ok.sum(), "RMSE": np.sqrt(np.mean(e**2)), "MAE": np.mean(np.abs(e)),
                  "Sesgo": e.mean(), "R² (CV)": 1 - np.sum(e**2) / np.sum((z[ok] - z[ok].mean()) ** 2),
                  "r": np.nan if nom == "Media global" else np.corrcoef(p[ok], z[ok])[0, 1]})
tab_cv = pd.DataFrame(filas).set_index("Método").sort_values("RMSE")
print(tab_cv.round(5).to_string())
_ = texto_a_imagen("Validación cruzada dejando uno fuera — factor de planta medio\n(Delaunay solo evalúa puntos dentro de la envolvente convexa)\n\n" + tab_cv.round(5).to_string(),
                   SAL / "14_validacion_cruzada.png")

fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
c = ["#c44e52" if "riging" in i else "#4c72b0" for i in tab_cv.index]
axs[0].barh(tab_cv.index, tab_cv["RMSE"], color=c); axs[0].invert_yaxis(); axs[0].set_xlabel("RMSE (LOO)")
axs[0].axvline(tab_cv.loc["Media global", "RMSE"], color="k", ls="--", lw=0.8); axs[0].set_title("Error de validación cruzada (rojo: kriging)")
mejor = tab_cv.index[0]
axs[1].scatter(z, cv[mejor], color="#c44e52", s=30, edgecolor="k", linewidth=0.3, label=mejor)
axs[1].scatter(z, cv[f"Kriging ordinario ({MOD})"], color="#4c72b0", s=18, alpha=0.6, label="Kriging ordinario")
lo_, hi_ = z.min(), z.max(); axs[1].plot([lo_, hi_], [lo_, hi_], "k--", lw=0.8)
axs[1].set_xlabel("FP observado"); axs[1].set_ylabel("FP predicho (LOO)"); axs[1].legend(fontsize=8); axs[1].set_title("Observado vs predicho")
for a in axs: a.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "validacion_cruzada.png"); plt.show()

# %% [markdown]
# ## 4. Superficies interpoladas
# Se muestran las celdas de la malla de 0,05° a menos de 150 km de alguna planta (más lejos todos los métodos extrapolan).

# %%
S = np.load(SALIDA / "datos" / "superficies_malla_005.npz")
mask, tr = S["mascara"], tuple(S["transform"])
ny, nx = mask.shape
ext = (tr[0], tr[0] + tr[1] * nx, tr[2] + tr[3] * ny, tr[2])
nub_g = np.nanmean(S["nubosidad"], axis=0); rad_g = S["rad_ideam"]
xg, yg = proyectar_magna(S["lon"][mask], S["lat"][mask])
P = np.column_stack([xg, yg]) / 1000
dmin = cKDTree(xy).query(P)[0]
sel = (dmin <= 150) & np.isfinite(nub_g[mask]) & np.isfinite(rad_g[mask])
Ps, Fs = P[sel], np.column_stack([nub_g[mask][sel], rad_g[mask][sel]])
superf = {
    "Vecino más cercano": interp_vecinos(xy, z, Ps, k=1),
    "IDW p=2": interp_vecinos(xy, z, Ps, k=10, potencia=2),
    "Delaunay lineal": LinearNDInterpolator(xy, z)(Ps),
}
ok_p, ok_v = ok_pred(xy, z, Ps, vario)
superf[f"Kriging ordinario ({MOD})"] = ok_p
uk_p, uk_v = uk_pred(xy, z, F, Ps, Fs, vario_res)
superf["Kriging universal (deriva externa)"] = uk_p
rk_p = rk_predecir(xy, z, F, Ps, Fs)
superf["Kriging de regresión"] = rk_p

def a_malla(v):
    g = np.full(mask.shape, np.nan); t = np.full(mask.sum(), np.nan); t[sel] = v; g[mask] = t
    return g

vmin, vmax = np.percentile(z, [2, 98])
fig, axs = plt.subplots(2, 4, figsize=(24, 13))
for ax, (nom, v) in zip(axs.ravel()[:6], superf.items()):
    im = ax.imshow(a_malla(v), extent=ext, cmap="viridis", vmin=vmin, vmax=vmax)
    dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.3", linewidth=0.3)
    ax.scatter(u.lon, u.lat, c=z, cmap="viridis", vmin=vmin, vmax=vmax, s=18, edgecolor="w", linewidth=0.5, zorder=4)
    rmse = tab_cv.loc[[i for i in tab_cv.index if i.startswith(nom.split(" (")[0])][0], "RMSE"]
    formato_mapa(ax, f"{nom}\nRMSE LOO = {rmse:.4f}", ejes=False, extension=EXT); ax.title.set_fontsize(10)
plt.colorbar(im, ax=axs[0, :].tolist(), shrink=0.6, label="Factor de planta medio")
for ax, (v, tit) in zip(axs[1, 2:], [(np.sqrt(np.maximum(ok_v, 0)), "Desv. estándar del kriging ordinario"),
                                       (np.sqrt(np.maximum(uk_v, 0)), "Desv. estándar del kriging universal")]):
    im2 = ax.imshow(a_malla(v), extent=ext, cmap="Purples")
    dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.3", linewidth=0.3)
    ax.scatter(u.lon, u.lat, s=8, c="k", zorder=4)
    plt.colorbar(im2, ax=ax, shrink=0.6); formato_mapa(ax, tit, ejes=False, extension=EXT); ax.title.set_fontsize(10)
guardar_figura(fig, FIG / "superficies_interpoladas.png"); plt.show()
guardar_geotiff(RAS / "fp_kriging_ordinario.tif", a_malla(ok_p), tr)
guardar_geotiff(RAS / "fp_kriging_universal.tif", a_malla(uk_p), tr)

# %% [markdown]
# ## 5. Equivalencia entre kriging y proceso gaussiano
# Un proceso gaussiano con kernel `C·Matern(ν=0.5) + White` (ν = 0,5 es el modelo exponencial) y media constante es un kriging: la meseta parcial es C, la pepita es el ruido blanco y el rango práctico del variograma exponencial es 3 × la escala de longitud. Se ajusta el GP maximizando la verosimilitud y se compara con el kriging ordinario hecho con esos mismos parámetros.

# %%
zc = z - z.mean()
kern = ConstantKernel(zc.var(), (1e-8, 1)) * Matern(length_scale=100, length_scale_bounds=(5, 3000), nu=0.5) + WhiteKernel(zc.var() / 2, (1e-10, 1))
gp = GaussianProcessRegressor(kern, normalize_y=False, n_restarts_optimizer=5, random_state=0).fit(xy, zc)
k_ = gp.kernel_
C_, L_, N_ = k_.k1.k1.constant_value, k_.k1.k2.length_scale, k_.k2.noise_level
vario_gp = {"psill": C_, "range": 3 * L_, "nugget": N_}   # pykrige: el rango del exponencial es el práctico (3 × escala)
print(f"GP ajustado: {k_}")
print(f"Variograma equivalente: pepita = {N_:.2e}, meseta parcial = {C_:.2e}, rango práctico = {3 * L_:.0f} km")
gp_p = gp.predict(Ps) + z.mean()
okgp_p, _ = ok_pred(xy, z, Ps, vario_gp, "exponential")
dif = gp_p - okgp_p
print(f"Diferencia GP − kriging ordinario en {len(Ps):,} celdas: media {dif.mean():.2e}, máx |dif| {np.abs(dif).max():.2e} "
      f"(r = {np.corrcoef(gp_p, okgp_p)[0, 1]:.4f}). La pequeña diferencia viene de que el GP usa la media muestral fija y el OK la estima.")
fig, axs = plt.subplots(1, 3, figsize=(19, 6.5))
for ax, v, tit in [(axs[0], gp_p, "Proceso gaussiano (sklearn)"), (axs[1], okgp_p, "Kriging ordinario con los parámetros del GP")]:
    im = ax.imshow(a_malla(v), extent=ext, cmap="viridis", vmin=vmin, vmax=vmax)
    dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.3", linewidth=0.3)
    plt.colorbar(im, ax=ax, shrink=0.6); formato_mapa(ax, tit, ejes=False, extension=EXT)
axs[2].scatter(okgp_p, gp_p, s=2, alpha=0.3, color="#4c72b0"); axs[2].plot([vmin, vmax], [vmin, vmax], "k--", lw=0.8)
axs[2].set_xlabel("Kriging ordinario"); axs[2].set_ylabel("Proceso gaussiano"); axs[2].set_title("Celda por celda"); axs[2].grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "gp_vs_kriging.png"); plt.show()

# %% [markdown]
# ## 6. Conclusiones
# * Al promediar las plantas que comparten ubicación (74 plantas → 56 sitios) el semivariograma del FP medio es casi plano: pepita / meseta ≈ 0,89 con rango de unos 170 km. La autocorrelación que daba Moran venía sobre todo de plantas en el mismo municipio; entre sitios distintos la estructura espacial es débil.
# * Por eso los métodos puramente espaciales no mejoran a la media global (RMSE LOO 0,0263): el kriging ordinario queda en 0,0257 (R² 0,01), IDW p = 1 en 0,0256 y el vecino más cercano empeora (0,0315).
# * Lo que reduce el error es usar el clima: OLS con nubosidad y radiación 0,0237 y **kriging universal / de regresión 0,0231 (R² CV 0,20)**. Los residuos del OLS sí tienen una estructura corta (pepita/meseta 0,39, rango ≈ 20 km) que el kriging aprovecha un poco.
# * El GP de sklearn con kernel exponencial y el kriging ordinario con los mismos parámetros dan la misma superficie (r = 0,9995; la diferencia constante de 7·10⁻⁴ es la media, que el GP fija y el OK estima): **kriging y proceso gaussiano son el mismo modelo**.

# %%
tab_cv.to_csv(SALIDA / "datos" / "interpolacion_validacion_cruzada.csv")
