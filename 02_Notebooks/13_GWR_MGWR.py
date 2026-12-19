# %% [markdown]
# # 13 · GWR y GWR multiescala (MGWR)
#
# Capítulo «GWR / MGWR» (`13_MGWR`) del libro, que usa el paquete `mgwr` de PySAL.
#
# * **GWR**: un modelo de regresión por cada ubicación, con los vecinos ponderados por un kernel bicuadrado adaptativo; un único ancho de banda para todas las variables.
# * **MGWR**: cada variable tiene **su propio ancho de banda**: una variable con ancho de banda grande actúa a escala regional (casi global) y una con ancho pequeño a escala local. Se ajusta por *backfitting*. Como pide `mgwr`, la respuesta y las explicativas se **estandarizan**.
#
# Se aplican a los dos problemas del trabajo:
# 1. **Anual** — factor de planta medio de las 74 plantas frente a nubosidad, precipitación y radiación medias.
# 2. **Estacional** — factor de planta relativo de las 1 929 plantas-mes frente a las anomalías de nubosidad, precipitación y radiación extraterrestre (Ra).
#
# Para cada uno: resumen `results.summary()`, mapas de coeficientes locales filtrados por significancia (con el t crítico corregido por pruebas múltiples, `filter_tvals`), prueba de Monte Carlo de variabilidad espacial (`spatial_variability`) y comparación OLS / GWR / MGWR.

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import statsmodels.api as sm
import libpysal
import esda
from mgwr.sel_bw import Sel_BW
from mgwr.gwr import GWR, MGWR

from herramientas_espaciales import *
from modelos_avanzados import texto_a_imagen

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "13_mgwr"
SAL = SALIDA / "figuras" / "salidas"
FIG.mkdir(parents=True, exist_ok=True); SAL.mkdir(parents=True, exist_ok=True)
EXT = (-78, -70.2, 1.8, 12.3)

dep = leer_gpkg(PROC / "departamentos.gpkg")
geo_dep = dep.geometry.tolist()
pl = pd.read_csv(SALIDA / "datos" / "plantas.csv")
pl["x"], pl["y"] = proyectar_magna(pl["lon"], pl["lat"])
pm = pd.read_csv(SALIDA / "datos" / "plantas_mes.csv")
pm["x"], pm["y"] = proyectar_magna(pm["lon"], pm["lat"])
est = lambda d: (d - d.mean()) / d.std()

def ols_aicc(y, X):
    """OLS global con statsmodels: AICc (fórmula de mgwr), R² y residuos."""
    r = sm.OLS(np.ravel(y), sm.add_constant(np.asarray(X, float))).fit()
    n, k = len(r.resid), len(r.params)
    aicc = -2 * r.llf + 2 * n * (k + 1) / (n - k - 2)
    return aicc, r.rsquared, r.resid


def ajustar_gwr(y, X, coords, nombres, **busqueda):
    sel = Sel_BW(coords, y, X, kernel="bisquare", fixed=False)
    bw = sel.search(criterion="AICc", **busqueda)
    res = GWR(coords, y, X, bw, kernel="bisquare", fixed=False, name_x=nombres).fit()
    return sel, bw, res


def ajustar_mgwr(y, X, coords, nombres, **busqueda):
    sel = Sel_BW(coords, y, X, multi=True, kernel="bisquare", fixed=False)
    sel.search(criterion="AICc", **busqueda)
    res = MGWR(coords, y, X, sel, kernel="bisquare", fixed=False, name_x=nombres).fit()
    return sel, res


def resumen_texto(res):
    """Texto de results.summary() de mgwr (la función imprime en pantalla)."""
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res.summary()
    return buf.getvalue()

# %% [markdown]
# # 1. Problema anual: 74 plantas

# %%
ya = est(pl[["fp_medio"]]).values
Xa = est(pl[["nub_anual", "precip_anual", "rad_ideam"]]).rename(columns={"nub_anual": "Nubosidad", "precip_anual": "Precipitacion", "rad_ideam": "Radiacion"})
nom_a = list(Xa.columns)
ca = pl[["x", "y"]].values / 1000
aicc_o, r2_o, res_o = ols_aicc(ya, Xa)
t0 = time.time()
sel_ga, bw_ga, g_a = ajustar_gwr(ya, Xa.values, ca, nom_a)
t_g = resumen_texto(g_a); print(t_g)
_ = texto_a_imagen(t_g, SAL / "13_gwr_anual.png")
print(f"\n[{time.time() - t0:.1f} s]")

# %%
t0 = time.time()
sel_ma, m_a = ajustar_mgwr(ya, Xa.values, ca, nom_a)
t_m = resumen_texto(m_a); print(t_m)
_ = texto_a_imagen(t_m, SAL / "13_mgwr_anual.png")
print(f"\n[{time.time() - t0:.1f} s]")

# %% [markdown]
# ### Prueba de Monte Carlo de variabilidad espacial (anual, `spatial_variability`, 99 iteraciones)
# p pequeño: el coeficiente cambia en el espacio más de lo que cambiaría si las ubicaciones fueran aleatorias.

# %%
NOMBRES = lambda nom: ["Intercept"] + nom
mc_a = pd.Series(g_a.spatial_variability(sel_ga, n_iters=99, seed=12345), index=NOMBRES(nom_a), name="p")
print(mc_a.round(3).to_string())

# %% [markdown]
# # 2. Problema estacional: 1 929 plantas-mes

# %%
ys = est(pm[["fp_relativo"]]).values
Xs = est(pm[["nub_anom", "pre_anom", "Ra_anom"]]).rename(columns={"nub_anom": "Anom_nubosidad", "pre_anom": "Anom_precip", "Ra_anom": "Anom_Ra"})
nom_s = list(Xs.columns)
cs = pm[["x", "y"]].values / 1000
# Varias plantas comparten la coordenada de su municipio, y cada una aporta varios meses. Con kernel adaptativo,
# mgwr define el ancho como la distancia al vecino número bw: si bw no supera el número de registros que hay en una
# misma coordenada, esa distancia es 0 y la matriz local queda singular. Por eso el ancho mínimo de la búsqueda
# es el máximo de registros por coordenada más uno.
bw_piso = int(pm.groupby(["x", "y"]).size().max()) + 1
print(f"Registros por coordenada: máximo {bw_piso - 1} → ancho de banda mínimo {bw_piso}")
aicc_os, r2_os, res_os = ols_aicc(ys, Xs)
t0 = time.time()
sel_gs, bw_gs, g_s = ajustar_gwr(ys, Xs.values, cs, nom_s, bw_min=bw_piso, bw_max=len(pm) - 1)
t_gs = resumen_texto(g_s); print(t_gs)
_ = texto_a_imagen(t_gs, SAL / "13_gwr_estacional.png")
print(f"\n[{time.time() - t0:.1f} s]")

# %%
t0 = time.time()
sel_ms, m_s = ajustar_mgwr(ys, Xs.values, cs, nom_s, bw_min=bw_piso, bw_max=len(pm) - 1, multi_bw_min=[bw_piso])
t_ms = resumen_texto(m_s); print(t_ms)
_ = texto_a_imagen(t_ms, SAL / "13_mgwr_estacional.png")
print(f"\n[{time.time() - t0:.1f} s]")

# %% [markdown]
# ### Monte Carlo de variabilidad espacial (estacional, 99 iteraciones)

# %%
t0 = time.time()
mc_s = pd.Series(g_s.spatial_variability(sel_gs, n_iters=99, seed=12345), index=NOMBRES(nom_s), name="p")
print(mc_s.round(3).to_string()); print(f"[{time.time() - t0:.0f} s]")

# %% [markdown]
# # 3. Comparación OLS / GWR / MGWR
# Moran de los residuos (`esda.Moran`, 999 permutaciones): para el problema estacional se usa el residuo medio de cada planta (KNN 5).

# %%
w5 = libpysal.weights.KNN.from_array(pl[["x", "y"]].values, k=5); w5.transform = "r"
np.random.seed(12345)
moran_directo = lambda r: esda.Moran(np.ravel(r), w5, permutations=999)
def moran_planta(res):
    r = pd.Series(np.ravel(res)).groupby(pm["codigo_xm"].values).mean().reindex(pl["codigo_xm"]).values
    return esda.Moran(r, w5, permutations=999)

filas = []
for prob, aicc0, r20, ro, g, bw_g, m, sel_m, mfun in [
        ("Anual (74 plantas)", aicc_o, r2_o, res_o, g_a, bw_ga, m_a, sel_ma, moran_directo),
        ("Estacional (1 929 plantas-mes)", aicc_os, r2_os, res_os, g_s, bw_gs, m_s, sel_ms, moran_planta)]:
    for nom, aicc, r2, tr, res, bw in [("OLS", aicc0, r20, Xa.shape[1] + 1, ro, "global"),
                                       ("GWR", g.aicc, g.R2, g.tr_S, g.resid_response, f"{bw_g:.0f}"),
                                       ("MGWR", m.aicc, m.R2, m.tr_S, m.resid_response, " / ".join(f"{v:.0f}" for v in sel_m.bw[0]))]:
        mi_ = mfun(res)
        filas.append({"Problema": prob, "Modelo": nom, "AICc": float(aicc), "R²": float(r2), "tr(S)": float(tr), "Ancho de banda": bw,
                      "Moran resid.": mi_.I, "p Moran": mi_.p_sim})
comp = pd.DataFrame(filas).set_index(["Problema", "Modelo"])
print(comp.round(3).to_string())
mc = pd.DataFrame({"Variable anual": mc_a.index, "p MC anual": mc_a.values,
                   "Variable estacional": mc_s.index, "p MC estacional": mc_s.values}).set_index("Variable anual")
print("\nVariabilidad espacial (Monte Carlo, spatial_variability):\n", mc.round(3).to_string())
_ = texto_a_imagen("Comparación OLS / GWR / MGWR (variables estandarizadas)\nAncho de banda MGWR: Intercept / X1 / X2 / X3\n\n" + comp.round(3).to_string()
                   + "\n\nPrueba de variabilidad espacial (spatial_variability, H0: coeficiente constante)\n\n" + mc.round(3).to_string(), SAL / "13_comparacion.png")

# %% [markdown]
# # 4. Mapas de coeficientes locales: GWR frente a MGWR (problema estacional)
# Cada planta toma el coeficiente de su ubicación. Gris: no significativo con el t crítico corregido por pruebas múltiples (`critical_tval`, el mismo criterio de `filter_tvals`).

# %%
def por_planta(df):
    return df.groupby(pm["codigo_xm"].values).mean().reindex(pl["codigo_xm"])

def tablas(res, nombres):
    cols = ["Constante"] + nombres
    return pd.DataFrame(res.params, columns=cols), pd.DataFrame(res.tvalues, columns=cols)

def t_criticos(res, nombres):
    tc = np.ravel(res.critical_tval())
    tc = np.repeat(tc[0], len(nombres) + 1) if tc.size == 1 else tc
    return dict(zip(["Constante"] + nombres, tc))

B_gs, T_gs = tablas(g_s, nom_s); B_ms, T_ms = tablas(m_s, nom_s)
tc_gs, tc_ms = t_criticos(g_s, nom_s), t_criticos(m_s, nom_s)
bws_ms = dict(zip(["Constante"] + nom_s, sel_ms.bw[0]))
vars_ = ["Constante"] + nom_s
fig, axs = plt.subplots(2, 4, figsize=(22, 12))
for fila, (nom, B_, T_, tc_, bwf) in enumerate([("GWR", B_gs, T_gs, tc_gs, lambda v: bw_gs), ("MGWR", B_ms, T_ms, tc_ms, lambda v: bws_ms[v])]):
    B = por_planta(B_); T = por_planta(T_)
    for col, v in enumerate(vars_):
        ax = axs[fila, col]
        dibujar_poligonos(ax, geo_dep, facecolor="#f4f4f4", edgecolor="0.6", linewidth=0.3)
        sig = np.abs(T[v].values) > tc_[v]
        lim = np.nanmax(np.abs(np.concatenate([por_planta(B_gs)[v].values, por_planta(B_ms)[v].values])))
        ax.scatter(pl["lon"][~sig], pl["lat"][~sig], s=40, c="0.75", edgecolor="0.4", linewidth=0.4, zorder=3)
        sc = ax.scatter(pl["lon"][sig], pl["lat"][sig], s=55, c=B[v].values[sig], cmap="RdBu_r", vmin=-lim, vmax=lim, edgecolor="k", linewidth=0.5, zorder=4)
        plt.colorbar(sc, ax=ax, shrink=0.55)
        formato_mapa(ax, f"{nom}: {v}\nancho de banda {bwf(v):.0f} · {sig.sum()} de {len(sig)} plantas significativas", ejes=False, extension=EXT)
        ax.title.set_fontsize(10)
plt.tight_layout(); guardar_figura(fig, FIG / "coeficientes_gwr_mgwr_estacional.png"); plt.show()

# %% [markdown]
# ### R² local del GWR y relación de los coeficientes GWR–MGWR

# %%
fig, axs = plt.subplots(1, 4, figsize=(21, 5))
ax = axs[0]
dibujar_poligonos(ax, geo_dep, facecolor="#f4f4f4", edgecolor="0.6", linewidth=0.3)
r2l = pd.Series(np.ravel(g_s.localR2)).groupby(pm["codigo_xm"].values).mean().reindex(pl["codigo_xm"]).values
sc = ax.scatter(pl["lon"], pl["lat"], c=r2l, cmap="viridis", s=50, edgecolor="k", linewidth=0.4, zorder=4)
plt.colorbar(sc, ax=ax, shrink=0.6); formato_mapa(ax, "GWR estacional: R² local", ejes=False, extension=EXT)
for ax, v in zip(axs[1:], vars_[1:]):
    a, b = por_planta(B_gs)[v], por_planta(B_ms)[v]
    ax.scatter(a, b, s=25, color="#4c72b0", edgecolor="white")
    lo_, hi_ = min(a.min(), b.min()), max(a.max(), b.max())
    ax.plot([lo_, hi_], [lo_, hi_], "k--", lw=0.8)
    ax.set_xlabel(f"GWR {v}"); ax.set_ylabel(f"MGWR {v}"); ax.set_title(f"{v}: GWR vs MGWR", fontsize=10); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "r2_local_y_gwr_vs_mgwr.png"); plt.show()

# %% [markdown]
# ### Coeficientes del problema anual (GWR y MGWR)

# %%
B_ga, T_ga = tablas(g_a, nom_a); B_ma, T_ma = tablas(m_a, nom_a)
tc_ga, tc_ma = t_criticos(g_a, nom_a), t_criticos(m_a, nom_a)
bws_ma = dict(zip(["Constante"] + nom_a, sel_ma.bw[0]))
fig, axs = plt.subplots(2, 4, figsize=(22, 12))
for fila, (nom, B_, T_, tc_, bwf) in enumerate([("GWR", B_ga, T_ga, tc_ga, lambda v: bw_ga), ("MGWR", B_ma, T_ma, tc_ma, lambda v: bws_ma[v])]):
    for col, v in enumerate(["Constante"] + nom_a):
        ax = axs[fila, col]
        dibujar_poligonos(ax, geo_dep, facecolor="#f4f4f4", edgecolor="0.6", linewidth=0.3)
        sig = np.abs(T_[v].values) > tc_[v]
        lim = max(np.abs(B_ga[v]).max(), np.abs(B_ma[v]).max())
        ax.scatter(pl["lon"][~sig], pl["lat"][~sig], s=40, c="0.75", edgecolor="0.4", linewidth=0.4, zorder=3)
        sc = ax.scatter(pl["lon"][sig], pl["lat"][sig], s=55, c=B_[v].values[sig], cmap="RdBu_r", vmin=-lim, vmax=lim, edgecolor="k", linewidth=0.5, zorder=4)
        plt.colorbar(sc, ax=ax, shrink=0.55)
        formato_mapa(ax, f"{nom} anual: {v}\nancho de banda {bwf(v):.0f} · {sig.sum()} significativas", ejes=False, extension=EXT)
        ax.title.set_fontsize(10)
plt.tight_layout(); guardar_figura(fig, FIG / "coeficientes_gwr_mgwr_anual.png"); plt.show()

# %% [markdown]
# # 5. Conclusiones
# Los valores están en las tablas de arriba (salidas de `mgwr`).
# * **Anual.** Si el ancho de banda óptimo del GWR y del MGWR es (casi) el total de plantas y su AICc no mejora el del OLS, la relación entre el clima medio y el FP medio es **global**.
# * **Estacional.** El MGWR separa las escalas: el ancho de banda de cada anomalía dice si actúa a escala local (pocas plantas vecinas) o regional; el GWR, con un solo ancho de banda, la promedia.

# %%
comp.to_csv(SALIDA / "datos" / "gwr_mgwr_comparacion.csv")
pd.concat([pl[["codigo_xm", "lon", "lat"]].reset_index(drop=True),
           por_planta(B_ms).add_prefix("mgwr_").reset_index(drop=True),
           por_planta(T_ms).add_prefix("mgwr_t_").reset_index(drop=True),
           por_planta(B_gs).add_prefix("gwr_").reset_index(drop=True)], axis=1).to_csv(SALIDA / "datos" / "mgwr_estacional_plantas.csv", index=False)
# t crítico corregido y ancho de banda de cada variable del MGWR estacional
pd.DataFrame({"t_critico": tc_ms, "ancho_banda": bws_ms}).to_csv(SALIDA / "datos" / "mgwr_estacional_tcritico.csv")
