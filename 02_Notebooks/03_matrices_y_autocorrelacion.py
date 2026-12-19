# %% [markdown]
# # 03 · Matrices de pesos espaciales y autocorrelación espacial
#
# Capítulo de matriz espacial del libro: pesos espaciales y autocorrelación global y local.
#
# 1. Matrices de pesos: **Queen** para los 1 122 municipios, **KNN** y **banda de distancia** para las plantas.
# 2. Rezago espacial de las variables.
# 3. **Índice global de Moran** (con 999 permutaciones) de las variables explicativas y de respuesta.
# 4. **Moran local (LISA)**: clústeres Alto-Alto, Bajo-Bajo y atípicos.
# 5. Coherencia espacial de los meses de bajo rendimiento: Moran del factor de planta relativo mes a mes.

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import libpysal
from libpysal.weights import Queen, Rook, KNN, DistanceBand, lag_spatial
import esda

from herramientas_espaciales import *
from modelos_avanzados import texto_a_imagen

np.random.seed(12345)  # esda usa el generador global de numpy para las permutaciones


def describir(w):
    """Resumen de una matriz de libpysal: unidades, vecinos e islas."""
    c = np.array(list(w.cardinalities.values()))
    return (f"{w.n} unidades | {w.nonzero} enlaces | vecinos por unidad: media {w.mean_neighbors:.2f}, "
            f"mín {c.min()}, máx {c.max()} | islas: {len(w.islands)} | transformación {w.transform}")


def clusters_lisa(lisa, alpha=0.05):
    """Etiquetas de los cuadrantes de esda.Moran_Local (q: 1 HH, 2 LH, 3 LL, 4 HL) con p_sim ≤ alpha."""
    nombres = {1: "Alto-Alto", 2: "Bajo-Alto", 3: "Bajo-Bajo", 4: "Alto-Bajo"}
    return pd.Series([nombres[q] if p <= alpha else "No significativo" for q, p in zip(lisa.q, lisa.p_sim)])

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "03_autocorrelacion"
FIG.mkdir(parents=True, exist_ok=True)

mun = leer_gpkg(PROC / "municipios.gpkg")
var_mun = pd.read_csv(SALIDA / "datos" / "municipios_variables.csv", index_col="id_mun")
mun = mun.join(var_mun.drop(columns=[c for c in var_mun.columns if c in mun.columns]))
dep = leer_gpkg(PROC / "departamentos.gpkg")
geo_mun, geo_dep = mun.geometry.tolist(), dep.geometry.tolist()
pl = pd.read_csv(SALIDA / "datos" / "plantas.csv")
pm = pd.read_csv(SALIDA / "datos" / "plantas_mes.csv")
pl["x"], pl["y"] = proyectar_magna(pl["lon"], pl["lat"])
print(f"Municipios: {len(mun)} | plantas: {len(pl)} | plantas-mes: {len(pm)}")

# %% [markdown]
# ## 1. Matriz Queen de los municipios

# %%
w_queen = Queen.from_iterable([a_shapely(g) for g in geo_mun])
print("Queen (todos):", describir(w_queen))
print("Islas:", [mun.shapeName[i] for i in w_queen.islands])
# Se excluyen las islas (San Andrés y Providencia) y los municipios sin datos de superficie
validos = [i for i in range(len(mun)) if i not in w_queen.islands and np.isfinite(mun.loc[i, ["nubosidad", "precip_anual", "rad_ideam"]]).all()]
mq = mun.loc[validos].reset_index(drop=True)
gq = [geo_mun[i] for i in validos]
wq = Queen.from_iterable([a_shapely(g) for g in gq])
wq.transform = "r"
print("Queen (sin islas):", describir(wq))

# Ejemplo: vecinos Queen de un municipio con plantas
foco = int(mq.index[mq.shapeName == "El Paso"][0])
fig, axs = plt.subplots(1, 2, figsize=(13, 6))
ax = axs[0]
dibujar_poligonos(ax, gq, facecolor="#eeeeee", edgecolor="0.6", linewidth=0.2)
dibujar_poligonos(ax, [gq[j] for j in wq.neighbors[foco]], facecolor="#55a868", edgecolor="k", linewidth=0.4)
dibujar_poligonos(ax, [gq[foco]], facecolor="#c44e52", edgecolor="k", linewidth=0.6)
formato_mapa(ax, f"Vecinos Queen de El Paso (Cesar): {len(wq.neighbors[foco])} municipios", extension=(-75.2, -72.2, 8.3, 11.3))
ax = axs[1]
card = np.array(list(wq.cardinalities.values()))
ax.hist(card, bins=np.arange(card.max() + 2) - 0.5, color="#4c72b0", edgecolor="white")
ax.set_xlabel("Número de vecinos"); ax.set_ylabel("Municipios"); ax.set_title(f"Distribución de vecinos Queen (media {card.mean():.1f})")
ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "queen_ejemplo.png"); plt.show()

# %% [markdown]
# ## 2. Matrices para las plantas (puntos): KNN y banda de distancia

# %%
xy = pl[["x", "y"]].values
w_knn = KNN.from_array(xy, k=5)
w_knn.transform = "r"
# Banda de distancia: el umbral mínimo para que ninguna planta quede aislada
from scipy.spatial import cKDTree
d_nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
umbral = float(np.ceil(d_nn.max() / 10_000) * 10_000)
w_banda = DistanceBand.from_array(xy, threshold=umbral, binary=True)
w_banda.transform = "r"
w_inv = DistanceBand.from_array(xy, threshold=umbral, binary=False, alpha=-1.0)
w_inv.transform = "r"
print("KNN (k = 5):            ", describir(w_knn))
print(f"Banda de {umbral / 1000:.0f} km:         ", describir(w_banda))
print(f"Inverso de la distancia:", describir(w_inv))

foco_p = int(pl.index[pl.codigo_xm == pl.sort_values("capacidad_mw").codigo_xm.iloc[-1]][0])
fig, axs = plt.subplots(1, 2, figsize=(13, 6.5))
for ax, w, tit in [(axs[0], w_knn, "KNN (k = 5)"), (axs[1], w_banda, f"Banda de distancia ({umbral / 1000:.0f} km)")]:
    dibujar_poligonos(ax, [proyectar_geometria(g) for g in geo_dep], facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.4)
    for i in range(len(pl)):
        for j in w.neighbors[i]:
            ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color="0.6", lw=0.3, zorder=2)
    ax.scatter(xy[:, 0], xy[:, 1], s=12, color="#4c72b0", zorder=3)
    ax.scatter(xy[w.neighbors[foco_p], 0], xy[w.neighbors[foco_p], 1], s=40, color="#55a868", edgecolor="k", zorder=4, label="Vecinos")
    ax.scatter(*xy[foco_p], s=120, marker="*", color="#c44e52", edgecolor="k", zorder=5, label=pl.nombre[foco_p])
    ax.set_xlim(xy[:, 0].min() - 1e5, xy[:, 0].max() + 1e5); ax.set_ylim(xy[:, 1].min() - 1e5, xy[:, 1].max() + 1e5)
    ax.set_aspect("equal"); ax.set_axis_off(); ax.set_title(tit, fontweight="bold"); ax.legend(loc="lower left", fontsize=8)
plt.tight_layout(); guardar_figura(fig, FIG / "matrices_plantas.png"); plt.show()

# %% [markdown]
# ## 3. Rezago espacial
# El rezago espacial (W·x) es el promedio de la variable en los vecinos. Suaviza el mapa y muestra la tendencia regional.

# %%
fig, axs = plt.subplots(2, 2, figsize=(12, 12))
for fila, (col, cmap, tit) in enumerate([("nubosidad", "Blues", "Nubosidad (%)"), ("precip_anual", "YlGnBu", "Precipitación anual (mm)")]):
    lag = lag_spatial(wq, mq[col].values)
    vmin, vmax = np.nanpercentile(mq[col], [2, 98])
    for k, (v, sub) in enumerate([(mq[col], tit), (lag, f"Rezago espacial de {tit.lower()}")]):
        ax = axs[fila, k]
        pc = dibujar_poligonos(ax, gq, valores=v, cmap=cmap, vmin=vmin, vmax=vmax, edgecolor="none")
        dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.3", linewidth=0.3)
        plt.colorbar(pc, ax=ax, shrink=0.6)
        formato_mapa(ax, sub, ejes=False, extension=EXT_COLOMBIA)
plt.tight_layout(); guardar_figura(fig, FIG / "rezago_espacial.png"); plt.show()

# %% [markdown]
# ## 4. Índice global de Moran
# ### 4.1 Variables explicativas a escala municipal (Queen, 1 120 municipios)

# %%
etq = {"nubosidad": "Nubosidad anual", "precip_anual": "Precipitación anual", "rad_ideam": "Radiación IDEAM",
       "estacionalidad_precip": "Estacionalidad de la precipitación (CV)"}
filas, res_m = [], {}
for c, n in etq.items():
    r = esda.Moran(mq[c].values, wq, permutations=999)
    res_m[c] = r
    filas.append({"Variable": n, "I de Moran": r.I, "E[I]": r.EI, "z": r.z_norm, "p-value (999 perm.)": r.p_sim})
tabla_mun = pd.DataFrame(filas)
print(tabla_mun.round(4).to_string(index=False))

fig, axs = plt.subplots(1, 4, figsize=(18, 4.3))
for ax, (c, n) in zip(axs, etq.items()):
    grafica_moran_esda(ax, res_m[c], titulo=f"{n}\nI = {res_m[c].I:.3f}, p = {res_m[c].p_sim:.3f}", etiqueta=n.split(" (")[0])
plt.tight_layout(); guardar_figura(fig, FIG / "moran_municipios.png"); plt.show()

# %% [markdown]
# ### 4.2 Variables de las plantas (KNN k = 5, 74 plantas)

# %%
etq_p = {"fp_medio": "Factor de planta medio", "tasa_bajo": "Fracción de meses de bajo rendimiento",
         "nub_anual": "Nubosidad anual", "precip_anual": "Precipitación anual", "rad_ideam": "Radiación IDEAM"}
filas, res_p = [], {}
for c, n in etq_p.items():
    for nombre_w, w in [("KNN 5", w_knn), (f"Banda {umbral / 1000:.0f} km", w_banda), ("Inverso distancia", w_inv)]:
        r = esda.Moran(pl[c].values, w, permutations=999)
        if nombre_w == "KNN 5":
            res_p[c] = r
        filas.append({"Variable": n, "Matriz": nombre_w, "I de Moran": r.I, "z": r.z_norm, "p-value": r.p_sim})
tabla_pl = pd.DataFrame(filas)
print(tabla_pl.pivot(index="Variable", columns="Matriz", values="I de Moran").round(3).to_string())
print()
print(tabla_pl.pivot(index="Variable", columns="Matriz", values="p-value").round(3).to_string())

fig, axs = plt.subplots(1, 5, figsize=(21, 4.2))
for ax, (c, n) in zip(axs, etq_p.items()):
    grafica_moran_esda(ax, res_p[c], titulo=f"{n}\nI = {res_p[c].I:.3f}, p = {res_p[c].p_sim:.3f}", etiqueta=n.split(" (")[0][:22])
plt.tight_layout(); guardar_figura(fig, FIG / "moran_plantas.png"); plt.show()

# %% [markdown]
# ### 4.3 Municipios con plantas (KNN k = 4 entre centroides, 49 municipios)
# Esta es la matriz que se usa en los modelos de área (notebooks 04 y 05). Los municipios con plantas no siempre son contiguos, por eso se usan los 4 vecinos más cercanos (simetrizados) en lugar de Queen.

# %%
ma = mun[mun.tiene_plantas.fillna(False).astype(bool)].copy().reset_index()
ma["x"], ma["y"] = proyectar_magna(ma["lon_c"], ma["lat_c"])
w_mun = KNN.from_array(ma[["x", "y"]].values, k=4).symmetrize()
w_mun.transform = "r"
print("KNN 4 simétrica (municipios con plantas):", describir(w_mun))
ma["log_tasa"] = np.log((ma["n_bajo"] + 0.5) / ma["n_meses"])
etq_a = {"tasa_bajo": "Tasa de meses de bajo rendimiento", "log_tasa": "log(tasa de bajo rendimiento)",
         "fp_medio": "Factor de planta medio", "nubosidad": "Nubosidad", "precip_anual": "Precipitación anual",
         "rad_ideam": "Radiación IDEAM"}
filas = []
for c, n in etq_a.items():
    r = esda.Moran(ma[c].values, w_mun, permutations=999)
    filas.append({"Variable": n, "I de Moran": r.I, "z": r.z_norm, "p-value": r.p_sim})
tabla_a = pd.DataFrame(filas)
print(tabla_a.round(4).to_string(index=False))

# %% [markdown]
# ## 5. Moran local (LISA)

# %%
lisa_nub = esda.Moran_Local(mq["nubosidad"].values, wq, permutations=999, seed=12345)
lisa_pre = esda.Moran_Local(mq["precip_anual"].values, wq, permutations=999, seed=12345)
lisa_fp = esda.Moran_Local(pl["fp_medio"].values, w_knn, permutations=999, seed=12345)
lisa_tb = esda.Moran_Local(pl["tasa_bajo"].values, w_knn, permutations=999, seed=12345)
cl_nub, cl_pre, cl_fp, cl_tb = (clusters_lisa(l) for l in (lisa_nub, lisa_pre, lisa_fp, lisa_tb))

def leyenda_lisa(ax, conteo):
    ax.legend(handles=[Patch(facecolor=COLORES_LISA[k], edgecolor="0.4", label=f"{k} ({conteo.get(k, 0)})") for k in COLORES_LISA],
              loc="lower left", fontsize=8, title="LISA (p ≤ 0,05)")

fig, axs = plt.subplots(2, 2, figsize=(13, 14))
for ax, cl, tit in [(axs[0, 0], cl_nub, "LISA de la nubosidad (municipios)"), (axs[0, 1], cl_pre, "LISA de la precipitación (municipios)")]:
    dibujar_poligonos(ax, gq, colores=[COLORES_LISA[c] for c in cl], edgecolor="none")
    dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.3", linewidth=0.3)
    ax.scatter(pl.lon, pl.lat, s=8, color="k", zorder=4)
    leyenda_lisa(ax, cl.value_counts().to_dict())
    formato_mapa(ax, tit, ejes=False, extension=EXT_COLOMBIA)
for ax, cl, tit in [(axs[1, 0], cl_fp, "LISA del factor de planta medio (plantas)"), (axs[1, 1], cl_tb, "LISA de la tasa de bajo rendimiento (plantas)")]:
    dibujar_poligonos(ax, geo_dep, facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.4)
    ax.scatter(pl.lon, pl.lat, s=55, c=[COLORES_LISA[c] for c in cl], edgecolor="k", linewidth=0.4, zorder=3)
    leyenda_lisa(ax, cl.value_counts().to_dict())
    formato_mapa(ax, tit, ejes=False, extension=(-78.5, -70.5, 1.5, 12.5))
plt.tight_layout(); guardar_figura(fig, FIG / "lisa_mapas.png"); plt.show()
print("Plantas en clúster LISA del factor de planta:")
print(pl.assign(lisa=cl_fp.values).query("lisa != 'No significativo'")[["nombre", "departamento", "fp_medio", "lisa"]].sort_values("lisa").to_string(index=False))

# %% [markdown]
# ## 6. ¿Los meses de bajo rendimiento ocurren a la vez en plantas vecinas?
# Para cada mes con al menos 25 plantas operando se calcula el Moran del factor de planta relativo (FP del mes / mediana de la planta) con KNN k = 5 entre las plantas de ese mes. Un I positivo significa que las plantas cercanas tienen anomalías parecidas en el mismo mes, como se espera si la causa es la nubosidad regional y no fallas individuales.

# %%
pm["x"], pm["y"] = proyectar_magna(pm["lon"], pm["lat"])
filas = []
for mes, d in pm.groupby("mes"):
    if len(d) < 25:
        continue
    w = KNN.from_array(d[["x", "y"]].values, k=5)
    w.transform = "r"
    r = esda.Moran(d["fp_relativo"].values, w, permutations=499)
    filas.append({"mes": mes, "n_plantas": len(d), "I": r.I, "p": r.p_sim, "fp_rel_medio": d.fp_relativo.mean()})
mm = pd.DataFrame(filas)
print(f"Meses analizados: {len(mm)} | con I > 0 y p ≤ 0,05: {(mm.I.gt(0) & mm.p.le(0.05)).sum()} ({100 * (mm.I.gt(0) & mm.p.le(0.05)).mean():.0f} %)")
print(f"I de Moran mediano: {mm.I.median():.3f}")

fig, ax = plt.subplots(figsize=(14, 4))
cols = np.where(mm.p <= 0.05, "#c44e52", "#9e9e9e")
ax.bar(pd.to_datetime(mm.mes), mm.I, width=25, color=cols)
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("I de Moran del FP relativo"); ax.set_title("Coherencia espacial mensual del factor de planta relativo (rojo: p ≤ 0,05)")
ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "moran_mensual.png"); plt.show()


# %% [markdown]
# ## 7. Complementos del capítulo «Matriz espacial» del libro
# ### 7.1 Contigüidad Rook frente a Queen
# Rook solo considera vecinos a los municipios que comparten un borde; Queen también a los que comparten solo un vértice.

# %%
w_rook = Rook.from_iterable([a_shapely(g) for g in gq])
w_rook.transform = "r"
resumen_w = lambda w: {"n": w.n, "Enlaces": w.nonzero, "Vecinos (media)": w.mean_neighbors, "Vecinos (mín)": w.min_neighbors,
                       "Vecinos (máx)": w.max_neighbors, "% no nulos": w.pct_nonzero, "Islas": len(w.islands)}
comp_w = pd.DataFrame({"Queen": resumen_w(wq), "Rook": resumen_w(w_rook)}).T
print(comp_w.round(2).to_string())
r_q, r_r = esda.Moran(mq["nubosidad"].values, wq), esda.Moran(mq["nubosidad"].values, w_rook)
print(f"\nMoran de la nubosidad: Queen I = {r_q.I:.4f} | Rook I = {r_r.I:.4f}")

# %% [markdown]
# ### 7.2 Estadístico de conteo de uniones (join counts)
# Para una variable binaria: cuántos pares de vecinos son 1-1 (BB), 0-0 (WW) o mixtos (BW). Si hay más uniones BB que las esperadas al azar, los valores altos se agrupan.
# * Municipios (Queen): nubosidad por encima de la mediana nacional.
# * Plantas (KNN 5): tasa de meses de bajo rendimiento por encima de la mediana de las plantas.

# %%
z_mun = (mq["nubosidad"] > mq["nubosidad"].median()).astype(int).values
jc_mun = esda.Join_Counts(z_mun, wq, permutations=999)
z_pl = (pl["tasa_bajo"] > pl["tasa_bajo"].median()).astype(int).values
jc_pl = esda.Join_Counts(z_pl, w_knn, permutations=999)
tabla_jc = pd.DataFrame({
    "Municipios: nubosidad alta (Queen)": {k: getattr(jc_mun, k) for k in ("bb", "ww", "bw", "J", "mean_bb", "mean_bw", "p_sim_bb", "p_sim_bw")},
    "Plantas: tasa de bajo rendimiento alta (KNN 5)": {k: getattr(jc_pl, k) for k in ("bb", "ww", "bw", "J", "mean_bb", "mean_bw", "p_sim_bb", "p_sim_bw")}})
print(tabla_jc.round(4).to_string())
texto_a_imagen("esda.join_counts.Join_Counts (999 permutaciones)\n\n" + tabla_jc.round(4).to_string(), SALIDA / "figuras" / "salidas" / "03_join_counts.png")

fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, jc, tit in [(axs[0], jc_mun, "Municipios: nubosidad alta"), (axs[1], jc_pl, "Plantas: tasa de bajo rendimiento alta")]:
    ax.hist(jc.sim_bb, bins=30, color="0.75", edgecolor="white", label="BB bajo aleatoriedad (999 permutaciones)")
    ax.axvline(jc.bb, color="#c44e52", lw=2.5, label=f"BB observado = {jc.bb:.0f}")
    ax.set_title(f"{tit}\np = {jc.p_sim_bb:.3f}"); ax.set_xlabel("Uniones BB"); ax.legend(fontsize=8); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "join_counts.png"); plt.show()

# %% [markdown]
# ### 7.3 Moran con su distribución de referencia (como `splot.esda.plot_moran`)

# %%
fig, axs = plt.subplots(2, 2, figsize=(12, 9))
for fila, (vals, w_, nom) in enumerate([(mq["nubosidad"].values, wq, "Nubosidad (municipios, Queen)"),
                                         (pl["fp_medio"].values, w_knn, "Factor de planta medio (plantas, KNN 5)")]):
    r_ = esda.Moran(vals, w_, permutations=999)
    ax = axs[fila, 0]
    ax.hist(r_.sim, bins=35, color="#9ecae1", edgecolor="white", density=True)
    from scipy.stats import gaussian_kde as _kde
    xs = np.linspace(min(r_.sim.min(), r_.I) - 0.02, max(r_.sim.max(), r_.I) + 0.02, 200)
    ax.plot(xs, _kde(r_.sim)(xs), color="#3182bd")
    ax.axvline(r_.I, color="#c44e52", lw=2.5)
    ax.axvline(r_.EI, color="0.3", ls="--")
    ax.set_title(f"Distribución de referencia — {nom}\nI = {r_.I:.3f}, p = {r_.p_sim:.3f}", fontsize=10)
    ax.set_xlabel("I de Moran (permutaciones)"); ax.set_ylabel("Densidad")
    grafica_moran_esda(axs[fila, 1], r_, titulo=f"Diagrama de Moran — {nom}", etiqueta=nom.split(" (")[0])
plt.tight_layout(); guardar_figura(fig, FIG / "moran_referencia.png"); plt.show()

# %% [markdown]
# ### 7.4 Gráfico de autocorrelación local (como `splot.esda.plot_local_autocorrelation`)
# Diagrama de Moran coloreado por cuadrante significativo, mapa LISA y mapa de la variable. En la terminología del libro: **punto caliente** (Alto-Alto), **punto frío** (Bajo-Bajo), **diamante** (Alto-Bajo) y **dona** (Bajo-Alto).

# %%
nombres_spot = {"Alto-Alto": "Punto caliente (HH)", "Bajo-Bajo": "Punto frío (LL)", "Alto-Bajo": "Diamante (HL)",
                "Bajo-Alto": "Dona (LH)", "No significativo": "No significativo"}
fig, axs = plt.subplots(1, 3, figsize=(19, 6.5))
cols = [COLORES_LISA[c] for c in cl_nub]
z_nub = (mq["nubosidad"].values - mq["nubosidad"].mean()) / mq["nubosidad"].std()
axs[0].scatter(z_nub, lag_spatial(wq, z_nub), c=cols, s=14, edgecolor="none")
axs[0].axhline(0, color="0.4", ls="--"); axs[0].axvline(0, color="0.4", ls="--")
axs[0].set_xlabel("Nubosidad (estandarizada)"); axs[0].set_ylabel("Rezago espacial"); axs[0].set_title("Diagrama de Moran por cuadrante (p ≤ 0,05)")
dibujar_poligonos(axs[1], gq, colores=cols, edgecolor="none")
conteo = cl_nub.value_counts().to_dict()
axs[1].legend(handles=[Patch(facecolor=COLORES_LISA[k], label=f"{nombres_spot[k]} ({conteo.get(k, 0)})") for k in COLORES_LISA], loc="lower left", fontsize=8)
formato_mapa(axs[1], "Mapa LISA de la nubosidad", ejes=False, extension=EXT_COLOMBIA)
pc = dibujar_poligonos(axs[2], gq, valores=mq["nubosidad"], cmap="Blues", edgecolor="none")
plt.colorbar(pc, ax=axs[2], shrink=0.6, label="Nubosidad (%)")
formato_mapa(axs[2], "Nubosidad media anual", ejes=False, extension=EXT_COLOMBIA)
plt.tight_layout(); guardar_figura(fig, FIG / "autocorrelacion_local_nubosidad.png"); plt.show()

# %%
tabla_mun.to_csv(SALIDA / "datos" / "moran_municipios.csv", index=False)
tabla_pl.to_csv(SALIDA / "datos" / "moran_plantas.csv", index=False)
tabla_a.to_csv(SALIDA / "datos" / "moran_municipios_con_plantas.csv", index=False)
mm.to_csv(SALIDA / "datos" / "moran_mensual_fp_relativo.csv", index=False)
print("Tablas de Moran guardadas.")
