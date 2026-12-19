# %% [markdown]
# # 10 · Clúster espacial: regionalización climática de los municipios
#
# Capítulo «Clúster espacial» (`08_ClusterEspacial`) del libro.
#
# El cuaderno 02 agrupó **las plantas** por su posición (DBSCAN, K-medias sobre coordenadas). Aquí se agrupan **los municipios por su clima** y se compara:
#
# 1. **K-medias** y **Ward** sin restricción espacial (clústeres de atributos: pueden quedar regiones partidas en muchos pedazos).
# 2. **Ward con restricción de contigüidad** (equivale a `AgglomerativeClustering(connectivity=w.sparse)` del libro) con matriz Queen y con KNN.
# 3. **SKATER** (árbol de expansión mínima podado, `spopt.region.Skater`).
#
# Variables (estandarizadas): nubosidad media anual, precipitación anual, estacionalidad de la precipitación y zona de radiación IDEAM.
#
# La pregunta es práctica: **¿en qué regiones climáticas homogéneas se puede dividir el país para el análisis solar, y en cuáles caen las plantas?** Al final se compara la tasa de meses de bajo rendimiento de las plantas por región.

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

import geopandas as gpd
from libpysal.weights import Queen, KNN
from spopt.region import Skater

from herramientas_espaciales import *
from modelos_avanzados import texto_a_imagen

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "10_regionalizacion"
SAL = SALIDA / "figuras" / "salidas"
FIG.mkdir(parents=True, exist_ok=True); SAL.mkdir(parents=True, exist_ok=True)

mun = leer_gpkg(PROC / "municipios.gpkg")
var_mun = pd.read_csv(SALIDA / "datos" / "municipios_variables.csv", index_col="id_mun")
mun = mun.join(var_mun.drop(columns=[c for c in var_mun.columns if c in mun.columns]))
dep = leer_gpkg(PROC / "departamentos.gpkg")
pl = pd.read_csv(SALIDA / "datos" / "plantas.csv")

VARS = {"nubosidad": "Nubosidad (%)", "precip_anual": "Precipitación (mm/año)",
        "estacionalidad_precip": "Estacionalidad precip. (CV)", "rad_ideam": "Radiación IDEAM (kWh/m²/día)"}
w_todos = Queen.from_iterable([a_shapely(g) for g in mun.geometry])
validos = [i for i in range(len(mun)) if i not in w_todos.islands and np.isfinite(mun.loc[i, list(VARS)].astype(float)).all()]
m = mun.loc[validos].reset_index(drop=True)
geo = m.geometry.tolist()
wq = Queen.from_iterable([a_shapely(g) for g in geo])
X = StandardScaler().fit_transform(m[list(VARS)].values)
print(f"Municipios: {len(m)} | variables: {list(VARS.values())}")
print(m[list(VARS)].describe().round(2).to_string())

# %% [markdown]
# ## 1. Número de regiones
# Codo (suma de cuadrados dentro de los grupos) y silueta de K-medias para k = 2…12.

# %%
ks = range(2, 13)
inercia, silu = [], []
for k in ks:
    km = KMeans(k, n_init=20, random_state=0).fit(X)
    inercia.append(km.inertia_); silu.append(silhouette_score(X, km.labels_))
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
axs[0].plot(list(ks), inercia, "o-", color="#4c72b0"); axs[0].set_title("Codo (inercia de K-medias)"); axs[0].set_xlabel("k")
axs[1].plot(list(ks), silu, "o-", color="#c44e52"); axs[1].set_title("Silueta media"); axs[1].set_xlabel("k")
for a in axs: a.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "numero_regiones.png"); plt.show()
K = 6
print(f"Se usan k = {K} regiones (codo entre 5 y 7, y un número manejable para interpretar).")

# %% [markdown]
# ## 2. Métodos
# SKATER (`spopt.region.Skater`): construye el árbol de expansión mínima sobre la red Queen (peso de cada arista = disimilitud entre los atributos de los dos municipios) y corta, una a una, las aristas que más reducen la disimilitud dentro de las regiones, con un tamaño mínimo de región (`floor`).

# %%
conect_queen = wq.sparse.tocsr()
xy_mun = np.column_stack(proyectar_magna(m["lon_c"], m["lat_c"]))
w_knn = KNN.from_array(xy_mun, k=6)
conect_knn = csr_matrix(((w_knn.sparse + w_knn.sparse.T) > 0).astype(float))

etiq = {}
etiq["K-medias (sin restricción)"] = KMeans(K, n_init=50, random_state=0).fit_predict(X)
etiq["Ward (sin restricción)"] = AgglomerativeClustering(K, linkage="ward").fit_predict(X)
etiq["Ward + contigüidad Queen"] = AgglomerativeClustering(K, linkage="ward", connectivity=conect_queen).fit_predict(X)
etiq["Ward + KNN 6"] = AgglomerativeClustering(K, linkage="ward", connectivity=conect_knn).fit_predict(X)
cols_std = [f"z_{c}" for c in VARS]
gdf = gpd.GeoDataFrame(pd.DataFrame(X, columns=cols_std), geometry=[a_shapely(g) for g in geo])
sk = Skater(gdf, wq, cols_std, n_clusters=K, floor=20, trace=False)
sk.solve()
etiq["SKATER (Queen)"] = np.unique(sk.labels_, return_inverse=True)[1]

# %% [markdown]
# ## 3. Comparación
# * **SSD dentro**: suma de cuadrados (atributos estandarizados) dentro de las regiones (menor = más homogéneas).
# * **Silueta / Calinski-Harabasz / Davies-Bouldin**: separación en el espacio de atributos.
# * **Partes por región**: número de pedazos no contiguos (Queen) de cada región; 1 = región compacta. Es el precio de no imponer la restricción espacial.

# %%
def partes(lab, w):
    B = w.sparse.tocsr()
    tot = 0
    for c in np.unique(lab):
        idx = np.where(lab == c)[0]
        tot += connected_components(B[idx][:, idx], directed=False)[0]
    return tot / len(np.unique(lab))

filas = []
for nom, lab in etiq.items():
    filas.append({"Método": nom, "SSD dentro": sum(((X[lab == c] - X[lab == c].mean(0)) ** 2).sum() for c in np.unique(lab)),
                  "Silueta": silhouette_score(X, lab), "Calinski-H": calinski_harabasz_score(X, lab),
                  "Davies-B": davies_bouldin_score(X, lab), "Partes por región": partes(lab, wq),
                  "Región menor": np.bincount(lab).min(), "Región mayor": np.bincount(lab).max()})
comp = pd.DataFrame(filas).set_index("Método")
print(comp.round(3).to_string())
_ = texto_a_imagen(f"Regionalización climática de {len(m)} municipios, k = {K}\n\n" + comp.round(3).to_string(), SAL / "10_regionalizacion_comparacion.png")

# %% [markdown]
# ## 4. Mapas de las regiones

# %%
PAL = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860", "#da8bc3", "#8c8c8c"]
fig, axs = plt.subplots(1, 5, figsize=(24, 7.5))
for ax, (nom, lab) in zip(axs, etiq.items()):
    dibujar_poligonos(ax, geo, colores=[PAL[c] for c in lab], edgecolor="none")
    dibujar_poligonos(ax, dep.geometry.tolist(), facecolor="none", edgecolor="0.25", linewidth=0.3, zorder=3)
    ax.scatter(pl["lon"], pl["lat"], s=6, c="k", zorder=5)
    formato_mapa(ax, f"{nom}\nsilueta {comp.loc[nom, 'Silueta']:.2f} · partes/región {comp.loc[nom, 'Partes por región']:.1f}",
                 ejes=False, extension=EXT_COLOMBIA)
    ax.title.set_fontsize(10)
plt.tight_layout(); guardar_figura(fig, FIG / "mapas_regionalizacion.png"); plt.show()

# %% [markdown]
# ## 5. Dendrograma de Ward (sin restricción)

# %%
Z = linkage(X, method="ward")
fig, ax = plt.subplots(figsize=(12, 4))
dendrogram(Z, truncate_mode="lastp", p=30, color_threshold=Z[-(K - 1), 2], ax=ax, no_labels=False, leaf_font_size=7)
ax.axhline(Z[-(K - 1), 2], color="k", ls="--", lw=0.8)
ax.set_title(f"Dendrograma de Ward (últimas 30 fusiones; línea: corte en {K} grupos)"); ax.set_ylabel("Distancia de Ward")
plt.tight_layout(); guardar_figura(fig, FIG / "dendrograma.png"); plt.show()

# %% [markdown]
# ## 6. Perfil climático de las regiones (Ward + Queen)
# Se nombra cada región por su clima medio.

# %%
lab = etiq["Ward + contigüidad Queen"]
m["region"] = lab
perfil = m.groupby("region")[list(VARS)].mean()
perfil["Municipios"] = m.groupby("region").size()
perfil["Plantas"] = 0
# plantas: región del municipio que las contiene
ip = puntos_en_poligonos(pl["lon"].values, pl["lat"].values, geo)
pl["region"] = [lab[i] if i >= 0 else -1 for i in ip]
perfil["Plantas"] = pl[pl.region >= 0].groupby("region").size().reindex(perfil.index).fillna(0).astype(int)
perfil["Tasa bajo rend. (%)"] = (pl[pl.region >= 0].groupby("region")["tasa_bajo"].mean() * 100).reindex(perfil.index)
perfil = perfil.rename(columns=VARS)
print(perfil.round(2).to_string())
_ = texto_a_imagen("Perfil de las regiones (Ward con restricción Queen)\n\n" + perfil.round(2).to_string(), SAL / "10_perfil_regiones.png")

fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
for ax, (v, et) in zip(axs, VARS.items()):
    datos = [m.loc[m.region == c, v].values for c in range(K)]
    bp = ax.boxplot(datos, patch_artist=True, widths=0.6, showfliers=False)
    for p_, c in zip(bp["boxes"], range(K)):
        p_.set_facecolor(PAL[c])
    ax.set_xticklabels([f"R{c}" for c in range(K)]); ax.set_title(et, fontsize=10); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "perfil_regiones.png"); plt.show()

# %% [markdown]
# ## 7. ¿Explican las regiones el bajo rendimiento de las plantas?
# Prueba de Kruskal-Wallis de la tasa de meses de bajo rendimiento y del factor de planta medio entre regiones (solo regiones con al menos 3 plantas).

# %%
from scipy.stats import kruskal
gr = [g for _, g in pl[pl.region >= 0].groupby("region") if len(g) >= 3]
for v, et in [("tasa_bajo", "Tasa de meses de bajo rendimiento"), ("fp_medio", "Factor de planta medio")]:
    H, p = kruskal(*[g[v].values for g in gr])
    print(f"{et}: Kruskal-Wallis H = {H:.2f}, p = {p:.3f} ({len(gr)} regiones)")
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, v, et in [(axs[0], "tasa_bajo", "Meses de bajo rendimiento (%)"), (axs[1], "fp_medio", "Factor de planta medio")]:
    regs = [int(g.region.iloc[0]) for g in gr]
    bp = ax.boxplot([g[v].values * (100 if v == "tasa_bajo" else 1) for g in gr], patch_artist=True, widths=0.6)
    for p_, c in zip(bp["boxes"], regs):
        p_.set_facecolor(PAL[c])
    ax.set_xticklabels([f"R{c}\n(n={len(g)})" for c, g in zip(regs, gr)]); ax.set_title(et); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "plantas_por_region.png"); plt.show()

# %% [markdown]
# ## 8. Conclusiones
# * Sin restricción espacial (K-medias, Ward) las regiones climáticas salen **fragmentadas** en decenas de pedazos: el clima se repite en lugares separados (por ejemplo, valles interandinos secos y el Caribe).
# * Con la restricción de contigüidad (Ward + Queen, SKATER) las regiones son compactas y siguen siendo homogéneas: la pérdida de silueta es pequeña frente a lo que se gana en interpretación.
# * Las plantas se concentran en dos regiones: el **Caribe** (R3: nubosidad 70 %, radiación 5,4 kWh/m²/día, 31 plantas) y la región de **valles interandinos menos nublados** (R5: nubosidad 61 %, 19 plantas). La tasa de meses de bajo rendimiento es 11 % en el Caribe y 5 % en R5.
# * Kruskal-Wallis entre regiones da p ≈ 0,06 para la tasa de bajo rendimiento y p ≈ 0,14 para el factor de planta: una diferencia débil, coherente con los cuadernos 04 y 05 (el clima medio explica poco entre plantas; lo que pesa son las anomalías mensuales).
#
# %%
m[["shapeName", "departamento", "region"]].to_csv(SALIDA / "datos" / "regiones_climaticas.csv", index=False)
comp.to_csv(SALIDA / "datos" / "regionalizacion_comparacion.csv")
