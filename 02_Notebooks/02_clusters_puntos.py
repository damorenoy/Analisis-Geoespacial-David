# %% [markdown]
# # 02 · Agrupamiento (clústeres) de las plantas solares
#
# Contenido:
#
# 1. **Clústeres espaciales** con las coordenadas de las 74 plantas del modelo: K-Means (método del codo y silueta), jerárquico (dendrograma) y DBSCAN (búsqueda de parámetros).
# 2. **Clústeres climáticos**: K-Means sobre variables estandarizadas (nubosidad, precipitación, radiación y factor de planta) para ver si las plantas se agrupan por su clima y si eso coincide con el rendimiento.

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster import hierarchy
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.preprocessing import StandardScaler

from herramientas_espaciales import *

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "02_clusters"
FIG.mkdir(parents=True, exist_ok=True)

pl = pd.read_csv(SALIDA / "datos" / "plantas.csv")
pl["x"], pl["y"] = proyectar_magna(pl["lon"], pl["lat"])
coords = pl[["x", "y"]].values / 1000.0   # km
dep = leer_gpkg(RAIZ / "datos" / "procesados" / "departamentos.gpkg")
geo_dep = dep.geometry.tolist()
PALETA = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860", "#da8bc3", "#8c8c8c", "#ccb974", "#64b5cd"]
print(f"{len(pl)} plantas")

def mapa_clusters(ax, etiquetas, titulo, ruido=None):
    dibujar_poligonos(ax, geo_dep, facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.5)
    for k, e in enumerate(sorted(pd.unique(etiquetas), key=lambda v: (str(v) == "Ruido", str(v)))):
        s = etiquetas == e
        col = "0.6" if str(e) == "Ruido" else PALETA[k % len(PALETA)]
        ax.scatter(pl.lon[s], pl.lat[s], s=40, color=col, edgecolor="k", linewidth=0.4, label=f"{e} (n={s.sum()})", zorder=3)
    ax.legend(fontsize=8, loc="lower left", title="Clúster")
    formato_mapa(ax, titulo, extension=(-78.5, -70.5, 1.5, 12.5))

# %% [markdown]
# ## 1. K-Means sobre las coordenadas
# ### 1.1 Método del codo
# El codo se identifica como el punto de la curva de inercia más alejado de la recta que une sus extremos (mismo criterio que `KneeLocator`).

# %%
ks = range(1, 13)
inercia = [KMeans(n_clusters=k, n_init=20, random_state=42).fit(coords).inertia_ for k in ks]
x_ = np.array(list(ks), float); y_ = np.array(inercia)
xn = (x_ - x_.min()) / (x_.max() - x_.min()); yn = (y_ - y_.min()) / (y_.max() - y_.min())
dist_recta = np.abs(yn - (1 - xn)) / np.sqrt(2)
k_codo = int(x_[np.argmax(dist_recta)])

sil = {k: silhouette_score(coords, KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(coords)) for k in range(2, 13)}
k_sil = max(sil, key=sil.get)

fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].plot(list(ks), inercia, "o-", color="#4c72b0")
axs[0].axvline(k_codo, color="#c44e52", ls="--", label=f"Codo: k = {k_codo}")
axs[0].set_xlabel("Número de clústeres k"); axs[0].set_ylabel("Inercia (km²)"); axs[0].set_title("Método del codo"); axs[0].legend()
axs[1].plot(list(sil.keys()), list(sil.values()), "o-", color="#55a868")
axs[1].axvline(k_sil, color="#c44e52", ls="--", label=f"Máxima silueta: k = {k_sil}")
axs[1].set_xlabel("Número de clústeres k"); axs[1].set_ylabel("Silueta media"); axs[1].set_title("Coeficiente de silueta"); axs[1].legend()
for a in axs: a.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "kmeans_codo_silueta.png"); plt.show()
pd.DataFrame({"k": list(sil.keys()), "Silueta": list(sil.values())}).round(3).T

# %% [markdown]
# ### 1.2 Diagramas de silueta

# %%
fig, axs = plt.subplots(1, 4, figsize=(16, 4.5), sharey=False)
for ax, k in zip(axs, [2, 3, 4, 5]):
    lab = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(coords)
    sv = silhouette_samples(coords, lab)
    y0 = 0
    for c in range(k):
        v = np.sort(sv[lab == c])
        ax.fill_betweenx(np.arange(y0, y0 + len(v)), 0, v, color=PALETA[c], alpha=0.8)
        ax.text(-0.08, y0 + len(v) / 2, str(c))
        y0 += len(v) + 3
    ax.axvline(sv.mean(), color="k", ls="--")
    ax.set_title(f"k = {k} (silueta = {sv.mean():.2f})"); ax.set_xlabel("Coeficiente de silueta"); ax.set_yticks([])
plt.tight_layout(); guardar_figura(fig, FIG / "diagramas_silueta.png"); plt.show()

# %% [markdown]
# ### 1.3 Mapa de K-Means
# El codo y la silueta máxima señalan k = 2 (Caribe frente al interior). Se usa **k = 3** porque la silueta sigue siendo alta (≈ 0,64) y separa a los Llanos (Meta), que tienen un régimen de lluvias monomodal distinto al de los valles andinos: así los grupos coinciden con las tres regiones donde hay plantas.

# %%
K = 3
km = KMeans(n_clusters=K, n_init=20, random_state=42).fit(coords)
pl["cl_kmeans"] = km.labels_.astype(str)
fig, ax = plt.subplots(figsize=(7, 8))
mapa_clusters(ax, pl["cl_kmeans"].values, f"Agrupamiento espacial K-Means (k = {K})")
guardar_figura(fig, FIG / "mapa_kmeans.png"); plt.show()

# %% [markdown]
# ## 2. Agrupamiento jerárquico
# Enlace de Ward (minimiza la varianza dentro de los grupos) y enlace completo; el dendrograma se corta a una distancia fija.

# %%
Z_ward = hierarchy.linkage(coords, method="ward")
Z_comp = hierarchy.linkage(coords, method="complete")
corte = 500   # km, enlace completo: ningún par de plantas del mismo grupo está a más de 500 km
fig, axs = plt.subplots(1, 2, figsize=(15, 4.5))
hierarchy.dendrogram(Z_ward, ax=axs[0], no_labels=True, color_threshold=Z_ward[-K + 1, 2])
axs[0].set_title("Dendrograma (enlace de Ward)"); axs[0].set_ylabel("Distancia de Ward")
hierarchy.dendrogram(Z_comp, ax=axs[1], no_labels=True, color_threshold=corte)
axs[1].axhline(corte, color="#c44e52", ls="--", label=f"Corte a {corte} km"); axs[1].legend()
axs[1].set_title("Dendrograma (enlace completo)"); axs[1].set_ylabel("Distancia máxima dentro del grupo (km)")
plt.tight_layout(); guardar_figura(fig, FIG / "dendrogramas.png"); plt.show()

pl["cl_ward"] = hierarchy.fcluster(Z_ward, K, criterion="maxclust").astype(str)
pl["cl_completo"] = hierarchy.fcluster(Z_comp, corte, criterion="distance").astype(str)
fig, axs = plt.subplots(1, 2, figsize=(13, 7.5))
mapa_clusters(axs[0], pl["cl_ward"].values, f"Jerárquico Ward ({K} grupos)")
mapa_clusters(axs[1], pl["cl_completo"].values, f"Jerárquico completo (corte {corte} km, {pl.cl_completo.nunique()} grupos)")
plt.tight_layout(); guardar_figura(fig, FIG / "mapa_jerarquico.png"); plt.show()

# %% [markdown]
# ## 3. DBSCAN
# Se recorren valores de `eps` (radio de vecindad, km) y `min_samples`, y se escoge la combinación con mayor silueta entre las que dejan entre 3 y 8 grupos y menos de 20 % de ruido.

# %%
filas = []
for eps in np.arange(20, 205, 10):
    for ms in range(3, 9):
        lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(coords)
        nc = len(set(lab)) - (1 if -1 in lab else 0)
        ruido = (lab == -1).mean() * 100
        s = silhouette_score(coords[lab >= 0], lab[lab >= 0]) if nc >= 2 else np.nan
        filas.append({"eps_km": eps, "min_samples": ms, "n_clusters": nc, "pct_ruido": ruido, "silueta": s})
grid = pd.DataFrame(filas)
cand = grid[(grid.n_clusters.between(3, 8)) & (grid.pct_ruido < 20)].sort_values(["silueta", "pct_ruido"], ascending=[False, True])
mejor = cand.iloc[0]
print("Mejores combinaciones:"); print(cand.head(8).round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 4))
piv = grid.pivot(index="min_samples", columns="eps_km", values="silueta")
sns.heatmap(piv, cmap="viridis", ax=ax, cbar_kws={"label": "Silueta"})
ax.set_title("Evaluación de parámetros DBSCAN"); ax.set_xlabel("eps (km)")
plt.tight_layout(); guardar_figura(fig, FIG / "dbscan_parametros.png"); plt.show()

# %%
eps, ms = float(mejor.eps_km), int(mejor.min_samples)
lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(coords)
pl["cl_dbscan"] = np.where(lab == -1, "Ruido", lab.astype(str))
fig, ax = plt.subplots(figsize=(7, 8))
mapa_clusters(ax, pl["cl_dbscan"].values, f"DBSCAN (eps = {eps:.0f} km, min_samples = {ms})")
guardar_figura(fig, FIG / "mapa_dbscan.png"); plt.show()

# %% [markdown]
# ## 4. ¿Los grupos espaciales difieren en rendimiento y clima?
# Se compara el factor de planta, la tasa de meses de bajo rendimiento, la nubosidad y la precipitación entre los grupos de K-Means, con una prueba de Kruskal-Wallis.

# %%
from scipy.stats import kruskal
vars_ = {"fp_medio": "Factor de planta medio", "tasa_bajo": "Fracción de meses de bajo rendimiento",
         "nub_anual": "Nubosidad anual (%)", "precip_anual": "Precipitación anual (mm)"}
resumen = pl.groupby("cl_kmeans").agg(n=("codigo_xm", "size"), capacidad_MW=("capacidad_mw", "sum"),
                                      **{k: (k, "mean") for k in vars_},
                                      departamentos=("departamento", lambda s: ", ".join(s.value_counts().index[:3])))
print(resumen.round(3).to_string())
print()
for k, v in vars_.items():
    g = [d[k].dropna().values for _, d in pl.groupby("cl_kmeans")]
    H, pv = kruskal(*g)
    print(f"Kruskal-Wallis {v:40s} H = {H:6.2f}  p = {pv:.4f}")

fig, axs = plt.subplots(1, 4, figsize=(16, 4))
for ax, (k, v) in zip(axs, vars_.items()):
    sns.boxplot(data=pl, x="cl_kmeans", y=k, ax=ax, palette=PALETA[:K], order=sorted(pl.cl_kmeans.unique()))
    sns.stripplot(data=pl, x="cl_kmeans", y=k, ax=ax, color="k", size=3, order=sorted(pl.cl_kmeans.unique()))
    ax.set_title(v, fontsize=10); ax.set_xlabel("Clúster K-Means"); ax.set_ylabel("")
plt.tight_layout(); guardar_figura(fig, FIG / "clusters_comparacion.png"); plt.show()

# %% [markdown]
# ## 5. Clústeres en el espacio de variables (clima + rendimiento)
# K-Means sobre las variables estandarizadas, perfil medio de cada grupo y su distribución en el mapa.

# %%
vcl = ["nub_anual", "precip_anual", "rad_ideam", "fp_medio"]
Xv = StandardScaler().fit_transform(pl[vcl])
sil_v, tam_min = {}, {}
for k in range(2, 9):
    lab_k = KMeans(n_clusters=k, n_init=30, random_state=0).fit_predict(Xv)
    sil_v[k] = silhouette_score(Xv, lab_k)
    tam_min[k] = np.bincount(lab_k).min()
# Se escoge la mayor silueta entre las soluciones sin grupos de menos de 3 plantas
validos = {k: v for k, v in sil_v.items() if tam_min[k] >= 3}
kv = max(validos, key=validos.get)
print(pd.DataFrame({"Silueta": sil_v, "Tamaño del grupo más pequeño": tam_min}).round(3).T.to_string())
print("→ k =", kv)
kmv = KMeans(n_clusters=kv, n_init=30, random_state=0).fit(Xv)
pl["cl_clima"] = kmv.labels_.astype(str)

fig, axs = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.1]})
perfil = pd.DataFrame(kmv.cluster_centers_, columns=["Nubosidad", "Precipitación", "Radiación IDEAM", "Factor de planta"])
for c in range(kv):
    axs[0].plot(perfil.columns, perfil.iloc[c], "o-", lw=2.2, color=PALETA[c], label=f"Clúster {c} (n={(kmv.labels_ == c).sum()})")
axs[0].axhline(0, color="0.4", ls="--"); axs[0].set_ylabel("Valor estandarizado (z)")
axs[0].set_title("Perfil de los clústeres (variables estandarizadas)"); axs[0].legend(); axs[0].grid(True, ls="--", alpha=0.4)
mapa_clusters(axs[1], pl["cl_clima"].values, f"Clústeres climáticos (k = {kv})")
plt.tight_layout(); guardar_figura(fig, FIG / "clusters_clima_perfil_mapa.png"); plt.show()
print(pl.groupby("cl_clima")[vcl + ["tasa_bajo"]].mean().round(3).to_string())

# %%
g = sns.pairplot(pl[vcl + ["cl_clima"]].rename(columns={"nub_anual": "Nubosidad", "precip_anual": "Precipitación",
                 "rad_ideam": "Radiación", "fp_medio": "FP medio"}), hue="cl_clima", palette=PALETA[:kv],
                 plot_kws={"s": 30, "edgecolor": "k", "linewidth": 0.3}, corner=True)
g.figure.suptitle("Relaciones entre variables por clúster climático", y=1.02, fontweight="bold")
guardar_figura(g.figure, FIG / "pairplot_clusters_clima.png"); plt.show()

# %%
pl[["codigo_xm", "cl_kmeans", "cl_ward", "cl_completo", "cl_dbscan", "cl_clima"]].to_csv(SALIDA / "datos" / "plantas_clusters.csv", index=False)
print("Etiquetas de clúster guardadas en plantas_clusters.csv")
