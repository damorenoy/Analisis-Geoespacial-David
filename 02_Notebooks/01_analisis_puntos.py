# %% [markdown]
# # 01 · Análisis de patrones de puntos: ubicación de los parques solares
#
# Capítulo de patrones de puntos del libro, aplicado a la ubicación de las plantas solares.
#
# Preguntas:
# 1. ¿Dónde se concentran las plantas? (centrografía: centro medio, centro mediano, distancia estándar y elipse de desviación)
# 2. ¿Cómo es su densidad? (estimación de densidad por kernel, KDE)
# 3. ¿El patrón es agrupado, aleatorio o disperso? (índice de vecino más cercano y funciones G, F y K de Ripley contra envolventes de aleatoriedad espacial completa, CSR)
#
# Se usan las **118 plantas ubicadas** (todas las despachadas con coordenadas), y se distinguen las 74 que pasan el control de calidad y entran en los modelos. Las distancias se calculan en la proyección MAGNA-SIRGAS Origen Nacional (EPSG:9377), en metros.

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import gaussian_kde

from pointpats import centrography, PointPattern
from pointpats.distance_statistics import g_test, f_test, l_test
from shapely.ops import unary_union

from herramientas_espaciales import *

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "01_puntos"
FIG.mkdir(parents=True, exist_ok=True)

todas = leer_gpkg(PROC / "plantas_solares.gpkg")
cap = pd.read_csv(PROC / "xm_capacidad.csv").set_index("codigo_xm")["capacidad_mw"]
todas["capacidad_mw"] = todas["codigo_xm"].map(cap)
analisis = pd.read_csv(SALIDA / "datos" / "plantas.csv")
todas["en_modelo"] = todas["codigo_xm"].isin(analisis["codigo_xm"])
todas["x"], todas["y"] = proyectar_magna(todas["lon"], todas["lat"])

dep = leer_gpkg(PROC / "departamentos.gpkg")
geo_dep = dep.geometry.tolist()
geo_dep_m = [proyectar_geometria(g) for g in geo_dep]
area_col = sum(area(g) for g in geo_dep_m)
print(f"Plantas ubicadas: {len(todas)} | en los modelos: {todas.en_modelo.sum()} | capacidad total: {todas.capacidad_mw.sum():,.0f} MW")
print(f"Área de Colombia continental e insular: {area_col / 1e6:,.0f} km²")

# %% [markdown]
# ## 1. Mapa de las plantas

# %%
fig, ax = plt.subplots(figsize=(8, 9))
dibujar_poligonos(ax, geo_dep, facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.5)
fuera = todas[~todas.en_modelo]
dentro = todas[todas.en_modelo].merge(analisis[["codigo_xm", "fp_medio"]], on="codigo_xm")
ax.scatter(fuera.lon, fuera.lat, s=10 + 6 * np.sqrt(fuera.capacidad_mw.fillna(1)), facecolor="none",
           edgecolor="0.35", linewidth=0.8, label="Excluida del modelo (autogenerador / pocos datos)", zorder=3)
sc = ax.scatter(dentro.lon, dentro.lat, s=10 + 6 * np.sqrt(dentro.capacidad_mw), c=dentro.fp_medio, cmap="YlOrRd",
                edgecolor="k", linewidth=0.4, label="Incluida en el modelo", zorder=4)
plt.colorbar(sc, ax=ax, shrink=0.6, label="Factor de planta medio")
for c in [10, 50, 200]:
    ax.scatter([], [], s=10 + 6 * np.sqrt(c), facecolor="0.8", edgecolor="k", label=f"{c} MW")
ax.legend(loc="lower left", fontsize=8, frameon=True)
formato_mapa(ax, "Parques solares despachados en Colombia\n(tamaño: capacidad | color: factor de planta)", extension=EXT_COLOMBIA)
flecha_norte(ax)
guardar_figura(fig, FIG / "mapa_plantas.png")
plt.show()

# %% [markdown]
# ## 2. Centrografía

# %%
xy = todas[["x", "y"]].values
c_medio = centrography.mean_center(xy)
c_pond = centrography.weighted_mean_center(xy, todas["capacidad_mw"].fillna(todas["capacidad_mw"].median()).values)
c_mediano = centrography.euclidean_median(xy)
d_est = centrography.std_distance(xy)
sx, sy, rot = centrography.ellipse(xy)

def a_lonlat(xy_m):
    """Inversa aproximada de EPSG:9377 por búsqueda numérica (solo para dibujar)."""
    from scipy.optimize import minimize
    f = lambda v: np.sum((np.array(proyectar_magna(v[0], v[1])) - xy_m) ** 2)
    return minimize(f, [-74, 6], method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-4}).x

tabla_c = pd.DataFrame({
    "Medida": ["Centro medio", "Centro medio ponderado por capacidad", "Centro mediano (Weiszfeld)"],
    "x (m)": [c_medio[0], c_pond[0], c_mediano[0]], "y (m)": [c_medio[1], c_pond[1], c_mediano[1]],
})
ll = np.array([a_lonlat(v) for v in tabla_c[["x (m)", "y (m)"]].values])
tabla_c["Longitud"], tabla_c["Latitud"] = ll[:, 0], ll[:, 1]
print(tabla_c.round(4).to_string(index=False))
print(f"\nDistancia estándar: {d_est / 1000:.1f} km")
print(f"Elipse de desviación estándar: semiejes {sx / 1000:.1f} km y {sy / 1000:.1f} km, rotación {np.degrees(rot):.1f}°")

# %%
fig, ax = plt.subplots(figsize=(8, 9))
dibujar_poligonos(ax, geo_dep_m, facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.5)
ax.scatter(xy[:, 0], xy[:, 1], s=14, color="#4c72b0", alpha=0.7, label="Plantas", zorder=3)
ax.add_patch(Ellipse(c_medio, 2 * sx, 2 * sy, angle=-np.degrees(rot), facecolor="#dd8452", alpha=0.18,
                     edgecolor="#dd8452", lw=2, label="Elipse de desviación estándar", zorder=2))
circ = plt.Circle(c_medio, d_est, facecolor="none", edgecolor="0.3", ls="--", lw=1.2, label="Distancia estándar")
ax.add_patch(circ)
ax.scatter(*c_medio, marker="*", s=300, color="#c44e52", edgecolor="k", label="Centro medio", zorder=5)
ax.scatter(*c_pond, marker="P", s=160, color="#8172b3", edgecolor="k", label="Centro medio ponderado (MW)", zorder=5)
ax.scatter(*c_mediano, marker="D", s=110, color="#55a868", edgecolor="k", label="Centro mediano", zorder=5)
ax.set_title("Análisis centrográfico de las plantas solares", fontweight="bold")
ax.set_xlabel("Este (m, EPSG:9377)"); ax.set_ylabel("Norte (m, EPSG:9377)")
ax.legend(loc="lower left", fontsize=8)
ax.set_aspect("equal"); ax.grid(True, ls="--", alpha=0.4)
ax.ticklabel_format(style="plain")
guardar_figura(fig, FIG / "centrografia.png")
plt.show()

# %% [markdown]
# ### 2.1 Centrografía por tipo de régimen de lluvias
# Las plantas del régimen **monomodal** (una temporada de lluvias: Caribe norte y Orinoquia) y **bimodal** (dos temporadas: región Andina y Caribe sur) forman dos nubes separadas.

# %%
reg = analisis.set_index("codigo_xm")["regimen"]
todas["regimen"] = todas["codigo_xm"].map(reg).fillna(todas["regimen"])
todas["tipo_regimen"] = np.where(todas["regimen"].str.startswith("Mm"), "Monomodal", "Bimodal")
filas = []
fig, ax = plt.subplots(figsize=(8, 9))
dibujar_poligonos(ax, geo_dep_m, facecolor="#f2f0eb", edgecolor="0.5", linewidth=0.5)
for tipo, color in [("Monomodal", "#dd8452"), ("Bimodal", "#4c72b0")]:
    d = todas[todas.tipo_regimen == tipo]
    v = d[["x", "y"]].values
    cm = centrography.mean_center(v)
    a, b, r = centrography.ellipse(v)
    ax.scatter(v[:, 0], v[:, 1], s=14, color=color, alpha=0.7, label=f"{tipo} (n={len(d)})", zorder=3)
    ax.add_patch(Ellipse(cm, 2 * a, 2 * b, angle=-np.degrees(r), facecolor=color, alpha=0.15, edgecolor=color, lw=2))
    ax.scatter(*cm, marker="*", s=250, color=color, edgecolor="k", zorder=5)
    filas.append({"Régimen": tipo, "n": len(d), "Distancia estándar (km)": centrography.std_distance(v) / 1000,
                  "Semieje mayor (km)": max(a, b) / 1000, "Semieje menor (km)": min(a, b) / 1000})
ax.set_title("Centros medios y elipses por tipo de régimen pluviométrico", fontweight="bold")
ax.legend(loc="lower left"); ax.set_aspect("equal"); ax.grid(True, ls="--", alpha=0.4); ax.ticklabel_format(style="plain")
guardar_figura(fig, FIG / "centrografia_regimen.png")
plt.show()
pd.DataFrame(filas).round(1)

# %% [markdown]
# ## 3. Densidad de plantas por kernel (KDE)
# Se usa un kernel gaussiano con ancho de banda de Silverman, sin ponderar y ponderado por la capacidad instalada.

# %%
gx = np.linspace(xy[:, 0].min() - 2e5, xy[:, 0].max() + 2e5, 220)
gy = np.linspace(xy[:, 1].min() - 2e5, xy[:, 1].max() + 2e5, 260)
GX, GY = np.meshgrid(gx, gy)
pos = np.vstack([GX.ravel(), GY.ravel()])
kde = gaussian_kde(xy.T, bw_method="silverman")
kde_w = gaussian_kde(xy.T, bw_method="silverman", weights=todas["capacidad_mw"].fillna(1).values)
Z = kde(pos).reshape(GX.shape) * len(xy) * 1e10        # plantas por 10 000 km²
Zw = kde_w(pos).reshape(GX.shape) * todas["capacidad_mw"].sum() * 1e10   # MW por 10 000 km²
fig, axs = plt.subplots(1, 2, figsize=(14, 7.5))
for ax, ZZ, tit, lab in [(axs[0], Z, "Densidad de plantas (KDE)", "Plantas por 10 000 km²"),
                         (axs[1], Zw, "Densidad de capacidad instalada (KDE ponderado)", "MW por 10 000 km²")]:
    cf = ax.contourf(GX, GY, np.ma.masked_less(ZZ, ZZ.max() * 0.02), levels=12, cmap="magma_r", alpha=0.85)
    dibujar_poligonos(ax, geo_dep_m, facecolor="none", edgecolor="0.3", linewidth=0.5, zorder=3)
    ax.scatter(xy[:, 0], xy[:, 1], s=6, color="k", zorder=4)
    plt.colorbar(cf, ax=ax, shrink=0.7, label=lab)
    ax.set_title(tit, fontweight="bold"); ax.set_aspect("equal"); ax.set_axis_off()
print(f"Ancho de banda (factor de Silverman): {kde.factor:.3f} → ~{kde.factor * np.sqrt(np.cov(xy.T).diagonal()).mean() / 1000:.0f} km")
guardar_figura(fig, FIG / "kde_plantas.png")
plt.show()

# %% [markdown]
# ## 3.1 Análisis de cuadrantes
# Se divide el territorio en celdas cuadradas cuyo lado es el ancho de banda de Silverman del KDE, y se cuentan las plantas en cada celda (celdas con el centro en Colombia o con alguna planta).
# Bajo aleatoriedad espacial completa (CSR) los conteos siguen una distribución de Poisson, cuya varianza es igual a la media. El **índice varianza/media (VMR)** resume la desviación: VMR ≈ 1 aleatorio, VMR > 1 agrupado, VMR < 1 disperso. La prueba es χ² = (m − 1)·VMR con m − 1 grados de libertad (m = número de celdas).

# %%
from scipy import stats
lado = kde.factor * np.sqrt(np.cov(xy.T).diagonal()).mean()
cajas = np.array([limites(g) for g in geo_dep_m])
bx = np.arange(cajas[:, 0].min(), cajas[:, 2].max() + lado, lado)
by = np.arange(cajas[:, 1].min(), cajas[:, 3].max() + lado, lado)
cont, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=[bx, by])
CX, CY = np.meshgrid((bx[:-1] + bx[1:]) / 2, (by[:-1] + by[1:]) / 2, indexing="ij")
valida = mascara_poligonos(geo_dep_m, CX, CY) | (cont > 0)
n_celda = cont[valida]
m_c, media_c, var_c = len(n_celda), n_celda.mean(), n_celda.var(ddof=1)
vmr = var_c / media_c
chi2_c = (m_c - 1) * vmr
p_c = stats.chi2.sf(chi2_c, m_c - 1)
print(f"Lado de la celda (ancho de banda de Silverman): {lado / 1000:.1f} km")
print(f"Celdas: {m_c} | plantas: {int(n_celda.sum())} | celdas vacías: {(n_celda == 0).sum()} ({(n_celda == 0).mean():.0%})")
print(f"Media por celda = {media_c:.3f}   Varianza = {var_c:.3f}   VMR = {vmr:.2f}")
print(f"χ² = {chi2_c:.1f} con {m_c - 1} gl   p = {p_c:.2e}   → {'agrupado' if (vmr > 1 and p_c < 0.05) else 'no se rechaza CSR'}")
print(f"Máximo de plantas en una celda: {int(n_celda.max())}")

# %%
k_max = int(n_celda.max())
obs_frec = np.array([(n_celda == k).sum() for k in range(k_max + 1)])
esp_frec = stats.poisson.pmf(np.arange(k_max + 1), media_c) * m_c
fig, axs = plt.subplots(1, 2, figsize=(15, 7.5), gridspec_kw={"width_ratios": [1, 1.15]})
ax = axs[0]
Cm = np.ma.masked_where(~valida | (cont == 0), cont)
pm = ax.pcolormesh(bx, by, Cm.T, cmap="YlOrRd", vmin=0.5, vmax=k_max + 0.5, zorder=2)
for i, j in zip(*np.where(valida)):
    ax.add_patch(plt.Rectangle((bx[i], by[j]), lado, lado, facecolor="none", edgecolor="0.7", lw=0.4, zorder=2.5))
dibujar_poligonos(ax, geo_dep_m, facecolor="none", edgecolor="0.3", linewidth=0.5, zorder=3)
ax.scatter(xy[:, 0], xy[:, 1], s=8, color="#1f3b73", zorder=4)
plt.colorbar(pm, ax=ax, shrink=0.7, label="Plantas por celda", ticks=[1, 5, 10, 15, 20])
iv, jv = np.where(valida)
ax.set_xlim(bx[iv.min()] - lado * 0.2, bx[iv.max() + 1] + lado * 0.2); ax.set_ylim(by[jv.min()] - lado * 0.2, by[jv.max() + 1] + lado * 0.2)
ax.set_title(f"Conteo por cuadrante (celdas de {lado / 1000:.0f} km)", fontsize=14)
ax.set_aspect("equal"); ax.set_axis_off()
ax = axs[1]
ax.bar(np.arange(k_max + 1), obs_frec, color="#c44e52", alpha=0.85, label="Observado")
ax.plot(np.arange(k_max + 1), esp_frec, "o--", color="k", lw=1.5, ms=6, label=f"Esperado si fuera aleatorio (Poisson, media {media_c:.1f})")
ax.set_xlabel("Plantas en la celda", fontsize=13); ax.set_ylabel("Número de celdas", fontsize=13)
ax.set_title(f"VMR = {vmr:.1f}, χ² = {chi2_c:.0f} (p < 0,001): patrón agrupado" if p_c < 1e-3 else f"VMR = {vmr:.2f}, p = {p_c:.3f}", fontsize=14)
ax.tick_params(labelsize=12); ax.legend(fontsize=12, frameon=False); ax.grid(True, ls="--", alpha=0.4, axis="y")
plt.tight_layout()
guardar_figura(fig, FIG / "cuadrantes.png")
plt.show()

# %% [markdown]
# ## 4. ¿Patrón agrupado o aleatorio?
# ### 4.1 Índice de vecino más cercano (Clark y Evans)

# %%
# Distancia media al vecino más cercano de pointpats.PointPattern; la esperada bajo CSR y el error estándar
# son los de Clark y Evans (1954): E[d] = 0,5/√λ y EE = 0,26136/√(n·λ), con λ = n/A.
pp = PointPattern(xy)
lam_ce = len(xy) / area_col
d_esp = 0.5 / np.sqrt(lam_ce)
z_ce = (pp.mean_nnd - d_esp) / (0.26136 / np.sqrt(len(xy) * lam_ce))
from scipy.stats import norm
cev = {"d_obs": pp.mean_nnd, "d_esp": d_esp, "R": pp.mean_nnd / d_esp, "z": z_ce, "p": 2 * norm.sf(abs(z_ce))}
print(f"Distancia media al vecino más cercano observada: {cev['d_obs'] / 1000:.2f} km")
print(f"Distancia esperada bajo CSR:                    {cev['d_esp'] / 1000:.2f} km")
print(f"R = {cev['R']:.3f}  (R < 1 → agrupado)   z = {cev['z']:.2f}   p = {cev['p']:.2e}")

# %% [markdown]
# ### 4.2 Distancia al k-ésimo vecino más cercano
# Se amplía el índice de vecino más cercano a los vecinos de orden k = 1 a 20. Bajo CSR con intensidad λ = n/A, la distancia media al k-ésimo vecino es E[d_k] = Γ(k + ½) / ((k − 1)! · √(λπ)).

# %%
from scipy.spatial import cKDTree
from scipy.special import gammaln
K_ORD = 20
dk = cKDTree(xy).query(xy, k=K_ORD + 1)[0][:, 1:] / 1000
lam = len(xy) / area_col
ks = np.arange(1, K_ORD + 1)
e_dk = np.exp(gammaln(ks + 0.5) - gammaln(ks)) / np.sqrt(lam * np.pi) / 1000
tabla_k = pd.DataFrame({"k": ks, "Media (km)": dk.mean(0), "Mediana (km)": np.median(dk, 0), "Esperada CSR (km)": e_dk})
tabla_k["Media / CSR"] = tabla_k["Media (km)"] / tabla_k["Esperada CSR (km)"]
print(tabla_k.round(1).iloc[[0, 1, 4, 9, 14, 19]].to_string(index=False))
print(f"\nPlantas con su vecino más cercano a 0 km (misma coordenada): {(dk[:, 0] < 0.01).sum()} de {len(xy)}")

# %%
fig, ax = plt.subplots(figsize=(13, 6))
ax.boxplot([dk[:, i] for i in range(K_ORD)], positions=ks, widths=0.6, patch_artist=True, showfliers=True,
           boxprops=dict(facecolor="#9ecae1", edgecolor="0.2"), medianprops=dict(color="#08306b", lw=2),
           flierprops=dict(marker="o", ms=3, mfc="0.6", mec="none"))
ax.plot(ks, dk.mean(0), "o-", color="#c44e52", lw=2, ms=6, label="Media observada")
ax.plot(ks, e_dk, "s--", color="k", lw=1.5, ms=5, label="Media esperada bajo CSR")
ax.set_xlabel("Orden del vecino k", fontsize=13); ax.set_ylabel("Distancia (km)", fontsize=13)
ax.set_title("Distancia al k-ésimo vecino más cercano: siempre por debajo de lo esperado al azar", fontsize=14)
ax.tick_params(labelsize=12); ax.legend(fontsize=12, frameon=False, loc="upper left"); ax.grid(True, ls="--", alpha=0.4, axis="y")
plt.tight_layout()
guardar_figura(fig, FIG / "vecino_k.png")
plt.show()

# %% [markdown]
# ### 4.3 Funciones G, F y K de Ripley con envolventes de simulación
# Se simulan 99 patrones aleatorios (CSR) del mismo tamaño dentro del territorio colombiano.
# * **G(d)**: proporción de plantas cuyo vecino más cercano está a menos de *d*. Si la curva observada queda **por encima** de la envolvente → agrupamiento.
# * **F(d)**: proporción de puntos al azar del territorio que tienen una planta a menos de *d*. Si queda **por debajo** → agrupamiento (hay grandes vacíos).
# * **L(d) − d** (transformación de K): por encima de la envolvente → agrupamiento a esa escala.

# %%
dist = np.linspace(0, 300_000, 61)
# pointpats simula los patrones CSR dentro del polígono de Colombia (hull); n_jobs=1 para que la semilla fije las simulaciones
territorio = unary_union([a_shapely(g) for g in geo_dep_m])
np.random.seed(42)
pruebas = {"G": g_test(xy, support=dist, hull=territorio, keep_simulations=True, n_simulations=99, n_jobs=1),
           "F": f_test(xy, support=dist, hull=territorio, keep_simulations=True, n_simulations=99, n_jobs=1),
           "L": l_test(xy, support=dist, hull=territorio, linearized=True, keep_simulations=True, n_simulations=99, n_jobs=1)}
rip = {}
for f_, r_ in pruebas.items():
    rip[f_], rip[f_ + "_sim"] = r_.statistic, r_.simulations
    rip[f_ + "_lo"], rip[f_ + "_med"], rip[f_ + "_hi"] = np.percentile(r_.simulations, [2.5, 50, 97.5], axis=0)
fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, f, tit, yl in [(axs[0], "G", "Función G(d)", "G(d)"), (axs[1], "F", "Función F(d)", "F(d)"),
                       (axs[2], "L", "Función L(d) − d (de K de Ripley)", "L(d) − d (km)")]:
    esc = 1000.0 if f == "L" else 1.0
    if f != "L":
        for s in rip[f + "_sim"]:
            ax.plot(dist / 1000, s, color="0.8", lw=0.5, zorder=1)
    ax.fill_between(dist / 1000, rip[f + "_lo"] / esc, rip[f + "_hi"] / esc, color="0.7", alpha=0.5, label="Envolvente CSR (95 %)")
    ax.plot(dist / 1000, rip[f + "_med"] / esc, color="k", ls="--", lw=1.2, label="Mediana CSR")
    ax.plot(dist / 1000, rip[f] / esc, color="#c44e52", lw=2.4, label="Plantas observadas")
    ax.set_xlabel("Distancia d (km)"); ax.set_ylabel(yl); ax.set_title(tit, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4); ax.legend(fontsize=8)
plt.tight_layout()
guardar_figura(fig, FIG / "ripley_GFL.png")
plt.show()

def rango_fuera(obs, lo, hi, d):
    s = (obs > hi) | (obs < lo)
    return f"{d[s].min() / 1000:.0f}–{d[s].max() / 1000:.0f} km" if s.any() else "ninguna"
print("Distancias con G por encima de la envolvente:", rango_fuera(rip["G"], -np.inf, rip["G_hi"], dist))
print("Distancias con F por debajo de la envolvente:", rango_fuera(rip["F"], rip["F_lo"], np.inf, dist))
print("Distancias con L por encima de la envolvente:", rango_fuera(rip["L"], -np.inf, rip["L_hi"], dist))

# %% [markdown]
# ### 4.4 Funciones G y F en detalle
# Las mismas funciones G(d) y F(d), con las 99 simulaciones CSR dibujadas una a una.

# %%
fig, axs = plt.subplots(1, 2, figsize=(15, 6.2))
for ax, f, tit, yl, lado_env in [
        (axs[0], "G", "Función G(d): la curva observada sube antes que el azar", "G(d): proporción de plantas con vecino a < d", "arriba"),
        (axs[1], "F", "Función F(d): la curva observada queda por debajo del azar", "F(d): proporción de puntos al azar con planta a < d", "abajo")]:
    for s_ in rip[f + "_sim"]:
        ax.plot(dist / 1000, s_, color="0.75", lw=0.6, zorder=1)
    ax.plot([], [], color="0.75", lw=2, label="99 simulaciones CSR")
    ax.plot(dist / 1000, rip[f + "_med"], color="k", ls="--", lw=1.5, label="Mediana CSR")
    ax.plot(dist / 1000, rip[f], color="#c44e52", lw=3, label="Plantas observadas")
    ax.set_xlabel("Distancia d (km)", fontsize=13); ax.set_ylabel(yl, fontsize=12)
    ax.set_title(tit, fontsize=13.5); ax.tick_params(labelsize=12)
    ax.grid(True, ls="--", alpha=0.4); ax.legend(fontsize=12, frameon=False, loc="lower right")
    ax.set_ylim(-0.02, 1.02)
plt.tight_layout()
guardar_figura(fig, FIG / "ripley_G_F.png")
plt.show()
i50 = np.argmin(abs(dist - 50_000))

fig, ax = plt.subplots(figsize=(8, 6.2))
ax.fill_between(dist / 1000, rip["L_lo"] / 1000, rip["L_hi"] / 1000, color="0.75", alpha=0.6, label="Envolvente CSR (95 %)")
ax.plot(dist / 1000, rip["L_med"] / 1000, color="k", ls="--", lw=1.5, label="Mediana CSR")
ax.plot(dist / 1000, rip["L"] / 1000, color="#c44e52", lw=3, label="Plantas observadas")
ax.set_xlabel("Distancia d (km)", fontsize=13); ax.set_ylabel("L(d) − d (km)", fontsize=13)
ax.set_title("Función L(d) − d (de la K de Ripley)", fontsize=13.5); ax.tick_params(labelsize=12)
ax.grid(True, ls="--", alpha=0.4); ax.legend(fontsize=12, frameon=False, loc="center right")
plt.tight_layout()
guardar_figura(fig, FIG / "ripley_L.png")
plt.show()
print(f"A 50 km: G observada = {rip['G'][i50]:.2f} (CSR {rip['G_med'][i50]:.2f}) | F observada = {rip['F'][i50]:.2f} (CSR {rip['F_med'][i50]:.2f})")

# %% [markdown]
# ## 5. Resumen
#
# * Las plantas no se distribuyen al azar: el análisis de cuadrantes (VMR > 1), las distancias a los vecinos de orden 1 a 20 y las tres funciones de Ripley muestran un **patrón fuertemente agrupado** en todas las escalas analizadas.
# * **Ojo con G(0) ≈ 0,38:** cerca del 38 % de las plantas comparten coordenadas con otra planta. Pasa porque varias plantas (sobre todo las pequeñas de generación distribuida) solo se pudieron ubicar en la cabecera de su municipio (en `plantas_ubicacion.csv`, 80 de las 118 plantas tienen precisión "municipio"). Esto exagera el agrupamiento a distancias menores de ~5 km, pero no cambia la conclusión a escalas regionales.
# * Se concentran en dos núcleos: el **Caribe** (Cesar, Bolívar, Córdoba, Sucre, Atlántico, Magdalena) y los **valles interandinos del Magdalena y el Cauca** (Tolima, Valle del Cauca), con un grupo menor en los **Llanos** (Meta).
# * La Amazonia, el Pacífico y la mayor parte de la Orinoquia no tienen plantas: allí la nubosidad es alta y no hay red de transmisión, por lo que los modelos de los siguientes notebooks solo describen el clima en el que hoy operan las plantas, y las predicciones fuera de esas zonas son extrapolaciones (se verá en el mapa de incertidumbre).
