# %% [markdown]
# # 09 · Visualización de datos discretos: mapas coropléticos
#
# Capítulo «Visualización de datos discretos» (`06_Coropleta`) del libro de Análisis Geoespacial.
#
# Un mapa coroplético colorea cada unidad de área según el valor de una variable. El resultado depende de **cómo se agrupan los valores en clases**, así que aquí se comparan los esquemas de `mapclassify` sobre la **nubosidad media anual** de los 1 120 municipios continentales:
#
# | Esquema | Idea |
# |---|---|
# | Intervalos iguales (`EqualInterval`) | rango dividido en k tramos del mismo ancho |
# | Cuantiles (`Quantiles`) | el mismo número de municipios en cada clase |
# | Media y desviación (`StdMean`) | cortes en media ± 1 y 2 desviaciones |
# | Rupturas máximas (`MaximumBreaks`) | cortes en los k−1 saltos más grandes |
# | Diagrama de caja (`BoxPlot`) | cuartiles y bigotes (atípicos aparte) |
# | Cabeza/cola (`HeadTailBreaks`) | para distribuciones de cola pesada |
# | Jenks-Caspall, Fisher-Jenks, Max-P | rupturas naturales: minimizan la varianza dentro de las clases |
#
# La bondad del ajuste se compara con el **ADCM** (desviación absoluta alrededor de las medianas de cada clase): cuanto más bajo, más homogéneas las clases.
#
# Al final se mapean las variables de los 49 municipios con plantas (tasa de meses de bajo rendimiento) y se hace un **cartograma de símbolos proporcionales** de la capacidad instalada.

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

import mapclassify as mc

from herramientas_espaciales import *
from modelos_avanzados import texto_a_imagen

ESQUEMAS_MC = {
    "intervalos_iguales": lambda y, k, **kw: mc.EqualInterval(y, k=k),
    "cuantiles": lambda y, k, **kw: mc.Quantiles(y, k=k),
    "media_desv": lambda y, k, **kw: mc.StdMean(y),
    "max_rupturas": lambda y, k, **kw: mc.MaximumBreaks(y, k=k),
    "boxplot": lambda y, k, **kw: mc.BoxPlot(y),
    "head_tail": lambda y, k, **kw: mc.HeadTailBreaks(y),
    "jenks_caspall": lambda y, k, **kw: mc.JenksCaspall(y, k=k),
    "fisher_jenks": lambda y, k, **kw: mc.FisherJenks(y, k=k),
    "max_p": lambda y, k, **kw: mc.MaxP(y, k=k),
    "definido": lambda y, k, **kw: mc.UserDefined(y, bins=kw["cortes"]),
}


def clasificar(y, metodo, k=5, **kw):
    """Clasificación con mapclassify; devuelve el objeto y sus atributos para los mapas."""
    np.random.seed(12345)  # MaxP parte de soluciones aleatorias
    c = ESQUEMAS_MC[metodo](np.asarray(y, float), k, **kw)
    return {"obj": c, "clases": c.yb, "cortes": c.bins, "conteos": c.counts, "adcm": c.adcm,
            "nombre": type(c).__name__, "k": c.k}


tabla_clasificacion = lambda y, r: str(r["obj"])  # lo mismo que print(mapclassify.<Esquema>(y, ...))

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "09_coropletas"
SAL = SALIDA / "figuras" / "salidas"
FIG.mkdir(parents=True, exist_ok=True); SAL.mkdir(parents=True, exist_ok=True)

mun = leer_gpkg(PROC / "municipios.gpkg")
var_mun = pd.read_csv(SALIDA / "datos" / "municipios_variables.csv", index_col="id_mun")
mun = mun.join(var_mun.drop(columns=[c for c in var_mun.columns if c in mun.columns]))
dep = leer_gpkg(PROC / "departamentos.gpkg")
pl = pd.read_csv(SALIDA / "datos" / "plantas.csv")
ok = np.isfinite(mun["nubosidad"]) & (mun["lon_c"] > -80)          # sin San Andrés y Providencia
m = mun[ok].reset_index(drop=True)
geo = m.geometry.tolist()
y = m["nubosidad"].values
print(f"Municipios: {len(m)} | nubosidad: media {y.mean():.1f} %, mín {y.min():.1f} %, máx {y.max():.1f} %")
print(m["nubosidad"].describe().round(2).to_string())

# %% [markdown]
# ## 1. Distribución de la variable
# Antes de clasificar conviene ver la distribución: la nubosidad tiene asimetría negativa (la mayoría de municipios andinos y amazónicos son muy nublados y la cola baja corresponde al Caribe y La Guajira).

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
axs[0].hist(y, bins=40, color="#6baed6", edgecolor="white")
axs[0].set_xlabel("Nubosidad media anual (%)"); axs[0].set_ylabel("Municipios"); axs[0].set_title("Histograma")
axs[1].boxplot(y, vert=False, widths=0.5, patch_artist=True, boxprops=dict(facecolor="#c6dbef"))
axs[1].set_xlabel("Nubosidad media anual (%)"); axs[1].set_yticks([]); axs[1].set_title("Diagrama de caja")
for a in axs: a.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "distribucion_nubosidad.png"); plt.show()

# %% [markdown]
# ## 2. Esquemas de clasificación (`mapclassify`)
# Cada esquema se imprime con `print(mapclassify.Quantiles(y, k=5))` y equivalentes.

# %%
esquemas = [("intervalos_iguales", {}), ("cuantiles", {}), ("media_desv", {}), ("max_rupturas", {}),
            ("boxplot", {}), ("head_tail", {}), ("jenks_caspall", {}), ("fisher_jenks", {}), ("max_p", {}),
            ("definido", {"cortes": [50, 60, 70, 80, 90]})]
res = {}
textos = []
for metodo, kw in esquemas:
    r = clasificar(y, metodo, k=5, **kw)
    res[r["nombre"]] = r
    t = tabla_clasificacion(y, r)
    textos.append(t)
    print(t, "\n")
texto_a_imagen("\n\n".join(textos[:5]), SAL / "09_clasificaciones_1.png")
_ = texto_a_imagen("\n\n".join(textos[5:]), SAL / "09_clasificaciones_2.png")

# %% [markdown]
# ## 3. Los diez mapas

# %%
def coropleta(ax, geoms, valores, r, cmap="Blues", titulo=None, fmt="{:.0f}", leyenda=True):
    k = r["k"]
    colores = plt.get_cmap(cmap)(np.linspace(0.15, 0.95, k))
    cols = [colores[c] for c in r["clases"]]
    dibujar_poligonos(ax, geoms, colores=cols, edgecolor="none")
    if leyenda:
        lo = np.concatenate([[np.min(valores)], r["cortes"][:-1]])
        h = [Patch(facecolor=colores[i], label=f"{fmt.format(a)} – {fmt.format(b)} ({n})")
             for i, (a, b, n) in enumerate(zip(lo, r["cortes"], r["conteos"]))]
        ax.legend(handles=h, loc="lower left", fontsize=6.5, frameon=True, framealpha=0.9)
    formato_mapa(ax, titulo, ejes=False, extension=EXT_COLOMBIA)

fig, axs = plt.subplots(2, 5, figsize=(22, 10.5))
for ax, (nombre, r) in zip(axs.ravel(), res.items()):
    dibujar_poligonos(ax, dep.geometry.tolist(), facecolor="none", edgecolor="0.3", linewidth=0.3, zorder=3)
    coropleta(ax, geo, y, r, titulo=f"{nombre}\nADCM = {r['adcm']:,.0f}")
fig.suptitle("Nubosidad media anual por municipio (%) — diez esquemas de clasificación", fontsize=15, fontweight="bold")
plt.tight_layout(); guardar_figura(fig, FIG / "coropletas_esquemas.png"); plt.show()

# %% [markdown]
# ## 4. Comparación de esquemas: ADCM
# El ADCM se compara entre esquemas con el **mismo número de clases**; los esquemas con un número de clases distinto aparecen marcados.

# %%
tabla_adcm = pd.DataFrame({"Esquema": list(res), "k": [r["k"] for r in res.values()],
                           "ADCM": [r["adcm"] for r in res.values()],
                           "Clase más pequeña": [int(r["conteos"].min()) for r in res.values()],
                           "Clase más grande": [int(r["conteos"].max()) for r in res.values()]}).sort_values("ADCM")
print(tabla_adcm.round(1).to_string(index=False))
_ = texto_a_imagen("Comparación de esquemas (ADCM, menor = clases más homogéneas)\n\n" + tabla_adcm.round(1).to_string(index=False),
               SAL / "09_tabla_adcm.png")

fig, ax = plt.subplots(figsize=(9, 4.2))
col = ["#4c72b0" if k == 5 else "0.65" for k in tabla_adcm["k"]]
ax.barh(tabla_adcm["Esquema"], tabla_adcm["ADCM"], color=col)
for i, (v, k) in enumerate(zip(tabla_adcm["ADCM"], tabla_adcm["k"])):
    ax.text(v, i, f"  {v:,.0f}  (k={k})", va="center", fontsize=8)
ax.invert_yaxis(); ax.set_xlabel("ADCM"); ax.set_title("Bondad de la clasificación (gris: número de clases distinto de 5)")
ax.grid(True, axis="x", ls="--", alpha=0.4); ax.set_xlim(0, tabla_adcm["ADCM"].max() * 1.25)
plt.tight_layout(); guardar_figura(fig, FIG / "adcm.png"); plt.show()

# %% [markdown]
# ## 5. Dónde caen los cortes en el histograma
# Cuantiles, intervalos iguales y Fisher-Jenks sobre la misma distribución.

# %%
fig, axs = plt.subplots(1, 3, figsize=(16, 3.8), sharey=True)
for ax, nombre in zip(axs, ["Quantiles", "EqualInterval", "FisherJenks"]):
    ax.hist(y, bins=40, color="0.8", edgecolor="white")
    for c in res[nombre]["cortes"][:-1]:
        ax.axvline(c, color="#c44e52", lw=1.6)
    ax.set_title(f"{nombre} (ADCM {res[nombre]['adcm']:,.0f})"); ax.set_xlabel("Nubosidad (%)"); ax.grid(True, ls="--", alpha=0.4)
axs[0].set_ylabel("Municipios")
plt.tight_layout(); guardar_figura(fig, FIG / "cortes_histograma.png"); plt.show()

# %% [markdown]
# ## 6. Variables de los municipios con plantas
# Precipitación anual (Fisher-Jenks), zona de radiación IDEAM (variable categórica, valores únicos) y tasa de meses de bajo rendimiento de los 49 municipios con plantas (cuantiles).

# %%
fig, axs = plt.subplots(1, 3, figsize=(19, 7.5))
r_p = clasificar(m["precip_anual"].values, "fisher_jenks", k=6)
coropleta(axs[0], geo, m["precip_anual"].values, r_p, cmap="GnBu", titulo="Precipitación media anual (mm) — Fisher-Jenks")
# Radiación: valores únicos (categorías)
vals = np.sort(m["rad_ideam"].dropna().unique())
pal = plt.get_cmap("YlOrRd")(np.linspace(0.15, 0.95, len(vals)))
cols = [pal[np.searchsorted(vals, v)] for v in m["rad_ideam"].values]
dibujar_poligonos(axs[1], geo, colores=cols, edgecolor="none")
axs[1].legend(handles=[Patch(facecolor=pal[i], label=f"{v:.2f} kWh/m²/día") for i, v in enumerate(vals)], loc="lower left", fontsize=7)
formato_mapa(axs[1], "Zona de radiación IDEAM — valores únicos", ejes=False, extension=EXT_COLOMBIA)
# Tasa de bajo rendimiento (solo municipios con plantas)
mp = m[m["tiene_plantas"].astype(bool)].reset_index(drop=True)
dibujar_poligonos(axs[2], geo, facecolor="#f2f2f2", edgecolor="0.85", linewidth=0.1)
r_t = clasificar(mp["tasa_bajo"].values * 100, "cuantiles", k=4)
coropleta(axs[2], mp.geometry.tolist(), mp["tasa_bajo"].values * 100, r_t, cmap="Reds",
          titulo=f"Meses de bajo rendimiento (%) — cuantiles\n{len(mp)} municipios con plantas")
for a in axs:
    dibujar_poligonos(a, dep.geometry.tolist(), facecolor="none", edgecolor="0.3", linewidth=0.3, zorder=3)
plt.tight_layout(); guardar_figura(fig, FIG / "coropletas_variables.png"); plt.show()
print(tabla_clasificacion(mp["tasa_bajo"].values * 100, r_t))

# %% [markdown]
# ## 7. Cartograma de símbolos proporcionales
# Para variables absolutas (conteos, capacidad) el libro recomienda símbolos proporcionales y no coropletas: el área del círculo es proporcional a la capacidad instalada de cada municipio y el color a su tasa de meses de bajo rendimiento.

# %%
fig, ax = plt.subplots(figsize=(9, 10))
dibujar_poligonos(ax, geo, facecolor="#f4f4f4", edgecolor="0.85", linewidth=0.1)
dibujar_poligonos(ax, dep.geometry.tolist(), facecolor="none", edgecolor="0.45", linewidth=0.35)
orden = mp.sort_values("capacidad_mw", ascending=False)
sc = ax.scatter(orden["lon_c"], orden["lat_c"], s=orden["capacidad_mw"] * 9, c=orden["tasa_bajo"] * 100,
                cmap="Reds", vmin=0, vmax=30, edgecolor="k", linewidth=0.5, alpha=0.85, zorder=4)
plt.colorbar(sc, ax=ax, shrink=0.5, label="Meses de bajo rendimiento (%)")
for mw in (5, 20, 50):
    ax.scatter([], [], s=mw * 9, facecolor="none", edgecolor="k", label=f"{mw} MW")
ax.legend(title="Capacidad", loc="lower left", labelspacing=1.6, borderpad=1.1, fontsize=8)
formato_mapa(ax, "Capacidad instalada por municipio y tasa de bajo rendimiento", ejes=False, extension=EXT_COLOMBIA)
plt.tight_layout(); guardar_figura(fig, FIG / "simbolos_proporcionales.png"); plt.show()

# %% [markdown]
# ## 8. Conclusiones
# * La nubosidad tiene asimetría negativa: **intervalos iguales** deja casi todo el país en las dos clases más altas y esconde la variación andina; **cuantiles** reparte bien los municipios pero junta valores muy distintos en la clase baja.
# * **Fisher-Jenks** (rupturas naturales óptimas) tiene el menor ADCM entre los esquemas de 5 clases, por eso es el que se usa en los mapas de los demás cuadernos.
# * La tasa de meses de bajo rendimiento no dibuja un gradiente norte-sur claro en el mapa: coincide con el resultado de Moran (03) de que entre plantas el patrón espacial es débil.

# %%
tabla_adcm.to_csv(SALIDA / "datos" / "coropletas_adcm.csv", index=False)
