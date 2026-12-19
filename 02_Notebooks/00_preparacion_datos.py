# %% [markdown]
# # 00 · Preparación de datos para el análisis espacial
#
# **Proyecto:** Influencia de la nubosidad y la precipitación en el factor de planta de los parques solares fotovoltaicos de Colombia.
#
# Este notebook arma las tres bases que usan los demás notebooks, siguiendo los tres tipos de datos espaciales del curso:
#
# | Tipo | Unidad | Contenido |
# |---|---|---|
# | **Punto** | planta-mes y planta | factor de planta (XM), nubosidad (EarthEnv/MODIS), precipitación (CHIRPS), radiación (IDEAM), radiación extraterrestre |
# | **Área** | municipio | nubosidad y precipitación medias (estadística zonal), radiación IDEAM, número de meses de bajo rendimiento y meses observados |
# | **Superficie** | malla de 0,05° (~5 km) | nubosidad mensual, precipitación mensual (climatología 2019–2024), radiación IDEAM, radiación extraterrestre |
#
# **Variable respuesta binaria.** La variable binaria es el **mes de bajo rendimiento**: un mes en que el factor de planta cae más de un 15 % por debajo del factor de planta típico (mediana) de esa misma planta. Al comparar cada planta consigo misma se descuentan las diferencias de tecnología, seguidores, inclinación o tamaño.

# %%
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm

from herramientas_espaciales import *

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})

RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
CRUDOS = RAIZ / "datos" / "crudos"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
DATOS_SAL = SALIDA / "datos"
FIG = SALIDA / "figuras" / "00_preparacion"
for d in (DATOS_SAL, FIG):
    d.mkdir(parents=True, exist_ok=True)

UMBRAL_BAJO = 0.85     # mes de bajo rendimiento: FP < 0.85 x mediana de la planta
UMBRAL_FALLA = 0.40    # FP < 0.40 x mediana se considera falla técnica / limitación, no clima
MIN_DIAS = 25          # días con dato mínimos para aceptar un mes
MIN_MESES = 6          # meses válidos mínimos por planta

# %% [markdown]
# ## 1. Datos tipo punto: plantas y factor de planta mensual (XM)

# %%
panel = pd.read_csv(PROC / "panel_plantas_mes.csv")
plantas_gpkg = leer_gpkg(PROC / "plantas_solares.gpkg")
print(f"Panel original: {len(panel):,} plantas-mes de {panel.codigo_xm.nunique()} plantas, {panel.mes.min()} a {panel.mes.max()}")
panel.head()

# %% [markdown]
# ### 1.1 Control de calidad
#
# * Se excluyen los **autogeneradores** (`AUTOG ...`): XM registra su energía neta entregada a la red, descontado el autoconsumo, por lo que su factor de planta no representa la producción solar.
# * Se excluyen plantas con factor de planta mediano < 0,12 (capacidad mal registrada) y plantas con menos de 6 meses válidos.
# * Se excluyen meses con menos de 25 días con dato y los dos primeros meses de operación de cada planta (puesta en marcha).
# * Los meses con FP < 40 % de la mediana de la planta se marcan como **falla técnica o limitación** (mantenimiento, restricciones de red) y se dejan fuera de los modelos de clima.

# %%
p = panel.copy()
p["fecha"] = pd.to_datetime(p["mes"] + "-01")
p["autog"] = p["nombre_xm"].str.upper().str.contains("AUTOG")
p = p.sort_values(["codigo_xm", "fecha"])
p["orden_mes"] = p.groupby("codigo_xm").cumcount()

filtros = pd.Series({"Panel original": len(p)})
p = p[p["factor_planta"].notna()]
filtros["Con factor de planta"] = len(p)
p = p[~p["autog"]]
filtros["Sin autogeneradores"] = len(p)
p = p[p["dias_con_dato"] >= MIN_DIAS]
filtros[f"Con ≥ {MIN_DIAS} días de dato"] = len(p)
p = p[p["orden_mes"] >= 2]
filtros["Sin los 2 primeros meses"] = len(p)

med = p.groupby("codigo_xm")["factor_planta"].median().rename("fp_mediana")
p = p.merge(med, on="codigo_xm")
p["fp_relativo"] = p["factor_planta"] / p["fp_mediana"]
p["falla_tecnica"] = p["fp_relativo"] < UMBRAL_FALLA
p = p[p["fp_mediana"] >= 0.12]
filtros["Plantas con FP mediano ≥ 0,12"] = len(p)
p = p[~p["falla_tecnica"]]
filtros["Sin meses de falla técnica"] = len(p)
n_meses = p.groupby("codigo_xm").size()
p = p[p["codigo_xm"].isin(n_meses[n_meses >= MIN_MESES].index)]
filtros[f"Plantas con ≥ {MIN_MESES} meses"] = len(p)

# Mediana recalculada sin meses de falla
med = p.groupby("codigo_xm")["factor_planta"].median().rename("fp_mediana")
p = p.drop(columns="fp_mediana").merge(med, on="codigo_xm")
p["fp_relativo"] = p["factor_planta"] / p["fp_mediana"]
p["bajo_rend"] = (p["fp_relativo"] < UMBRAL_BAJO).astype(int)

print(filtros.to_frame("Registros").to_string())
print(f"\nBase final: {len(p):,} plantas-mes, {p.codigo_xm.nunique()} plantas")
print(f"Meses de bajo rendimiento: {p.bajo_rend.sum()} ({100 * p.bajo_rend.mean():.1f} %)")

# %% [markdown]
# ## 2. Datos tipo superficie
#
# ### 2.1 Frecuencia de nubes MODIS (EarthEnv, ~1 km, climatología mensual 2000–2014)
# Los valores del ráster vienen multiplicados por 100 (7683 = 76,83 % de días nublados).

# %%
nubes = {}
for m in range(1, 13):
    arr, tr_nub = leer_geotiff(CRUDOS / "earthenv_nubes" / f"nubes_{m:02d}_colombia.tif")
    nubes[m] = arr / 100.0
nub_anual, _ = leer_geotiff(CRUDOS / "earthenv_nubes" / "nubes_anual_colombia.tif")
nub_anual = nub_anual / 100.0
print("Forma:", nub_anual.shape, "| transform (x0, dx, y0, dy):", tr_nub)
print(f"Nubosidad anual: {np.nanmin(nub_anual):.1f} – {np.nanmax(nub_anual):.1f} %")

# %% [markdown]
# ### 2.2 Precipitación mensual CHIRPS v2.0 (0,05°, 2019–2024)

# %%
lista, fechas = [], []
for anio in range(2019, 2025):
    datos, coords = leer_netcdf(CRUDOS / "chirps_mensual" / f"chirps_{anio}_01-12.nc", "precip")
    lista.append(datos)
    fechas += [f"{anio}-{m:02d}" for m in range(1, 13)]
chirps = np.concatenate(lista, axis=0)          # (72, lat, lon)
lat_ch, lon_ch = coords["latitude"], coords["longitude"]
# Ordenar de norte a sur para usar la misma convención de los rásteres
if lat_ch[0] < lat_ch[-1]:
    chirps = chirps[:, ::-1, :]
    lat_ch = lat_ch[::-1]
dlon = float(np.diff(lon_ch).mean()); dlat = float(np.diff(lat_ch).mean())
tr_ch = (lon_ch[0] - dlon / 2, dlon, lat_ch[0] - dlat / 2, dlat)
chirps_clim = np.stack([np.nanmean(chirps[m - 1::12], axis=0) for m in range(1, 13)])  # climatología mensual
chirps_anual = chirps_clim.sum(axis=0)
print("CHIRPS:", chirps.shape, "| transform:", tuple(round(v, 4) for v in tr_ch))
print(f"Precipitación anual media 2019–2024: {np.nanmin(chirps_anual):.0f} – {np.nanmax(chirps_anual):.0f} mm")

# %% [markdown]
# ## 3. Variables en cada planta (extracción de las superficies)
#
# * **Nubosidad** (`nubosidad`): frecuencia de nubes EarthEnv del mes calendario (%).
# * **Precipitación** (`precip_clim`): precipitación CHIRPS media 2019–2024 del mes calendario (mm/mes). Se usa la climatología, igual que para la nubosidad, para tener ambas variables en todos los años, incluido 2025. La precipitación del mes exacto (`precip_mes`) se guarda para 2019–2024 como verificación.
# * **Radiación IDEAM** (`rad_ideam`): punto medio de la zona de radiación global multianual (kWh/m²/día).
# * **Radiación extraterrestre** (`Ra`): radiación en el tope de la atmósfera para la latitud y el mes (FAO-56). Controla el ciclo astronómico, para que la nubosidad no se lleve el efecto de la época del año.
# * **Anomalías estacionales**: como la variable respuesta compara cada mes con lo normal de la misma planta, las covariables también se expresan respecto a lo normal de la planta: `nub_anom` = nubosidad del mes − nubosidad media anual de la planta; `pre_anom` = precipitación del mes − promedio mensual de la planta; `Ra_anom` = Ra del mes − Ra media anual en esa latitud.

# %%
pl = plantas_gpkg.set_index("codigo_xm")
p["lon"] = p["codigo_xm"].map(pl["lon"])
p["lat"] = p["codigo_xm"].map(pl["lat"])
p["mes_num"] = p["fecha"].dt.month

# Nubosidad del mes calendario en cada planta
nub_pts = {m: muestrear_raster(nubes[m], tr_nub, p["lon"], p["lat"]) for m in range(1, 13)}
p["nubosidad"] = [nub_pts[m][k] for k, m in enumerate(p["mes_num"])]

# Precipitación: climatología del mes calendario y valor del mes exacto
clim_pts = {m: muestrear_raster(chirps_clim[m - 1], tr_ch, p["lon"], p["lat"]) for m in range(1, 13)}
p["precip_clim"] = [clim_pts[m][k] for k, m in enumerate(p["mes_num"])]
pos_fecha = {f: i for i, f in enumerate(fechas)}
p["precip_mes"] = np.nan
for f, i in pos_fecha.items():
    s = p["mes"] == f
    if s.any():
        p.loc[s, "precip_mes"] = muestrear_raster(chirps[i], tr_ch, p.loc[s, "lon"], p.loc[s, "lat"])

p["rad_ideam"] = p["rad_kwh_m2_dia"]
p["Ra"] = radiacion_extraterrestre(p["lat"], p["mes_num"])
# Promedios anuales en cada planta (media de los 12 meses) y anomalías estacionales
p["nub_anual"] = np.mean([nub_pts[m] for m in range(1, 13)], axis=0)
p["precip_anual"] = muestrear_raster(chirps_anual, tr_ch, p["lon"], p["lat"])
p["nub_anom"] = p["nubosidad"] - p["nub_anual"]                 # puntos porcentuales respecto a la media anual de la planta
p["pre_anom"] = p["precip_clim"] - p["precip_anual"] / 12        # mm/mes respecto al promedio mensual de la planta
ra_media = np.mean([radiacion_extraterrestre(p["lat"], np.full(len(p), m)) for m in range(1, 13)], axis=0)
p["Ra_anom"] = p["Ra"] - ra_media                                # MJ/m²/día respecto a la media anual en esa latitud

print(p[["nubosidad", "precip_clim", "precip_mes", "rad_ideam", "Ra", "elevacion_m", "nub_anom", "pre_anom", "Ra_anom"]].describe().round(2).to_string())

# %% [markdown]
# ### 3.1 Verificación: nubosidad EarthEnv frente a la nubosidad NASA POWER
# NASA POWER solo está disponible para 40 plantas, por eso se usa EarthEnv (cubre todo el país a 1 km). Se compara la climatología de ambas fuentes en las plantas donde coinciden.

# %%
pw = pd.read_csv(PROC / "power_mensual_plantas_201901-202512.csv")
pw["mes_num"] = pw["mes"].str[5:7].astype(int)
clim_pw = pw.groupby(["codigo_xm", "mes_num"])[["CLOUD_AMT", "PRECTOTCORR"]].mean().reset_index()
comp = p.groupby(["codigo_xm", "mes_num"])[["nubosidad", "precip_clim"]].mean().reset_index().merge(clim_pw, on=["codigo_xm", "mes_num"])
r_nub = np.corrcoef(comp["nubosidad"], comp["CLOUD_AMT"])[0, 1]
r_pre = np.corrcoef(comp["precip_clim"], comp["PRECTOTCORR"] * 30.4)[0, 1]

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
ax[0].scatter(comp["CLOUD_AMT"], comp["nubosidad"], s=12, alpha=0.6, color="#4c72b0")
ax[0].set_xlabel("Nubosidad NASA POWER (%)"); ax[0].set_ylabel("Frecuencia de nubes EarthEnv (%)")
ax[0].set_title(f"Nubosidad mensual climatológica (r = {r_nub:.2f})")
ax[1].scatter(comp["PRECTOTCORR"] * 30.4, comp["precip_clim"], s=12, alpha=0.6, color="#55a868")
ax[1].set_xlabel("Precipitación NASA POWER (mm/mes)"); ax[1].set_ylabel("Precipitación CHIRPS (mm/mes)")
ax[1].set_title(f"Precipitación mensual climatológica (r = {r_pre:.2f})")
for a in ax:
    a.grid(True, ls="--", alpha=0.4)
plt.tight_layout()
guardar_figura(fig, FIG / "verificacion_earthenv_power.png")
plt.show()
print(f"{comp.codigo_xm.nunique()} plantas en común | r nubosidad = {r_nub:.3f} | r precipitación = {r_pre:.3f}")

# %% [markdown]
# ## 4. Datos tipo área: municipios, departamentos y zonas del IDEAM

# %%
mun = leer_gpkg(PROC / "municipios.gpkg")
dep = leer_gpkg(PROC / "departamentos.gpkg")
reg_ideam = leer_gpkg(PROC / "regimen_pluviometrico_ideam.gpkg")
rad_zonas = leer_gpkg(PROC / "zonas_radiacion_ideam.gpkg")
geo_mun = mun.geometry.tolist()
geo_dep = dep.geometry.tolist()

# Ubicar cada planta en su municipio y departamento
idx_mun = puntos_en_poligonos(p["lon"], p["lat"], geo_mun)
p["id_mun"] = idx_mun
p["municipio"] = mun["shapeName"].values[idx_mun]
cent_mun = np.array([centroide(g) for g in geo_mun])
idx_dep_mun = puntos_en_poligonos(cent_mun[:, 0], cent_mun[:, 1], geo_dep)
mun["departamento"] = np.where(idx_dep_mun >= 0, dep["shapeName"].values[idx_dep_mun], None)
mun["lon_c"], mun["lat_c"] = cent_mun[:, 0], cent_mun[:, 1]
mun["area_km2"] = [area(proyectar_geometria(g)) / 1e6 for g in geo_mun]
print(f"Plantas sin municipio: {(idx_mun < 0).sum()} | municipios con plantas: {p['id_mun'].nunique()}")

# %% [markdown]
# ### 4.1 Estadística zonal por municipio
# Nubosidad anual, nubosidad de los meses secos y lluviosos, precipitación anual y radiación IDEAM (rasterizada sobre la malla de CHIRPS).

# %%
mun["nubosidad"] = estadistica_zonal(nub_anual, tr_nub, geo_mun)
mun["precip_anual"] = estadistica_zonal(chirps_anual, tr_ch, geo_mun)
# Coeficiente de variación mensual de la precipitación (estacionalidad)
cv_prec = np.nanstd(chirps_clim, axis=0) / np.nanmean(chirps_clim, axis=0)
mun["estacionalidad_precip"] = estadistica_zonal(cv_prec, tr_ch, geo_mun)

# Radiación IDEAM: punto medio del rango de cada zona
def punto_medio(rango):
    try:
        a, b = str(rango).replace(",", ".").split("kWh")[0].split("-")
        return (float(a) + float(b)) / 2
    except Exception:
        return np.nan

rad_zonas["rad_kwh"] = rad_zonas["rango"].apply(punto_medio)
xc, yc = centros_celdas(chirps_anual.shape, tr_ch)
rad_raster = rasterizar_poligonos(rad_zonas.geometry.tolist(), rad_zonas["rad_kwh"].values, xc, yc)
mun["rad_ideam"] = estadistica_zonal(rad_raster, tr_ch, geo_mun)
# Municipios y plantas fuera de las zonas IDEAM (borde costero): se toma la zona más cercana
from scipy.spatial import cKDTree
ok = np.isfinite(rad_raster)
arbol = cKDTree(np.column_stack([xc[ok], yc[ok]]))
sin_rad = mun["rad_ideam"].isna() & mun["nubosidad"].notna()
if sin_rad.any():
    _, j = arbol.query(mun.loc[sin_rad, ["lon_c", "lat_c"]].values)
    mun.loc[sin_rad, "rad_ideam"] = rad_raster[ok][j]
    print(f"Radiación IDEAM completada por vecino más cercano en {sin_rad.sum()} municipios")
# Plantas fuera de las zonas IDEAM (borde costero): se toma la radiación de la zona más cercana
faltan = p["rad_ideam"].isna()
if faltan.any():
    _, j = arbol.query(np.column_stack([p.loc[faltan, "lon"], p.loc[faltan, "lat"]]))
    p.loc[faltan, "rad_ideam"] = rad_raster[ok][j]
    print(f"Radiación IDEAM completada por vecino más cercano en {faltan.sum()} plantas-mes "
          f"({p.loc[faltan, 'codigo_xm'].nunique()} plantas)")
print(rad_zonas["rango"].value_counts().sort_index().to_string())
mun[["shapeName", "departamento", "area_km2", "nubosidad", "precip_anual", "rad_ideam"]].describe().round(2)

# %% [markdown]
# ### 4.2 Agregación de las plantas por municipio
# Para los modelos de área (conteos por municipio):
# * `n_bajo`: número de meses de bajo rendimiento de todas las plantas del municipio (conteo).
# * `n_meses`: número de plantas-mes observadas (exposición; su logaritmo es el *offset*).
# * `fp_medio`: factor de planta medio del municipio.

# %%
agg = p.groupby("id_mun").agg(
    n_plantas=("codigo_xm", "nunique"), n_meses=("codigo_xm", "size"), n_bajo=("bajo_rend", "sum"),
    fp_medio=("factor_planta", "mean"), fp_relativo_sd=("fp_relativo", "std"),
    capacidad_mw=("capacidad_mw", lambda s: s.groupby(p.loc[s.index, "codigo_xm"]).first().sum()),
    elevacion_m=("elevacion_m", "mean"), region_regimen=("regimen", lambda s: s.mode().iat[0]),
)
mun = mun.join(agg, how="left")
mun["tiene_plantas"] = mun["n_meses"].notna()
mun["tasa_bajo"] = mun["n_bajo"] / mun["n_meses"]
cols = ["shapeName", "departamento", "n_plantas", "capacidad_mw", "n_meses", "n_bajo", "tasa_bajo", "fp_medio", "nubosidad", "precip_anual", "rad_ideam"]
mun.loc[mun.tiene_plantas, cols].sort_values("n_meses", ascending=False).head(15).round(3)

# %% [markdown]
# ## 5. Base por planta (promedios)

# %%
plantas = p.groupby("codigo_xm").agg(
    nombre=("nombre_xm", "first"), departamento=("departamento", "first"), municipio=("municipio", "first"),
    id_mun=("id_mun", "first"), regimen=("regimen", "first"), lon=("lon", "first"), lat=("lat", "first"),
    capacidad_mw=("capacidad_mw", "first"), n_meses=("mes", "size"), fp_medio=("factor_planta", "mean"),
    fp_mediana=("fp_mediana", "first"), n_bajo=("bajo_rend", "sum"), tasa_bajo=("bajo_rend", "mean"),
    nub_anual=("nub_anual", "first"), precip_anual=("precip_anual", "first"), rad_ideam=("rad_ideam", "first"),
    elevacion_m=("elevacion_m", "first"), inicio=("mes", "min"), fin=("mes", "max"),
).reset_index()
# Región natural a partir del régimen IDEAM (Mm = monomodal, Bm = bimodal)
plantas["tipo_regimen"] = np.where(plantas["regimen"].str.startswith("Mm"), "Monomodal", "Bimodal")
p["tipo_regimen"] = np.where(p["regimen"].str.startswith("Mm"), "Monomodal", "Bimodal")
print(plantas.groupby("tipo_regimen")[["fp_medio", "tasa_bajo", "nub_anual", "precip_anual"]].mean().round(3).to_string())
plantas.describe().round(3)

# %% [markdown]
# ## 6. Malla de superficies (0,05°) para los mapas de predicción
# Se agrega la nubosidad de 1 km a 0,05° (promedio de bloques de 6 × 6 píxeles) y se lleva la precipitación y la radiación a la misma malla.

# %%
f = 6
ny, nx = nub_anual.shape[0] // f, nub_anual.shape[1] // f
def agregar(a):
    return np.nanmean(a[: ny * f, : nx * f].reshape(ny, f, nx, f), axis=(1, 3))
tr_malla = (tr_nub[0], tr_nub[1] * f, tr_nub[2], tr_nub[3] * f)
Xg, Yg = centros_celdas((ny, nx), tr_malla)
mascara = mascara_poligonos(geo_dep, Xg, Yg)

nub_malla = np.stack([agregar(nubes[m]) for m in range(1, 13)])
pre_malla = np.stack([muestrear_raster(chirps_clim[m - 1], tr_ch, Xg.ravel(), Yg.ravel()).reshape(ny, nx) for m in range(1, 13)])
rad_malla = rasterizar_poligonos(rad_zonas.geometry.tolist(), rad_zonas["rad_kwh"].values, Xg, Yg)
ra_malla = np.stack([radiacion_extraterrestre(Yg, np.full(Yg.shape, m)) for m in range(1, 13)])
# Celdas de Colombia sin zona de radiación IDEAM o sin dato de CHIRPS (costas, ciénagas): vecino más cercano
from scipy.spatial import cKDTree
def rellenar(a2d):
    hueco = mascara & ~np.isfinite(a2d)
    if hueco.any():
        okc = np.isfinite(a2d)
        _, j = cKDTree(np.column_stack([Xg[okc], Yg[okc]])).query(np.column_stack([Xg[hueco], Yg[hueco]]))
        a2d[hueco] = a2d[okc][j]
    return hueco.sum()
print("Celdas rellenadas: radiación", rellenar(rad_malla), "| precipitación", sum(rellenar(pre_malla[m]) for m in range(12)),
      "| nubosidad", sum(rellenar(nub_malla[m]) for m in range(12)))
for a in (nub_malla, pre_malla, ra_malla):
    a[:, ~mascara] = np.nan
rad_malla[~mascara] = np.nan
np.savez_compressed(DATOS_SAL / "superficies_malla_005.npz", nubosidad=nub_malla, precip=pre_malla, rad_ideam=rad_malla,
                    Ra=ra_malla, mascara=mascara, transform=np.array(tr_malla), lon=Xg, lat=Yg)
print(f"Malla: {ny} x {nx} celdas, {mascara.sum():,} celdas dentro de Colombia")

# %% [markdown]
# ## 7. Mapas de la información

# %%
fig, axs = plt.subplots(1, 3, figsize=(16, 6.5))
# Plantas y factor de planta
ax = axs[0]
dibujar_poligonos(ax, geo_dep, facecolor="#f2f0eb", edgecolor="0.55", linewidth=0.5)
sc = ax.scatter(plantas.lon, plantas.lat, c=plantas.fp_medio, s=12 + 3 * np.sqrt(plantas.capacidad_mw) * 4,
                cmap="YlOrRd", edgecolor="k", linewidth=0.4, zorder=3)
plt.colorbar(sc, ax=ax, shrink=0.7, label="Factor de planta medio")
formato_mapa(ax, f"Plantas solares ({len(plantas)})", extension=EXT_COLOMBIA)
flecha_norte(ax)
# Nubosidad
ax = axs[1]
ext_malla = (tr_malla[0], tr_malla[0] + tr_malla[1] * nx, tr_malla[2] + tr_malla[3] * ny, tr_malla[2])
im = ax.imshow(np.ma.masked_invalid(np.nanmean(nub_malla, axis=0)), extent=ext_malla, cmap="Blues", vmin=30, vmax=100)
dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.3", linewidth=0.4)
ax.scatter(plantas.lon, plantas.lat, s=8, color="#d62728", zorder=3)
plt.colorbar(im, ax=ax, shrink=0.7, label="Frecuencia de nubes anual (%)")
formato_mapa(ax, "Nubosidad (EarthEnv / MODIS)", extension=EXT_COLOMBIA)
# Precipitación
ax = axs[2]
im = ax.imshow(np.ma.masked_invalid(np.where(mascara, np.nansum(pre_malla, axis=0), np.nan)), extent=ext_malla, cmap="YlGnBu", vmin=0, vmax=5000)
dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.3", linewidth=0.4)
ax.scatter(plantas.lon, plantas.lat, s=8, color="#d62728", zorder=3)
plt.colorbar(im, ax=ax, shrink=0.7, label="Precipitación anual 2019–2024 (mm)")
formato_mapa(ax, "Precipitación (CHIRPS)", extension=EXT_COLOMBIA)
plt.tight_layout()
guardar_figura(fig, FIG / "mapas_datos.png")
plt.show()

# %%
fig, axs = plt.subplots(1, 3, figsize=(16, 6.5))
for ax, col, cmap, tit in zip(axs, ["nubosidad", "precip_anual", "rad_ideam"], ["Blues", "YlGnBu", "YlOrRd"],
                              ["Nubosidad media por municipio (%)", "Precipitación anual por municipio (mm)", "Radiación IDEAM por municipio (kWh/m²/día)"]):
    pc = dibujar_poligonos(ax, geo_mun, valores=mun[col], cmap=cmap, edgecolor="none", linewidth=0)
    dibujar_poligonos(ax, geo_dep, facecolor="none", edgecolor="0.3", linewidth=0.4)
    plt.colorbar(pc, ax=ax, shrink=0.7)
    formato_mapa(ax, tit, extension=EXT_COLOMBIA)
plt.tight_layout()
guardar_figura(fig, FIG / "mapas_municipios.png")
plt.show()

# %% [markdown]
# ### 7.1 Ciclo anual del factor de planta y de la nubosidad por tipo de régimen

# %%
ciclo = p.groupby(["tipo_regimen", "mes_num"]).agg(fp_rel=("fp_relativo", "mean"), nub=("nubosidad", "mean"),
                                                   pre=("precip_clim", "mean"), bajo=("bajo_rend", "mean")).reset_index()
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
colores_reg = {"Monomodal": "#dd8452", "Bimodal": "#4c72b0"}
for reg, d in ciclo.groupby("tipo_regimen"):
    axs[0].plot(d.mes_num, d.fp_rel, marker="o", color=colores_reg[reg], label=reg)
    axs[1].plot(d.mes_num, d.nub, marker="o", color=colores_reg[reg], label=reg)
    axs[2].bar(d.mes_num + (-0.2 if reg == "Bimodal" else 0.2), d.bajo * 100, width=0.4, color=colores_reg[reg], label=reg)
axs[0].set_ylabel("FP / mediana de la planta"); axs[0].set_title("Factor de planta relativo")
axs[1].set_ylabel("Frecuencia de nubes (%)"); axs[1].set_title("Nubosidad")
axs[2].set_ylabel("% de meses"); axs[2].set_title("Meses de bajo rendimiento")
for a in axs:
    a.set_xticks(range(1, 13)); a.set_xticklabels(list("EFMAMJJASOND")); a.grid(True, ls="--", alpha=0.4); a.legend()
plt.tight_layout()
guardar_figura(fig, FIG / "ciclo_anual_regimen.png")
plt.show()

# %% [markdown]
# ## 8. Guardar las bases

# %%
cols_p = ["codigo_xm", "nombre_xm", "mes", "mes_num", "lon", "lat", "departamento", "municipio", "id_mun", "regimen",
          "tipo_regimen", "capacidad_mw", "energia_mwh", "factor_planta", "fp_mediana", "fp_relativo", "bajo_rend",
          "nubosidad", "precip_clim", "precip_mes", "rad_ideam", "Ra", "elevacion_m", "nub_anual", "precip_anual",
          "nub_anom", "pre_anom", "Ra_anom"]
p[cols_p].to_csv(DATOS_SAL / "plantas_mes.csv", index=False)
plantas.to_csv(DATOS_SAL / "plantas.csv", index=False)
mun.drop(columns="geometry").to_csv(DATOS_SAL / "municipios_variables.csv", index=True, index_label="id_mun")
print("Archivos guardados en", DATOS_SAL.resolve())
for f_ in sorted(DATOS_SAL.iterdir()):
    print(f"  {f_.name:35s} {f_.stat().st_size / 1e3:8.1f} kB")
