# %% [markdown]
# # 18 · Bases de datos geoespaciales
#
# Capítulo «Bases de datos geoespaciales» (`18_DB`) del libro.
#
# Todo el trabajo queda reunido en una **base de datos espacial** en formato GeoPackage (`.gpkg`): un archivo SQLite con el estándar OGC que abren QGIS, ArcGIS, geopandas (`gpd.read_file`) y que se puede cargar a PostGIS con `ogr2ogr`. Contenido:
#
# | Capa / tabla | Tipo | Contenido |
# |---|---|---|
# | `plantas` | puntos | 118 plantas, con capacidad, FP medio, tasa de bajo rendimiento y los coeficientes locales del MGWR |
# | `municipios_con_plantas` | polígonos | 49 municipios, variables climáticas y riesgo relativo BYM |
# | `departamentos` | polígonos | límites departamentales |
# | `plantas_mes` | tabla | panel de 1 929 plantas-mes |
# | `comparacion_modelos` | tabla | métricas de los modelos de los cuadernos 11 a 17 |
#
# Luego se consulta con **SQL**: selección, filtros, `ALTER` / `UPDATE ... CASE`, agregaciones con `GROUP BY`, uniones (`JOIN`), vistas y **funciones espaciales** con los nombres de PostGIS (`ST_Distance`, `ST_DWithin`, `ST_Within`, `ST_Area`...). En SQLite esas funciones se registran desde Python; en PostGIS ya vienen incorporadas, y para cada consulta se muestra su versión PostGIS.
#
# Al final se exportan las plantas como **GeoJSON** (el formato de documentos de MongoDB y de las API web) y se hace una consulta tipo `$near`.

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from herramientas_espaciales import *
from modelos_avanzados import escribir_gpkg, conectar_espacial, texto_a_imagen

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "18_base_datos"
SAL = SALIDA / "figuras" / "salidas"
FIG.mkdir(parents=True, exist_ok=True); SAL.mkdir(parents=True, exist_ok=True)
BD = SALIDA / "base_datos_solar.gpkg"

def consulta(con, sql, titulo=None, imagen=None, filas=25):
    """Ejecuta una consulta, la imprime como en una consola SQL y opcionalmente la guarda como imagen."""
    df = pd.read_sql_query(sql, con)
    texto = f"sqlite> {sql.strip()}\n\n" + (df.head(filas).round(4).to_string(index=False) if len(df) else "(0 filas)")
    if len(df) > filas:
        texto += f"\n... ({len(df)} filas)"
    print(texto)
    if imagen:
        texto_a_imagen((titulo + "\n\n" if titulo else "") + texto, SAL / imagen)
    return df

# %% [markdown]
# ## 1. Construcción de la base de datos

# %%
todas = leer_gpkg(PROC / "plantas_solares.gpkg")
cap = pd.read_csv(PROC / "xm_capacidad.csv").set_index("codigo_xm")["capacidad_mw"]
pl = pd.read_csv(SALIDA / "datos" / "plantas.csv")
mg = pd.read_csv(SALIDA / "datos" / "mgwr_estacional_plantas.csv")
plantas = pd.DataFrame({"codigo_xm": todas["codigo_xm"], "nombre": todas["nombre_xm"], "departamento": todas["departamento"],
                        "lon": todas["lon"], "lat": todas["lat"], "capacidad_mw": todas["codigo_xm"].map(cap)})
plantas = plantas.merge(pl[["codigo_xm", "municipio", "tipo_regimen", "fp_medio", "tasa_bajo", "nub_anual", "rad_ideam"]], on="codigo_xm", how="left")
plantas = plantas.merge(mg[["codigo_xm", "mgwr_Anom_nubosidad", "mgwr_Anom_Ra"]], on="codigo_xm", how="left")
plantas["en_modelo"] = plantas["fp_medio"].notna().astype(int)
plantas["geometry"] = list(zip(plantas["lon"], plantas["lat"]))

mun = leer_gpkg(PROC / "municipios.gpkg")
var_mun = pd.read_csv(SALIDA / "datos" / "municipios_variables.csv", index_col="id_mun")
mun = mun.join(var_mun.drop(columns=[c for c in var_mun.columns if c in mun.columns]))
mp = mun[mun.tiene_plantas.fillna(False).astype(bool)].copy()
municipios = pd.DataFrame({"municipio": mp["shapeName"], "departamento": mp["departamento"], "nubosidad": mp["nubosidad"],
                           "precip_anual": mp["precip_anual"], "rad_ideam": mp["rad_ideam"], "n_plantas": mp["n_plantas"].astype(int),
                           "n_bajo": mp["n_bajo"].astype(int), "n_meses": mp["n_meses"].astype(int), "geometry": mp.geometry.values})
dep = leer_gpkg(PROC / "departamentos.gpkg")
departamentos = pd.DataFrame({"departamento": dep["shapeName"], "geometry": dep.geometry.values})
pm = pd.read_csv(SALIDA / "datos" / "plantas_mes.csv")
panel = pm[["codigo_xm", "mes", "mes_num", "factor_planta", "fp_relativo", "bajo_rend", "nubosidad", "nub_anom", "pre_anom", "Ra_anom"]]

comp = []
for archivo, etiqueta in [("regresion_espacial_plantas_comparacion.csv", "11 Regresión espacial"), ("gwr_mgwr_comparacion.csv", "13 GWR/MGWR"),
                          ("interpolacion_validacion_cruzada.csv", "14 Interpolación"), ("car_jerarquicos_comparacion.csv", "12 CAR/jerárquicos"),
                          ("gpboost_validacion.csv", "17 GPBoost")]:
    ruta = SALIDA / "datos" / archivo
    if ruta.exists():
        d = pd.read_csv(ruta, header=[0, 1] if "gpboost" in archivo else 0)
        d.columns = [" ".join(map(str, c)).strip() if isinstance(c, tuple) else c for c in d.columns]
        comp.append(d.assign(cuaderno=etiqueta).rename(columns={d.columns[0]: "modelo"}))
comparacion = pd.concat(comp, ignore_index=True)
comparacion = comparacion[["cuaderno", "modelo"] + [c for c in ["AIC", "AICc", "DIC", "WAIC", "RMSE", "R²", "Pseudo R²", "Moran resid."] if c in comparacion]]

escribir_gpkg(BD, {"plantas": plantas, "municipios_con_plantas": municipios, "departamentos": departamentos,
                   "plantas_mes": panel, "comparacion_modelos": comparacion})
print(f"Base de datos escrita: {BD.name} ({BD.stat().st_size / 1e6:.1f} MB)")
con = conectar_espacial(BD)
_ = consulta(con, "SELECT table_name, data_type, srs_id FROM gpkg_contents", "Contenido del GeoPackage", "18_contenido.png")

# %% [markdown]
# ## 2. Consultas SQL básicas
# ### 2.1 Selección con filtro
# *Plantas del modelo con factor de planta medio superior a 0,24, ordenadas.*
# ```sql
# -- PostGIS: idéntica
# SELECT nombre, departamento, capacidad_mw, fp_medio FROM plantas WHERE fp_medio > 0.24 ORDER BY fp_medio DESC;
# ```

# %%
_ = consulta(con, """SELECT nombre, departamento, ROUND(capacidad_mw, 1) AS mw, ROUND(fp_medio, 4) AS fp_medio, ROUND(tasa_bajo, 3) AS tasa_bajo
FROM plantas WHERE fp_medio > 0.24 ORDER BY fp_medio DESC""", "Consulta 1: plantas con FP medio > 0,24", "18_q1_filtro.png", filas=15)

# %% [markdown]
# ### 2.2 Nueva columna con `ALTER TABLE` y `UPDATE ... CASE`
# Clasificación de la sensibilidad local a la nubosidad estimada por el MGWR (cuaderno 13).

# %%
con.execute("ALTER TABLE plantas ADD COLUMN sensibilidad_nub TEXT")
con.execute("""UPDATE plantas SET sensibilidad_nub = CASE
    WHEN mgwr_Anom_nubosidad IS NULL THEN 'sin modelo'
    WHEN mgwr_Anom_nubosidad < -0.7 THEN 'alta'
    WHEN mgwr_Anom_nubosidad < -0.4 THEN 'media'
    ELSE 'baja' END""")
con.commit()
_ = consulta(con, """SELECT sensibilidad_nub, COUNT(*) AS plantas, ROUND(AVG(tasa_bajo), 3) AS tasa_bajo_media,
       ROUND(AVG(mgwr_Anom_nubosidad), 3) AS coef_mgwr_medio
FROM plantas GROUP BY sensibilidad_nub ORDER BY coef_mgwr_medio""", "Consulta 2: ALTER + UPDATE CASE + GROUP BY", "18_q2_case.png")

# %% [markdown]
# ### 2.3 Agregación por departamento

# %%
_ = consulta(con, """SELECT departamento, COUNT(*) AS plantas, ROUND(SUM(capacidad_mw), 0) AS mw_total,
       ROUND(AVG(fp_medio), 4) AS fp_medio, ROUND(AVG(tasa_bajo), 3) AS tasa_bajo
FROM plantas WHERE en_modelo = 1
GROUP BY departamento HAVING COUNT(*) >= 3 ORDER BY mw_total DESC""", "Consulta 3: agregación por departamento", "18_q3_groupby.png")

# %% [markdown]
# ### 2.4 Unión (`JOIN`) del panel con las plantas: estacionalidad del bajo rendimiento por régimen

# %%
estac = consulta(con, """SELECT p.tipo_regimen, m.mes_num, COUNT(*) AS n, ROUND(AVG(m.bajo_rend) * 100, 1) AS pct_bajo,
       ROUND(AVG(m.nub_anom), 2) AS anom_nub
FROM plantas_mes m JOIN plantas p ON p.codigo_xm = m.codigo_xm
GROUP BY p.tipo_regimen, m.mes_num ORDER BY p.tipo_regimen, m.mes_num""", "Consulta 4: JOIN panel–plantas", "18_q4_join.png", filas=24)
fig, ax = plt.subplots(figsize=(9, 3.8))
for reg, c in [("Bimodal", "#4c72b0"), ("Monomodal", "#dd8452")]:
    d = estac[estac.tipo_regimen == reg]
    ax.plot(d.mes_num, d.pct_bajo, "o-", color=c, label=reg)
ax.set_xticks(range(1, 13)); ax.set_xlabel("Mes"); ax.set_ylabel("% de meses de bajo rendimiento"); ax.legend(); ax.grid(True, ls="--", alpha=0.4)
ax.set_title("Resultado de la consulta 4"); plt.tight_layout(); guardar_figura(fig, FIG / "consulta_estacionalidad.png"); plt.show()

# %% [markdown]
# ### 2.5 Vista

# %%
con.execute("DROP VIEW IF EXISTS v_plantas_criticas")
con.execute("""CREATE VIEW v_plantas_criticas AS
SELECT codigo_xm, nombre, departamento, tasa_bajo, sensibilidad_nub, geom FROM plantas
WHERE tasa_bajo > 0.15 AND sensibilidad_nub IN ('alta', 'media')""")
_ = consulta(con, "SELECT codigo_xm, nombre, departamento, ROUND(tasa_bajo, 3) AS tasa_bajo, sensibilidad_nub FROM v_plantas_criticas ORDER BY tasa_bajo DESC",
             "Consulta 5: vista de plantas críticas", "18_q5_vista.png")

# %% [markdown]
# ## 3. Consultas espaciales
# ### 3.1 Geometría y coordenadas: `ST_GeometryType`, `ST_X`, `ST_Y`, `ST_Area`
# ```sql
# -- PostGIS
# SELECT municipio, ST_Area(geom::geography) / 1e6 AS area_km2, n_plantas / (ST_Area(geom::geography) / 1e9) AS plantas_1000km2 FROM municipios_con_plantas;
# ```

# %%
_ = consulta(con, """SELECT municipio, departamento, ST_GeometryType(geom) AS tipo, ROUND(ST_Area(geom), 0) AS area_km2, n_plantas,
       ROUND(n_plantas * 1000.0 / ST_Area(geom), 2) AS plantas_por_1000km2
FROM municipios_con_plantas ORDER BY plantas_por_1000km2 DESC LIMIT 10""", "Consulta 6: ST_Area — densidad de plantas por municipio", "18_q6_area.png")

# %% [markdown]
# ### 3.2 Distancias: plantas a menos de 50 km de cada planta (`ST_DWithin`)
# ```sql
# -- PostGIS (geography: distancias en metros sobre el elipsoide)
# SELECT a.nombre, COUNT(b.*) AS vecinas_50km, MIN(ST_Distance(a.geom::geography, b.geom::geography)) / 1000 AS mas_cercana_km
# FROM plantas a JOIN plantas b ON a.fid <> b.fid AND ST_DWithin(a.geom::geography, b.geom::geography, 50000)
# GROUP BY a.nombre ORDER BY vecinas_50km DESC;
# ```

# %%
_ = consulta(con, """SELECT a.nombre, a.departamento, COUNT(*) AS vecinas_50km,
       ROUND(MIN(ST_Distance(a.geom, b.geom)), 1) AS mas_cercana_km
FROM plantas a JOIN plantas b ON a.fid <> b.fid AND ST_DWithin(a.geom, b.geom, 50)
GROUP BY a.fid ORDER BY vecinas_50km DESC LIMIT 12""", "Consulta 7: ST_DWithin — plantas vecinas a menos de 50 km", "18_q7_dwithin.png")

# %% [markdown]
# ### 3.3 Unión espacial punto en polígono (`ST_Within`): ¿en qué departamento cae cada planta?
# Sirve para verificar el atributo `departamento` que venía de XM contra la geometría.
# ```sql
# -- PostGIS
# SELECT d.departamento, COUNT(p.*) FROM departamentos d JOIN plantas p ON ST_Within(p.geom, d.geom) GROUP BY d.departamento;
# ```

# %%
sj = consulta(con, """SELECT d.departamento AS depto_geometria, COUNT(*) AS plantas, ROUND(SUM(p.capacidad_mw), 0) AS mw,
       SUM(CASE WHEN p.departamento IS NOT NULL AND p.departamento <> d.departamento THEN 1 ELSE 0 END) AS discrepancias_atributo
FROM plantas p JOIN departamentos d ON ST_Within(p.geom, d.geom)
GROUP BY d.departamento ORDER BY plantas DESC""", "Consulta 8: ST_Within — unión espacial plantas–departamentos", "18_q8_within.png")

# %% [markdown]
# ### 3.4 Mapa a partir de una consulta
# Las plantas de la vista `v_plantas_criticas` y los municipios con más meses de bajo rendimiento, leídos directamente de la base de datos.

# %%
crit = pd.read_sql_query("SELECT ST_X(geom) AS lon, ST_Y(geom) AS lat, nombre FROM v_plantas_criticas", con)
todas_q = pd.read_sql_query("SELECT ST_X(geom) AS lon, ST_Y(geom) AS lat, en_modelo FROM plantas", con)
mq = pd.read_sql_query("SELECT fid, n_bajo * 1.0 / n_meses AS tasa FROM municipios_con_plantas", con)
fig, ax = plt.subplots(figsize=(8, 9))
dibujar_poligonos(ax, dep.geometry.tolist(), facecolor="#f4f4f4", edgecolor="0.55", linewidth=0.35)
pc = dibujar_poligonos(ax, municipios.geometry.tolist(), valores=mq["tasa"].values * 100, cmap="OrRd", edgecolor="0.3", linewidth=0.2, zorder=2)
plt.colorbar(pc, ax=ax, shrink=0.55, label="% de meses de bajo rendimiento (municipio)")
ax.scatter(todas_q.lon, todas_q.lat, s=10, c="0.35", zorder=3, label="Plantas")
ax.scatter(crit.lon, crit.lat, s=70, facecolor="none", edgecolor="#c44e52", linewidth=1.8, zorder=4, label="v_plantas_criticas")
ax.legend(loc="lower left"); formato_mapa(ax, "Mapa construido con consultas SQL a la base de datos", extension=(-78, -70.2, 1.8, 12.3))
plt.tight_layout(); guardar_figura(fig, FIG / "mapa_desde_sql.png"); plt.show()
con.close()

# %% [markdown]
# ## 4. GeoJSON: las plantas como documentos
# Cada planta es un documento `Feature` con su geometría y sus propiedades; así se guardan en MongoDB (índice `2dsphere`) o se publican en una API web. La consulta `$near` de MongoDB (plantas más cercanas a un punto) se replica en Python.
# ```javascript
# // MongoDB
# db.plantas.createIndex({geometry: "2dsphere"})
# db.plantas.find({geometry: {$near: {$geometry: {type: "Point", coordinates: [-74.78, 10.96]}, $maxDistance: 60000}}})
# ```

# %%
props = ["codigo_xm", "nombre", "departamento", "capacidad_mw", "fp_medio", "tasa_bajo", "mgwr_Anom_nubosidad"]
fc = {"type": "FeatureCollection", "features": [
    {"type": "Feature", "geometry": {"type": "Point", "coordinates": [float(r.lon), float(r.lat)]},
     "properties": {k: (None if pd.isna(getattr(r, k)) else (float(getattr(r, k)) if isinstance(getattr(r, k), (float, np.floating)) else getattr(r, k))) for k in props}}
    for r in plantas.itertuples()]}
with open(SALIDA / "plantas_solares.geojson", "w", encoding="utf-8") as f:
    json.dump(fc, f, ensure_ascii=False, indent=1)
print(json.dumps(fc["features"][0], ensure_ascii=False, indent=2))

def cerca(fc, lon, lat, max_km):
    out = []
    for ft in fc["features"]:
        x, y = ft["geometry"]["coordinates"]
        lo1, la1, lo2, la2 = map(np.radians, (lon, lat, x, y))
        d = 2 * 6371 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))
        if d <= max_km:
            out.append({**ft["properties"], "distancia_km": round(float(d), 1)})
    return pd.DataFrame(out).sort_values("distancia_km")

near = cerca(fc, -74.78, 10.96, 60)   # Barranquilla
txt = "db.plantas.find({geometry: {$near: {$geometry: {type: 'Point', coordinates: [-74.78, 10.96]}, $maxDistance: 60000}}})\n\n" + \
      near[["nombre", "departamento", "capacidad_mw", "distancia_km"]].round(2).to_string(index=False)
print("\n" + txt)
_ = texto_a_imagen(txt, SAL / "18_geojson_near.png")

# %% [markdown]
# ## 5. Uso de la base de datos fuera de este cuaderno
# ```python
# import geopandas as gpd
# plantas = gpd.read_file("resultados/analisis_espacial/base_datos_solar.gpkg", layer="plantas")
# ```
# ```bash
# # Cargar a PostgreSQL/PostGIS
# ogr2ogr -f PostgreSQL PG:"dbname=solar user=postgres" resultados/analisis_espacial/base_datos_solar.gpkg
# ```
# En QGIS: *Capa → Añadir capa → Añadir capa vectorial* y elegir el `.gpkg`; aparecen las capas y la vista `v_plantas_criticas` (como tabla).
