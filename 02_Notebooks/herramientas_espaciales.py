"""
herramientas_espaciales.py
==========================

Funciones de apoyo para el análisis geoespacial de los parques solares de Colombia.

Todo está escrito con numpy, pandas, scipy, scikit-learn y matplotlib, para que los
notebooks corran en cualquier entorno de Anaconda sin instalar librerías de GIS.
Cada función indica entre paréntesis su equivalente en las librerías que se usan en
el libro del curso (geopandas, libpysal, esda, pointpats, spreg, mgwr, CARBayes...).

Secciones
---------
1. Lectura de datos espaciales (GeoPackage, GeoTIFF, NetCDF)
2. Geometría: proyección, áreas, centroides, punto en polígono
3. Gráficas de mapas
4. Superficies: muestreo de rásteres y estadística zonal
5. Patrones de puntos (centrografía, Ripley G, F, K)
6. Matrices de pesos espaciales (Queen, Rook, KNN, banda de distancia)
7. Autocorrelación espacial (Moran global, Moran local / LISA)
8. Modelos lineales generalizados (Gaussiano, Binomial, Poisson, Binomial Negativa, ZIP, ZINB)
9. Regresión espacial (SLX, SAR, SEM, SDM, SDEM) y OLS por regímenes
10. Regresión geográficamente ponderada (GWR)
11. Modelo CAR de Leroux bayesiano (MCMC)
12. Geoestadística: semivariograma y kriging ordinario
"""

from __future__ import annotations

import sqlite3
import struct
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, sparse, special, stats
from scipy.spatial import cKDTree

import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath


# =============================================================================
# 1. LECTURA DE DATOS ESPACIALES
# =============================================================================

def _leer_wkb(buf, pos=0):
    """Lee una geometría WKB. Devuelve (geometria, nueva_posicion).

    Puntos -> tupla (x, y)
    Polígonos -> lista de polígonos; cada polígono es una lista de anillos (arrays N x 2)
    Líneas -> lista de arrays N x 2
    """
    orden = buf[pos]
    e = "<" if orden == 1 else ">"
    pos += 1
    tipo = struct.unpack_from(e + "I", buf, pos)[0]
    pos += 4
    # Dimensiones Z / M (ISO y EWKB)
    tiene_z = (tipo & 0x80000000) != 0 or (1000 <= tipo % 10000 < 2000) or (3000 <= tipo % 10000 < 4000)
    tiene_m = (tipo & 0x40000000) != 0 or (2000 <= tipo % 10000 < 4000)
    tipo_base = (tipo & 0x0FFFFFFF) % 1000
    ndim = 2 + int(tiene_z) + int(tiene_m)

    def leer_puntos(pos):
        n = struct.unpack_from(e + "I", buf, pos)[0]
        pos += 4
        arr = np.frombuffer(buf, dtype=e + "f8", count=n * ndim, offset=pos).reshape(n, ndim)[:, :2]
        return np.array(arr, dtype=float), pos + 8 * n * ndim

    if tipo_base == 1:  # Point
        xy = struct.unpack_from(e + "d" * ndim, buf, pos)[:2]
        return (float(xy[0]), float(xy[1])), pos + 8 * ndim
    if tipo_base == 2:  # LineString
        pts, pos = leer_puntos(pos)
        return [pts], pos
    if tipo_base == 3:  # Polygon
        nr = struct.unpack_from(e + "I", buf, pos)[0]
        pos += 4
        anillos = []
        for _ in range(nr):
            r, pos = leer_puntos(pos)
            anillos.append(r)
        return [anillos], pos
    if tipo_base in (4, 5, 6):  # Multi*
        ng = struct.unpack_from(e + "I", buf, pos)[0]
        pos += 4
        partes = []
        for _ in range(ng):
            g, pos = _leer_wkb(buf, pos)
            if tipo_base == 4:
                partes.append(g)
            else:
                partes.extend(g)
        return partes, pos
    raise ValueError(f"Tipo WKB no soportado: {tipo}")


def _gpkg_a_geometria(blob):
    """Convierte el binario de una geometría de GeoPackage en geometría simple."""
    if blob is None:
        return None
    b = bytes(blob)
    if b[:2] != b"GP":
        return _leer_wkb(b, 0)[0]
    flags = b[3]
    env = (flags >> 1) & 0x07
    tam_env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env]
    return _leer_wkb(b, 8 + tam_env)[0]


def leer_gpkg(ruta, capa=None):
    """Lee una capa de un GeoPackage (equivale a geopandas.read_file).

    Devuelve un DataFrame de pandas con la columna 'geometry'.
    Para puntos la geometría es (x, y); para polígonos, una lista de polígonos.
    """
    con = sqlite3.connect(ruta)
    try:
        if capa is None:
            capa = con.execute(
                "SELECT table_name FROM gpkg_contents WHERE data_type='features'"
            ).fetchone()[0]
        col_geom = con.execute(
            "SELECT column_name FROM gpkg_geometry_columns WHERE table_name=?", (capa,)
        ).fetchone()[0]
        df = pd.read_sql_query(f'SELECT * FROM "{capa}"', con)
    finally:
        con.close()
    df["geometry"] = [_gpkg_a_geometria(g) for g in df[col_geom]]
    return df.drop(columns=[col_geom])


def leer_geotiff(ruta):
    """Lee un GeoTIFF de una banda en EPSG:4326 (equivale a rasterio.open().read(1)).

    Devuelve (array, transform) donde transform = (x0, dx, y0, dy) con dy negativo:
    la esquina superior izquierda del píxel (fila i, columna j) es (x0 + j*dx, y0 + i*dy).
    Los valores nodata se devuelven como NaN.
    """
    try:  # 1) rasterio, si está instalado
        import rasterio
        with rasterio.open(ruta) as src:
            a = src.read(1).astype(float)
            t = src.transform
            if src.nodata is not None:
                a[a == src.nodata] = np.nan
            return a, (t.c, t.a, t.f, t.e)
    except ImportError:
        pass
    # 2) Pillow para los datos y lectura directa de las etiquetas GeoTIFF
    from PIL import Image
    im = Image.open(ruta)
    a = np.array(im).astype(float)
    tags = im.tag_v2
    escala = tags.get(33550)
    tie = tags.get(33922)
    nodata = tags.get(42113)
    if nodata is not None:
        nd = float(str(nodata).strip().strip("\x00"))
        a[a == nd] = np.nan
    x0 = tie[3] - tie[0] * escala[0]
    y0 = tie[4] + tie[1] * escala[1]
    return a, (x0, escala[0], y0, -escala[1])


def leer_netcdf(ruta, variable):
    """Lee una variable de un NetCDF clásico (equivale a xarray.open_dataset).

    Devuelve (datos, coordenadas) con coordenadas = dict de arrays (time, latitude, longitude).
    """
    from scipy.io import netcdf_file
    with netcdf_file(ruta, "r", mmap=False) as f:
        v = f.variables[variable]
        datos = np.array(v.data, dtype=float)
        fill = v._attributes.get("_FillValue", v._attributes.get("missing_value"))
        if fill is not None:
            datos[datos == float(fill)] = np.nan
        coords = {d: np.array(f.variables[d].data, dtype=float) for d in v.dimensions if d in f.variables}
    return datos, coords


# =============================================================================
# 2. GEOMETRÍA
# =============================================================================

def _poligonos(geom):
    """Normaliza una geometría poligonal a lista de polígonos (lista de anillos)."""
    if geom is None:
        return []
    if isinstance(geom, tuple):
        return []
    return geom


def proyectar_magna(lon, lat):
    """Proyecta lon/lat (WGS84) a MAGNA-SIRGAS Origen Nacional (EPSG:9377), en metros.

    Transversa de Mercator: lat0 = 4°, lon0 = -73°, k0 = 0.9992, FE = 5 000 000, FN = 2 000 000.
    Fórmulas de Snyder (1987); error < 1 m en Colombia (equivale a GeoDataFrame.to_crs(9377)).
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    a = 6378137.0
    f = 1 / 298.257222101
    e2 = 2 * f - f * f
    ep2 = e2 / (1 - e2)
    k0, lat0, lon0 = 0.9992, np.radians(4.0), np.radians(-73.0)
    FE, FN = 5_000_000.0, 2_000_000.0
    phi = np.radians(lat)
    lam = np.radians(lon)

    def M(p):
        return a * ((1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * p
                    - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * np.sin(2 * p)
                    + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * np.sin(4 * p)
                    - (35 * e2**3 / 3072) * np.sin(6 * p))

    N = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    T = np.tan(phi) ** 2
    C = ep2 * np.cos(phi) ** 2
    A = (lam - lon0) * np.cos(phi)
    x = FE + k0 * N * (A + (1 - T + C) * A**3 / 6 + (5 - 18 * T + T**2 + 72 * C - 58 * ep2) * A**5 / 120)
    y = FN + k0 * (M(phi) - M(lat0) + N * np.tan(phi) * (
        A**2 / 2 + (5 - T + 9 * C + 4 * C**2) * A**4 / 24
        + (61 - 58 * T + T**2 + 600 * C - 330 * ep2) * A**6 / 720))
    return x, y


def proyectar_geometria(geom):
    """Proyecta una geometría completa a EPSG:9377."""
    if isinstance(geom, tuple):
        return tuple(float(v) for v in proyectar_magna(geom[0], geom[1]))
    out = []
    for poli in _poligonos(geom):
        nuevo = []
        for r in poli:
            x, y = proyectar_magna(r[:, 0], r[:, 1])
            nuevo.append(np.column_stack([x, y]))
        out.append(nuevo)
    return out


def _area_anillo(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def area(geom):
    """Área de una geometría poligonal en las unidades de sus coordenadas al cuadrado."""
    tot = 0.0
    for poli in _poligonos(geom):
        tot += abs(_area_anillo(poli[0])) - sum(abs(_area_anillo(h)) for h in poli[1:])
    return tot


def centroide(geom):
    """Centroide (ponderado por área) de una geometría; para puntos devuelve el punto."""
    if isinstance(geom, tuple):
        return geom
    sx = sy = sa = 0.0
    for poli in _poligonos(geom):
        for k, r in enumerate(poli):
            x, y = r[:, 0], r[:, 1]
            cr = x * np.roll(y, -1) - np.roll(x, -1) * y
            a = 0.5 * cr.sum()
            if abs(a) < 1e-15:
                continue
            cx = ((x + np.roll(x, -1)) * cr).sum() / (6 * a)
            cy = ((y + np.roll(y, -1)) * cr).sum() / (6 * a)
            signo = 1 if k == 0 else -1
            aa = signo * abs(a)
            sx += cx * aa
            sy += cy * aa
            sa += aa
    if sa == 0:
        r = _poligonos(geom)[0][0]
        return float(r[:, 0].mean()), float(r[:, 1].mean())
    return sx / sa, sy / sa


def limites(geom):
    """Caja envolvente (xmin, ymin, xmax, ymax)."""
    if isinstance(geom, tuple):
        return geom[0], geom[1], geom[0], geom[1]
    allp = np.vstack([r for poli in _poligonos(geom) for r in poli])
    return allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max()


def _path_geometria(geom):
    """Construye un Path de matplotlib (con huecos) para una geometría poligonal."""
    verts, codes = [], []
    for poli in _poligonos(geom):
        for r in poli:
            if len(r) < 3:
                continue
            verts.append(r)
            c = np.full(len(r), MplPath.LINETO, dtype=np.uint8)
            c[0] = MplPath.MOVETO
            c[-1] = MplPath.CLOSEPOLY
            codes.append(c)
    if not verts:
        return None
    return MplPath(np.vstack(verts), np.concatenate(codes))


def puntos_en_poligonos(x, y, geoms):
    """Para cada punto devuelve el índice (posición) del polígono que lo contiene, o -1.

    Equivale a geopandas.sjoin(puntos, poligonos, predicate='within').
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    res = np.full(len(x), -1, dtype=int)
    for i, g in enumerate(geoms):
        xmin, ymin, xmax, ymax = limites(g)
        cand = np.where((res < 0) & (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax))[0]
        if len(cand) == 0:
            continue
        p = _path_geometria(g)
        dentro = p.contains_points(np.column_stack([x[cand], y[cand]]))
        res[cand[dentro]] = i
    return res


def mascara_poligonos(geoms, xc, yc):
    """Máscara booleana de los centros de celda (xc, yc: mallas 2D) que caen dentro de
    cualquiera de las geometrías (equivale a rasterio.features.geometry_mask)."""
    m = np.zeros(xc.shape, dtype=bool)
    pts = np.column_stack([xc.ravel(), yc.ravel()])
    flat = m.ravel()
    for g in geoms:
        xmin, ymin, xmax, ymax = limites(g)
        sel = np.where((pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) & (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax) & ~flat)[0]
        if len(sel) == 0:
            continue
        flat[sel[_path_geometria(g).contains_points(pts[sel])]] = True
    return flat.reshape(xc.shape)


def puntos_aleatorios_en(geoms, n, semilla=None):
    """Genera n puntos aleatorios uniformes dentro de un conjunto de polígonos (CSR)."""
    rng = np.random.default_rng(semilla)
    paths = [_path_geometria(g) for g in geoms]
    bb = np.array([limites(g) for g in geoms])
    xmin, ymin = bb[:, 0].min(), bb[:, 1].min()
    xmax, ymax = bb[:, 2].max(), bb[:, 3].max()
    out = []
    while sum(len(o) for o in out) < n:
        cand = np.column_stack([rng.uniform(xmin, xmax, 4 * n), rng.uniform(ymin, ymax, 4 * n)])
        ok = np.zeros(len(cand), dtype=bool)
        for p in paths:
            ok |= p.contains_points(cand)
        out.append(cand[ok])
    return np.vstack(out)[:n]


# =============================================================================
# 3. GRÁFICAS DE MAPAS
# =============================================================================

def dibujar_poligonos(ax, geoms, valores=None, cmap="viridis", vmin=None, vmax=None,
                      facecolor="none", edgecolor="0.4", linewidth=0.3, alpha=1.0,
                      colores=None, zorder=1, norm=None):
    """Dibuja polígonos (equivale a GeoDataFrame.plot).

    valores: array numérico para colorear (coroplético). colores: lista de colores ya definidos.
    Devuelve el PatchCollection (útil para la barra de color).
    """
    parches, idx = [], []
    for i, g in enumerate(geoms):
        p = _path_geometria(g)
        if p is not None:
            parches.append(PathPatch(p))
            idx.append(i)
    pc = PatchCollection(parches, edgecolor=edgecolor, linewidth=linewidth, alpha=alpha, zorder=zorder)
    if valores is not None:
        v = np.asarray(valores, dtype=float)[idx]
        pc.set_array(np.ma.masked_invalid(v))
        pc.set_cmap(cmap)
        if norm is not None:
            pc.set_norm(norm)
        else:
            pc.set_clim(vmin if vmin is not None else np.nanmin(v), vmax if vmax is not None else np.nanmax(v))
    elif colores is not None:
        pc.set_facecolor([colores[i] for i in idx])
    else:
        pc.set_facecolor(facecolor)
    ax.add_collection(pc)
    ax.autoscale_view()
    ax.set_aspect("equal")
    return pc


def formato_mapa(ax, titulo=None, ejes=True, extension=None):
    """Formato común para los mapas en grados (lon/lat)."""
    if extension is not None:
        ax.set_xlim(extension[0], extension[1])
        ax.set_ylim(extension[2], extension[3])
    if titulo:
        ax.set_title(titulo, fontsize=12, fontweight="bold")
    if ejes:
        ax.set_xlabel("Longitud (°)")
        ax.set_ylabel("Latitud (°)")
        ax.grid(True, ls="--", lw=0.4, alpha=0.5)
    else:
        ax.set_axis_off()
    ax.set_aspect("equal")


def flecha_norte(ax, x=0.93, y=0.12, tam=0.07):
    """Añade una flecha de norte en coordenadas relativas del eje."""
    ax.annotate("N", xy=(x, y + tam), xytext=(x, y), xycoords="axes fraction",
                ha="center", va="center", fontsize=11, fontweight="bold",
                arrowprops=dict(facecolor="black", width=3, headwidth=9))


EXT_COLOMBIA = (-79.2, -66.7, -4.4, 13.6)


# =============================================================================
# 4. SUPERFICIES: MUESTREO Y ESTADÍSTICA ZONAL
# =============================================================================

def muestrear_raster(arr, transform, lon, lat):
    """Valor del ráster en los puntos (vecino más cercano). Equivale a rasterio.sample."""
    x0, dx, y0, dy = transform
    j = np.floor((np.asarray(lon) - x0) / dx).astype(int)
    i = np.floor((np.asarray(lat) - y0) / dy).astype(int)
    ok = (i >= 0) & (i < arr.shape[0]) & (j >= 0) & (j < arr.shape[1])
    out = np.full(len(j), np.nan)
    out[ok] = arr[i[ok], j[ok]]
    return out


def centros_celdas(arr_shape, transform):
    """Mallas 2D de longitud y latitud de los centros de celda de un ráster."""
    x0, dx, y0, dy = transform
    xs = x0 + dx * (np.arange(arr_shape[1]) + 0.5)
    ys = y0 + dy * (np.arange(arr_shape[0]) + 0.5)
    return np.meshgrid(xs, ys)


def estadistica_zonal(arr, transform, geoms, estadistico=np.nanmean):
    """Estadística zonal de un ráster sobre polígonos (equivale a rasterstats.zonal_stats).

    Se toman los píxeles cuyo centro cae dentro del polígono; si el polígono es más
    pequeño que un píxel, se toma el valor en su centroide.
    """
    x0, dx, y0, dy = transform
    out = np.full(len(geoms), np.nan)
    for k, g in enumerate(geoms):
        xmin, ymin, xmax, ymax = limites(g)
        j0 = max(int(np.floor((xmin - x0) / dx)), 0)
        j1 = min(int(np.ceil((xmax - x0) / dx)), arr.shape[1])
        i0 = max(int(np.floor((ymax - y0) / dy)), 0)
        i1 = min(int(np.ceil((ymin - y0) / dy)), arr.shape[0])
        if j1 <= j0 or i1 <= i0:
            continue
        sub = arr[i0:i1, j0:j1]
        xs = x0 + dx * (np.arange(j0, j1) + 0.5)
        ys = y0 + dy * (np.arange(i0, i1) + 0.5)
        X, Y = np.meshgrid(xs, ys)
        dentro = _path_geometria(g).contains_points(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
        vals = sub[dentro]
        vals = vals[np.isfinite(vals)]
        if len(vals):
            out[k] = estadistico(vals)
        else:
            cx, cy = centroide(g)
            out[k] = muestrear_raster(arr, transform, [cx], [cy])[0]
    return out


def rasterizar_poligonos(geoms, valores, xc, yc):
    """Asigna a cada centro de celda el valor del polígono que lo contiene
    (equivale a rasterio.features.rasterize)."""
    out = np.full(xc.shape, np.nan)
    pts = np.column_stack([xc.ravel(), yc.ravel()])
    flat = out.ravel()
    for g, v in zip(geoms, valores):
        xmin, ymin, xmax, ymax = limites(g)
        sel = np.where((pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) & (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax) & np.isnan(flat))[0]
        if len(sel) == 0:
            continue
        flat[sel[_path_geometria(g).contains_points(pts[sel])]] = v
    return flat.reshape(xc.shape)


# =============================================================================
# 5. PATRONES DE PUNTOS
# =============================================================================

def centro_medio(xy, pesos=None):
    """Centro medio (pointpats.centrography.mean_center / weighted_mean_center)."""
    xy = np.asarray(xy, float)
    if pesos is None:
        return xy.mean(axis=0)
    w = np.asarray(pesos, float)
    return (xy * w[:, None]).sum(axis=0) / w.sum()


def centro_mediano(xy, tol=1e-6, max_iter=1000):
    """Mediana euclidiana por el algoritmo de Weiszfeld (pointpats.centrography.euclidean_median)."""
    xy = np.asarray(xy, float)
    c = xy.mean(axis=0)
    for _ in range(max_iter):
        d = np.sqrt(((xy - c) ** 2).sum(axis=1))
        d = np.where(d < 1e-12, 1e-12, d)
        nuevo = (xy / d[:, None]).sum(axis=0) / (1 / d).sum()
        if np.linalg.norm(nuevo - c) < tol:
            return nuevo
        c = nuevo
    return c


def distancia_estandar(xy):
    """Distancia estándar (pointpats.centrography.std_distance)."""
    xy = np.asarray(xy, float)
    return np.sqrt(((xy - xy.mean(axis=0)) ** 2).sum(axis=1).mean())


def elipse_desviacion(xy):
    """Elipse de desviación estándar (pointpats.centrography.ellipse).

    Devuelve (semieje_x, semieje_y, rotacion_rad) con el mismo criterio de pointpats.
    """
    xy = np.asarray(xy, float)
    n = len(xy)
    d = xy - xy.mean(axis=0)
    x, y = d[:, 0], d[:, 1]
    xss, yss, xys = (x**2).sum(), (y**2).sum(), (x * y).sum()
    top = xss - yss + np.sqrt((xss - yss) ** 2 + 4 * xys**2)
    theta = np.arctan(top / (2 * xys))
    ct, st = np.cos(theta), np.sin(theta)
    sx = np.sqrt(2 * ((x * ct - y * st) ** 2).sum() / (n - 2))
    sy = np.sqrt(2 * ((x * st + y * ct) ** 2).sum() / (n - 2))
    return sx, sy, theta


def _G_empirica(xy, d):
    tree = cKDTree(xy)
    dist, _ = tree.query(xy, k=2)
    nn = dist[:, 1]
    return np.array([(nn <= r).mean() for r in d])


def _F_empirica(xy, d, ref):
    tree = cKDTree(xy)
    dist, _ = tree.query(ref, k=1)
    return np.array([(dist <= r).mean() for r in d])


def _K_empirica(xy, d, area_total):
    n = len(xy)
    tree = cKDTree(xy)
    lam = n / area_total
    k = np.array([(tree.count_neighbors(tree, r) - n) for r in d], dtype=float)
    return k / (lam * n)


def funciones_ripley(xy, geoms_region, distancias, n_sim=99, n_ref=2000, semilla=42):
    """Funciones G, F, K (y L) con envolventes de simulación bajo aleatoriedad espacial
    completa (CSR) dentro de la región de estudio.

    Equivale a pointpats.distance_statistics.g_test / f_test / k_test.
    Devuelve un dict con las curvas observadas y los percentiles 2.5, 50 y 97.5 de las simulaciones.
    """
    xy = np.asarray(xy, float)
    n = len(xy)
    rng = np.random.default_rng(semilla)
    area_total = sum(area(g) for g in geoms_region)
    ref = puntos_aleatorios_en(geoms_region, n_ref, semilla=semilla)
    obs = {
        "G": _G_empirica(xy, distancias),
        "F": _F_empirica(xy, distancias, ref),
        "K": _K_empirica(xy, distancias, area_total),
    }
    sims = {k: [] for k in obs}
    for s in range(n_sim):
        sim = puntos_aleatorios_en(geoms_region, n, semilla=int(rng.integers(1e9)))
        sims["G"].append(_G_empirica(sim, distancias))
        sims["F"].append(_F_empirica(sim, distancias, ref))
        sims["K"].append(_K_empirica(sim, distancias, area_total))
    res = {"d": np.asarray(distancias)}
    for k in obs:
        S = np.array(sims[k])
        res[k] = obs[k]
        res[k + "_sim"] = S
        res[k + "_lo"], res[k + "_med"], res[k + "_hi"] = np.percentile(S, [2.5, 50, 97.5], axis=0)
    # L(d) - d (estabiliza la varianza de K)
    res["L"] = np.sqrt(res["K"] / np.pi) - res["d"]
    for q in ("lo", "med", "hi"):
        res["L_" + q] = np.sqrt(res["K_" + q] / np.pi) - res["d"]
    return res


def indice_vecino_mas_cercano(xy, area_total):
    """Índice de vecino más cercano de Clark y Evans (R < 1 agrupado, R > 1 disperso)."""
    xy = np.asarray(xy, float)
    n = len(xy)
    d, _ = cKDTree(xy).query(xy, k=2)
    obs = d[:, 1].mean()
    esp = 0.5 / np.sqrt(n / area_total)
    se = 0.26136 / np.sqrt(n**2 / area_total)
    z = (obs - esp) / se
    return {"d_obs": obs, "d_esp": esp, "R": obs / esp, "z": z, "p": 2 * stats.norm.sf(abs(z))}


# =============================================================================
# 6. MATRICES DE PESOS ESPACIALES
# =============================================================================

class Pesos:
    """Matriz de pesos espaciales sencilla (equivale a libpysal.weights.W).

    Atributos: vecinos (dict i -> lista), W (matriz densa), n, islas.
    """

    def __init__(self, vecinos, pesos=None, ids=None):
        self.n = len(vecinos)
        self.ids = list(ids) if ids is not None else list(range(self.n))
        self.vecinos = {i: list(vecinos[i]) for i in range(self.n)}
        self.B = np.zeros((self.n, self.n))
        for i, js in self.vecinos.items():
            if pesos is None:
                self.B[i, js] = 1.0
            else:
                self.B[i, js] = pesos[i]
        self.transform = "B"

    @property
    def W(self):
        if self.transform == "R":
            s = self.B.sum(axis=1, keepdims=True)
            s[s == 0] = 1.0
            return self.B / s
        return self.B

    @property
    def islas(self):
        return [i for i, js in self.vecinos.items() if len(js) == 0]

    @property
    def cardinalidades(self):
        return np.array([len(self.vecinos[i]) for i in range(self.n)])

    def simetrica(self):
        """Simetriza la relación de vecindad (i~j si j es vecino de i o i de j)."""
        B = ((self.B + self.B.T) > 0).astype(float)
        vec = {i: list(np.where(B[i] > 0)[0]) for i in range(self.n)}
        return Pesos(vec, ids=self.ids)

    def subconjunto(self, idx):
        """Matriz restringida a las posiciones idx (renumeradas 0..m-1)."""
        idx = list(idx)
        pos = {v: k for k, v in enumerate(idx)}
        vec = {pos[i]: [pos[j] for j in self.vecinos[i] if j in pos] for i in idx}
        return Pesos(vec, ids=[self.ids[i] for i in idx])

    def resumen(self):
        c = self.cardinalidades
        return {
            "n": self.n,
            "vecinos_medios": c.mean(),
            "min_vecinos": int(c.min()),
            "max_vecinos": int(c.max()),
            "islas": len(self.islas),
            "pct_no_cero": 100 * (self.B > 0).mean(),
        }

    def __repr__(self):
        r = self.resumen()
        return (f"Pesos(n={r['n']}, vecinos medios={r['vecinos_medios']:.2f}, "
                f"min={r['min_vecinos']}, max={r['max_vecinos']}, islas={r['islas']})")


def pesos_contiguidad(geoms, tipo="queen", decimales=6, ids=None):
    """Contigüidad Queen (comparten al menos un vértice) o Rook (comparten un borde).

    Equivale a libpysal.weights.Queen.from_dataframe / Rook.from_dataframe.
    Se basa en vértices compartidos, redondeados a 'decimales'.
    """
    n = len(geoms)
    vert_a_poly = {}
    aristas_a_poly = {}
    for i, g in enumerate(geoms):
        for poli in _poligonos(g):
            for r in poli:
                rr = np.round(r, decimales)
                claves = [tuple(p) for p in rr]
                for c in set(claves):
                    vert_a_poly.setdefault(c, set()).add(i)
                if tipo == "rook":
                    for a, b in zip(claves[:-1], claves[1:]):
                        if a != b:
                            aristas_a_poly.setdefault(frozenset((a, b)), set()).add(i)
    vecinos = {i: set() for i in range(n)}
    fuente = vert_a_poly if tipo == "queen" else aristas_a_poly
    for polys in fuente.values():
        if len(polys) > 1:
            for i in polys:
                vecinos[i] |= polys - {i}
    return Pesos({i: sorted(v) for i, v in vecinos.items()}, ids=ids)


def pesos_knn(xy, k=5, ids=None):
    """k vecinos más cercanos (libpysal.weights.KNN.from_array)."""
    xy = np.asarray(xy, float)
    _, idx = cKDTree(xy).query(xy, k=k + 1)
    return Pesos({i: list(idx[i, 1:]) for i in range(len(xy))}, ids=ids)


def pesos_distancia(xy, umbral, binaria=True, alpha=-1.0, ids=None):
    """Banda de distancia (libpysal.weights.DistanceBand). Si binaria=False usa d**alpha."""
    xy = np.asarray(xy, float)
    tree = cKDTree(xy)
    vec, pes = {}, {}
    for i, js in enumerate(tree.query_ball_point(xy, umbral)):
        js = [j for j in js if j != i]
        vec[i] = js
        if not binaria:
            d = np.sqrt(((xy[js] - xy[i]) ** 2).sum(axis=1))
            # puntos con la misma coordenada: se usa una distancia mínima para evitar pesos infinitos
            d = np.maximum(d, umbral * 1e-3)
            pes[i] = d**alpha
    return Pesos(vec, pesos=None if binaria else pes, ids=ids)


def rezago_espacial(w: Pesos, y):
    """Rezago espacial W·y (libpysal.weights.lag_spatial)."""
    return w.W @ np.asarray(y, float)


# =============================================================================
# 7. AUTOCORRELACIÓN ESPACIAL
# =============================================================================

def moran(y, w: Pesos, permutaciones=999, semilla=12345):
    """Índice global de Moran con inferencia por permutaciones (esda.Moran).

    Devuelve dict con I, E[I], z (normalidad), p_norm, p_sim (pseudo p de permutaciones, una cola
    como esda) y las simulaciones.
    """
    y = np.asarray(y, float)
    W = w.W
    n = len(y)
    z = y - y.mean()
    S0 = W.sum()
    I = (n / S0) * (z @ W @ z) / (z @ z)
    EI = -1.0 / (n - 1)
    S1 = 0.5 * ((W + W.T) ** 2).sum()
    S2 = ((W.sum(axis=0) + W.sum(axis=1)) ** 2).sum()
    VI = (n**2 * S1 - n * S2 + 3 * S0**2) / ((n**2 - 1) * S0**2) - EI**2
    zI = (I - EI) / np.sqrt(VI)
    rng = np.random.default_rng(semilla)
    sims = np.empty(permutaciones)
    for k in range(permutaciones):
        zp = rng.permutation(z)
        sims[k] = (n / S0) * (zp @ W @ zp) / (zp @ zp)
    mayores = (sims >= I).sum()
    if (permutaciones - mayores) < mayores:
        mayores = permutaciones - mayores
    p_sim = (mayores + 1.0) / (permutaciones + 1.0)
    return {"I": I, "EI": EI, "z": zI, "p_norm": 2 * stats.norm.sf(abs(zI)), "p_sim": p_sim, "sims": sims}


def moran_local(y, w: Pesos, permutaciones=999, semilla=12345, alpha=0.05):
    """Moran local / LISA con permutación condicional (esda.Moran_Local).

    Devuelve DataFrame con Ii, cuadrante (1 Alto-Alto, 2 Bajo-Alto, 3 Bajo-Bajo, 4 Alto-Bajo),
    p_sim y etiqueta del clúster significativo.
    """
    y = np.asarray(y, float)
    n = len(y)
    W = w.W
    z = (y - y.mean()) / y.std()
    lag = W @ z
    m2 = (z**2).sum() / n
    Ii = z * lag / m2
    rng = np.random.default_rng(semilla)
    p = np.ones(n)
    for i in range(n):
        js = np.nonzero(W[i])[0]
        k = len(js)
        if k == 0:
            continue
        otros = np.delete(np.arange(n), i)
        wi = W[i, js]
        sims = np.empty(permutaciones)
        for s in range(permutaciones):
            muestra = rng.choice(otros, size=k, replace=False)
            sims[s] = z[i] * (wi @ z[muestra]) / m2
        mayores = (sims >= Ii[i]).sum()
        if (permutaciones - mayores) < mayores:
            mayores = permutaciones - mayores
        p[i] = (mayores + 1) / (permutaciones + 1)
    q = np.where(z >= 0, np.where(lag >= 0, 1, 4), np.where(lag >= 0, 2, 3))
    etiquetas = {1: "Alto-Alto", 2: "Bajo-Alto", 3: "Bajo-Bajo", 4: "Alto-Bajo"}
    cl = np.where(p <= alpha, [etiquetas[v] for v in q], "No significativo")
    return pd.DataFrame({"Ii": Ii, "z": z, "lag_z": lag, "cuadrante": q, "p_sim": p, "cluster": cl})


COLORES_LISA = {"Alto-Alto": "#d7191c", "Bajo-Bajo": "#2c7bb6", "Alto-Bajo": "#fdae61",
                "Bajo-Alto": "#abd9e9", "No significativo": "#e0e0e0"}


def grafica_moran(ax, y, w: Pesos, resultado=None, titulo=None, etiqueta="Variable"):
    """Diagrama de dispersión de Moran (splot.esda.plot_moran)."""
    y = np.asarray(y, float)
    z = (y - y.mean()) / y.std()
    lag = w.W @ z
    if resultado is None:
        resultado = moran(y, w)
    ax.scatter(z, lag, s=25, color="#4c72b0", edgecolor="white", linewidth=0.4, alpha=0.85)
    b = np.polyfit(z, lag, 1)
    xx = np.linspace(z.min(), z.max(), 50)
    ax.plot(xx, np.polyval(b, xx), color="#c44e52", lw=2)
    ax.axhline(0, color="0.4", lw=0.8, ls="--")
    ax.axvline(0, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel(f"{etiqueta} (estandarizada)")
    ax.set_ylabel("Rezago espacial")
    ax.set_title(titulo or f"Moran: I = {resultado['I']:.3f}, p = {resultado['p_sim']:.3f}",
                 fontsize=11, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    return resultado


# =============================================================================
# 8. MODELOS LINEALES GENERALIZADOS
# =============================================================================

def _matriz_diseno(X, constante=True):
    if isinstance(X, pd.DataFrame):
        nombres = list(X.columns)
        X = X.values.astype(float)
    else:
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X[:, None]
        nombres = [f"x{i + 1}" for i in range(X.shape[1])]
    if constante:
        X = np.column_stack([np.ones(len(X)), X])
        nombres = ["Constante"] + nombres
    return X, nombres


class ResultadoModelo:
    """Contenedor de resultados con resumen tipo statsmodels."""

    def __init__(self, nombre, params, bse, nombres, llf, k, n, ajustados, y, extra=None, dist="z"):
        self.nombre = nombre
        self.params = pd.Series(params, index=nombres)
        self.bse = pd.Series(bse, index=nombres)
        self.tvalues = self.params / self.bse
        if dist == "t":
            gl = max(n - len(params), 1)
            self.pvalues = pd.Series(2 * stats.t.sf(np.abs(self.tvalues), gl), index=nombres)
        else:
            self.pvalues = pd.Series(2 * stats.norm.sf(np.abs(self.tvalues)), index=nombres)
        self.llf = llf
        self.k = k
        self.nobs = n
        self.aic = -2 * llf + 2 * k
        self.bic = -2 * llf + k * np.log(n)
        self.fittedvalues = np.asarray(ajustados)
        self.y = np.asarray(y)
        self.resid = self.y - self.fittedvalues
        self.extra = extra or {}

    def tabla(self):
        ic = 1.96 * self.bse
        return pd.DataFrame({
            "Coeficiente": self.params, "Error est.": self.bse, "z": self.tvalues,
            "p-value": self.pvalues, "IC 2.5%": self.params - ic, "IC 97.5%": self.params + ic,
        })

    def resumen(self):
        print("=" * 78)
        print(f"  {self.nombre}")
        print("=" * 78)
        print(f"  Observaciones: {self.nobs}    Log-verosimilitud: {self.llf:.3f}    "
              f"AIC: {self.aic:.2f}    BIC: {self.bic:.2f}")
        for k, v in self.extra.items():
            if isinstance(v, (float, np.floating)):
                print(f"  {k}: {v:.4f}")
            elif isinstance(v, (int, str, np.integer)):
                print(f"  {k}: {v}")
        print("-" * 78)
        with pd.option_context("display.float_format", "{:.4f}".format):
            print(self.tabla().to_string())
        print("=" * 78)


def glm(y, X, familia="gaussiana", offset=None, ensayos=None, constante=True,
        alpha_nb=None, max_iter=200, tol=1e-10, nombre=None, _nulo=False):
    """Modelo lineal generalizado por IRLS (statsmodels.api.GLM / Logit / NegativeBinomial).

    familia: 'gaussiana' (identidad), 'binomial' (logit), 'poisson' (log), 'negbin' (log, NB2).
    offset: término fijo en el predictor lineal (p. ej. log de la exposición).
    ensayos: número de ensayos para binomial con proporciones (y = éxitos / ensayos).
    Para 'negbin' el parámetro alpha (Var = mu + alpha mu^2) se estima por máxima verosimilitud
    si no se da.
    """
    Xd, nombres = _matriz_diseno(X, constante)
    y = np.asarray(y, float)
    n, p = Xd.shape
    off = np.zeros(n) if offset is None else np.asarray(offset, float)
    m = np.ones(n) if ensayos is None else np.asarray(ensayos, float)

    def ajustar(alpha=0.0):
        if familia == "binomial":
            mu = (m * y + 0.5) / (m + 1)
            eta = np.log(mu / (1 - mu))
        elif familia in ("poisson", "negbin"):
            mu = y + 0.5
            eta = np.log(mu)
        else:
            mu = y.copy()
            eta = mu.copy()
        beta = np.zeros(p)
        for _ in range(max_iter):
            if familia == "binomial":
                mu = special.expit(eta)
                d = mu * (1 - mu)
                var = mu * (1 - mu) / m
                zz = eta - off + (y - mu) / d
                wts = d**2 / var
            elif familia == "poisson":
                mu = np.exp(eta)
                zz = eta - off + (y - mu) / mu
                wts = mu
            elif familia == "negbin":
                mu = np.exp(eta)
                zz = eta - off + (y - mu) / mu
                wts = mu / (1 + alpha * mu)
            else:
                zz = y - off
                wts = np.ones(n)
            XtW = Xd.T * wts
            nueva = np.linalg.solve(XtW @ Xd, XtW @ zz)
            eta = Xd @ nueva + off
            if np.max(np.abs(nueva - beta)) < tol:
                beta = nueva
                break
            beta = nueva
        return beta, eta, wts

    def loglik(beta, eta, alpha=0.0, sigma2=None):
        if familia == "binomial":
            mu = special.expit(eta)
            mu = np.clip(mu, 1e-12, 1 - 1e-12)
            k = m * y
            return np.sum(special.gammaln(m + 1) - special.gammaln(k + 1) - special.gammaln(m - k + 1)
                          + k * np.log(mu) + (m - k) * np.log(1 - mu))
        if familia == "poisson":
            mu = np.exp(eta)
            return np.sum(y * np.log(mu) - mu - special.gammaln(y + 1))
        if familia == "negbin":
            mu = np.exp(eta)
            r = 1 / alpha
            return np.sum(special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
                          + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))
        res = y - eta
        s2 = np.mean(res**2) if sigma2 is None else sigma2
        return -0.5 * n * (np.log(2 * np.pi * s2) + 1)

    extra = {}
    if familia == "negbin":
        if alpha_nb is None:
            def nll(la):
                b, e, _ = ajustar(np.exp(la))
                return -loglik(b, e, np.exp(la))
            opt = optimize.minimize_scalar(nll, bounds=(-12, 5), method="bounded")
            alpha = float(np.exp(opt.x))
        else:
            alpha = alpha_nb
        beta, eta, wts = ajustar(alpha)
        llf = loglik(beta, eta, alpha)
        extra["alpha (sobredispersión)"] = alpha
        k = p + 1
    else:
        beta, eta, wts = ajustar()
        llf = loglik(beta, eta)
        k = p + (1 if familia == "gaussiana" else 0)

    cov = np.linalg.inv((Xd.T * wts) @ Xd)
    if familia == "gaussiana":
        s2 = np.sum((y - eta) ** 2) / (n - p)
        cov = cov * s2
        extra["sigma2"] = s2
    bse = np.sqrt(np.diag(cov))
    if familia == "binomial":
        mu = special.expit(eta)
    elif familia in ("poisson", "negbin"):
        mu = np.exp(eta)
    else:
        mu = eta

    # Pseudo R² de McFadden contra el modelo nulo
    if constante and familia != "gaussiana" and not _nulo:
        nulo = glm(y, np.zeros((n, 0)), familia=familia, offset=offset, ensayos=ensayos,
                   constante=True, alpha_nb=None, _nulo=True)
        extra["Log-verosimilitud nula"] = nulo.llf
        extra["Pseudo R² (McFadden)"] = 1 - llf / nulo.llf
    if familia == "gaussiana":
        sst = np.sum((y - y.mean()) ** 2)
        r2 = 1 - np.sum((y - mu) ** 2) / sst
        extra["R²"] = r2
        extra["R² ajustado"] = 1 - (1 - r2) * (n - 1) / (n - p)
    titulo = nombre or f"GLM {familia}"
    res = ResultadoModelo(titulo, beta, bse, nombres, llf, k, n, mu, y, extra,
                          dist="t" if familia == "gaussiana" else "z")
    res.cov = cov
    res.eta = eta
    res.X = Xd
    res.familia = familia
    res.offset = off
    res.alpha = extra.get("alpha (sobredispersión)")
    return res


def predecir_glm(res, Xnuevo, offset=None, constante=True):
    """Predicción de un GLM ajustado en nuevos datos (escala de la respuesta)."""
    Xd, _ = _matriz_diseno(Xnuevo, constante)
    eta = Xd @ res.params.values + (0 if offset is None else np.asarray(offset))
    if res.familia == "binomial":
        return special.expit(eta)
    if res.familia in ("poisson", "negbin"):
        return np.exp(eta)
    return eta


def _hessiano_numerico(f, x, h=1e-4):
    x = np.asarray(x, float)
    k = len(x)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k)
            ej = np.zeros(k)
            hi = h * max(1, abs(x[i]))
            hj = h * max(1, abs(x[j]))
            ei[i] = hi
            ej[j] = hj
            H[i, j] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * hi * hj)
            H[j, i] = H[i, j]
    return H


def modelo_cero_inflado(y, X, familia="poisson", offset=None, constante=True, nombre=None):
    """Poisson o Binomial Negativo cero-inflado con inflación constante
    (statsmodels ZeroInflatedPoisson / ZeroInflatedNegativeBinomialP con exog_infl = constante).
    """
    Xd, nombres = _matriz_diseno(X, constante)
    y = np.asarray(y, float)
    n, p = Xd.shape
    off = np.zeros(n) if offset is None else np.asarray(offset, float)
    cero = y == 0
    base = glm(y, X, familia="poisson" if familia == "poisson" else "negbin", offset=offset, constante=constante)

    def nll(th):
        b = th[:p]
        pi = special.expit(th[p])
        mu = np.exp(Xd @ b + off)
        if familia == "poisson":
            lf = y * np.log(mu) - mu - special.gammaln(y + 1)
            f0 = np.exp(-mu)
        else:
            r = np.exp(-th[p + 1])
            lf = (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
                  + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))
            f0 = (r / (r + mu)) ** r
        ll = np.where(cero, np.log(pi + (1 - pi) * f0 + 1e-300), np.log(1 - pi + 1e-300) + lf)
        return -ll.sum()

    x0 = np.concatenate([base.params.values, [-1.0]])
    if familia != "poisson":
        x0 = np.concatenate([x0, [np.log(base.alpha)]])
    opt = optimize.minimize(nll, x0, method="BFGS", options={"maxiter": 5000})
    H = _hessiano_numerico(nll, opt.x)
    try:
        cov = np.linalg.inv(H)
        bse = np.sqrt(np.abs(np.diag(cov)))
    except np.linalg.LinAlgError:
        bse = np.full(len(opt.x), np.nan)
    noms = nombres + ["inflación (logit)"] + ([] if familia == "poisson" else ["log(alpha)"])
    b = opt.x[:p]
    pi = special.expit(opt.x[p])
    mu = np.exp(Xd @ b + off)
    ajust = (1 - pi) * mu
    extra = {"Probabilidad de cero estructural": pi}
    if familia != "poisson":
        extra["alpha (sobredispersión)"] = float(np.exp(opt.x[p + 1]))
    titulo = nombre or ("Poisson cero-inflado" if familia == "poisson" else "Binomial negativo cero-inflado")
    res = ResultadoModelo(titulo, opt.x, bse, noms, -opt.fun, len(opt.x), n, ajust, y, extra)
    return res


def metricas_conteo(y, mu, k):
    """Métricas de ajuste para modelos de conteo."""
    y = np.asarray(y, float)
    mu = np.asarray(mu, float)
    n = len(y)
    r2 = 1 - np.sum((y - mu) ** 2) / np.sum((y - y.mean()) ** 2)
    return {
        "RMSE": np.sqrt(np.mean((y - mu) ** 2)),
        "MAE": np.mean(np.abs(y - mu)),
        "R²": r2,
        "R² ajustado": 1 - (1 - r2) * (n - 1) / max(n - k - 1, 1),
        "Correlación obs-pred": np.corrcoef(y, mu)[0, 1],
    }


# =============================================================================
# 9. REGRESIÓN ESPACIAL (MÁXIMA VEROSIMILITUD)
# =============================================================================

def _logdet_lambdas(W):
    lam = np.linalg.eigvals(W)
    return lam


def regresion_espacial(y, X, w: Pesos, modelo="SAR", constante=True, nombre=None):
    """Modelos de regresión espacial por máxima verosimilitud (spreg).

    modelo:
      'OLS'  : y = Xb + e
      'SLX'  : y = Xb + WXg + e                      (spreg.OLS con WX)
      'SAR'  : y = rho Wy + Xb + e                    (spreg.ML_Lag)
      'SEM'  : y = Xb + u,  u = lambda Wu + e         (spreg.ML_Error)
      'SDM'  : y = rho Wy + Xb + WXg + e              (spreg.ML_Lag con slx_lags=1)
      'SDEM' : y = Xb + WXg + u, u = lambda Wu + e    (spreg.ML_Error con slx_lags=1)
    Los errores estándar salen del hessiano numérico de la log-verosimilitud completa.
    """
    W = w.W
    y = np.asarray(y, float)
    if isinstance(X, pd.DataFrame):
        Xv, nombres_x = X.values.astype(float), list(X.columns)
    else:
        Xv = np.asarray(X, float)
        nombres_x = [f"x{i + 1}" for i in range(Xv.shape[1])]
    if modelo in ("SLX", "SDM", "SDEM"):
        WX = W @ Xv
        Xv = np.column_stack([Xv, WX])
        nombres_x = nombres_x + ["W_" + c for c in nombres_x]
    Xd, nombres = _matriz_diseno(pd.DataFrame(Xv, columns=nombres_x), constante)
    n, p = Xd.shape
    lam = _logdet_lambdas(W)
    lam_r = np.real(lam)
    lo = 1 / lam_r.min() + 1e-6 if lam_r.min() < 0 else -0.999
    hi = 1 / lam_r.max() - 1e-6
    I = np.eye(n)

    def logdet(par):
        return np.sum(np.log(np.abs(1 - par * lam))).real

    def ols(yy, XX):
        b = np.linalg.lstsq(XX, yy, rcond=None)[0]
        e = yy - XX @ b
        return b, e

    if modelo in ("OLS", "SLX"):
        res = glm(y, pd.DataFrame(Xd[:, 1:] if constante else Xd, columns=nombres[1:] if constante else nombres),
                  familia="gaussiana", constante=constante, nombre=nombre or modelo)
        res.modelo = modelo
        res.y = y
        return res

    tipo_lag = modelo in ("SAR", "SDM")

    def conc(par):
        if tipo_lag:
            ys = y - par * (W @ y)
            b, e = ols(ys, Xd)
        else:
            A = I - par * W
            b, e = ols(A @ y, A @ Xd)
        s2 = (e @ e) / n
        return -(-0.5 * n * (np.log(2 * np.pi * s2) + 1) + logdet(par))

    opt = optimize.minimize_scalar(conc, bounds=(lo, hi), method="bounded")
    par = float(opt.x)
    if tipo_lag:
        b, e = ols(y - par * (W @ y), Xd)
    else:
        A = I - par * W
        b, e = ols(A @ y, A @ Xd)
    s2 = (e @ e) / n

    def llf_full(th):
        bb, pr, ls2 = th[:p], th[p], th[p + 1]
        s = np.exp(ls2)
        if tipo_lag:
            r = y - pr * (W @ y) - Xd @ bb
        else:
            r = (I - pr * W) @ (y - Xd @ bb)
        return -(-0.5 * n * np.log(2 * np.pi * s) - (r @ r) / (2 * s) + logdet(pr))

    th = np.concatenate([b, [par, np.log(s2)]])
    H = _hessiano_numerico(llf_full, th, h=1e-5)
    cov = np.linalg.pinv(H)
    bse = np.sqrt(np.abs(np.diag(cov)))[: p + 1]
    llf = -llf_full(th)
    nom_par = "rho (W_y)" if tipo_lag else "lambda (W_error)"
    if tipo_lag:
        ajust = np.linalg.solve(I - par * W, Xd @ b)
    else:
        ajust = Xd @ b
    sst = np.sum((y - y.mean()) ** 2)
    pr2 = np.corrcoef(y, ajust)[0, 1] ** 2
    extra = {"sigma2": s2, "Pseudo R² (corr² obs-pred)": pr2}
    res = ResultadoModelo(nombre or modelo, np.concatenate([b, [par]]), bse, nombres + [nom_par],
                          llf, p + 2, n, ajust, y, extra)
    res.modelo = modelo
    res.parametro_espacial = par
    # Residuos filtrados (innovaciones), los que deberían quedar sin autocorrelación
    res.resid_innov = e
    return res


def ols_regimenes(y, X, regimen, constante=True, nombre="OLS por regímenes"):
    """OLS con coeficientes distintos por régimen (spreg.OLS_Regimes) + prueba de Chow."""
    y = np.asarray(y, float)
    reg = np.asarray(regimen)
    niveles = sorted(pd.unique(reg))
    Xdf = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    bloques = []
    for r in niveles:
        d = (reg == r).astype(float)
        b = pd.DataFrame({f"{r}_Constante": d})
        for c in Xdf.columns:
            b[f"{r}_{c}"] = Xdf[c].values * d
        bloques.append(b)
    Xr = pd.concat(bloques, axis=1)
    res = glm(y, Xr, familia="gaussiana", constante=False, nombre=nombre)
    # Chow global: modelo común vs regímenes
    comun = glm(y, Xdf, familia="gaussiana", constante=constante)
    ssr_r = np.sum(comun.resid**2)
    ssr_u = np.sum(res.resid**2)
    q = Xr.shape[1] - (Xdf.shape[1] + 1)
    gl = len(y) - Xr.shape[1]
    F = ((ssr_r - ssr_u) / q) / (ssr_u / gl)
    res.extra["Chow F"] = F
    res.extra["Chow p-value"] = stats.f.sf(F, q, gl)
    sst = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ssr_u / sst
    res.extra["R²"] = r2
    res.extra["R² ajustado"] = 1 - (1 - r2) * (len(y) - 1) / gl
    return res


# =============================================================================
# 10. REGRESIÓN GEOGRÁFICAMENTE PONDERADA (GWR)
# =============================================================================

def _gwr_ajuste(y, Xd, coords, bw, kernel="bisquare", fijo=False):
    n, p = Xd.shape
    tree = cKDTree(coords)
    betas = np.zeros((n, p))
    ses = np.zeros((n, p))
    hat = np.zeros(n)
    ajust = np.zeros(n)
    CCT = np.zeros((n, p))
    for i in range(n):
        d = np.sqrt(((coords - coords[i]) ** 2).sum(axis=1))
        if fijo:
            h = bw
        else:
            h = np.sort(d)[min(int(bw), n - 1)]
            h = max(h, 1e-9)
        if kernel == "bisquare":
            wi = np.where(d < h, (1 - (d / h) ** 2) ** 2, 0.0)
        else:
            wi = np.exp(-0.5 * (d / h) ** 2)
        XtW = Xd.T * wi
        A = XtW @ Xd
        try:
            Ainv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            Ainv = np.linalg.pinv(A)
        C = Ainv @ XtW
        betas[i] = C @ y
        ajust[i] = Xd[i] @ betas[i]
        hat[i] = Xd[i] @ C[:, i]
        CCT[i] = np.diag(C @ C.T)
    return betas, ajust, hat, CCT


def gwr(y, X, coords, bw=None, kernel="bisquare", constante=True, bw_min=None, bw_max=None):
    """Regresión geográficamente ponderada con ancho de banda adaptativo (número de vecinos)
    elegido por AICc (mgwr.sel_bw.Sel_BW + mgwr.gwr.GWR).

    Devuelve dict con coeficientes locales, errores estándar, valores t, R² local, AICc, etc.
    """
    Xd, nombres = _matriz_diseno(X, constante)
    y = np.asarray(y, float)
    coords = np.asarray(coords, float)
    n, p = Xd.shape

    def aicc(b):
        _, aj, hat, _ = _gwr_ajuste(y, Xd, coords, b, kernel)
        rss = np.sum((y - aj) ** 2)
        v1 = hat.sum()
        s2 = rss / n
        if n - 2 - v1 <= 0:
            return np.inf
        return n * np.log(s2) + n * np.log(2 * np.pi) + n * (n + v1) / (n - 2 - v1)

    if bw is None:
        lo = bw_min or max(p + 2, 10)
        hi = bw_max or n - 1
        candidatos = np.unique(np.linspace(lo, hi, min(40, hi - lo + 1)).astype(int))
        puntaje = [aicc(b) for b in candidatos]
        mejor = candidatos[int(np.argmin(puntaje))]
        fino = np.arange(max(lo, mejor - 6), min(hi, mejor + 6) + 1)
        p2 = [aicc(b) for b in fino]
        bw = int(fino[int(np.argmin(p2))])
        busqueda = pd.DataFrame({"bw": np.concatenate([candidatos, fino]), "AICc": np.concatenate([puntaje, p2])}).drop_duplicates("bw").sort_values("bw")
    else:
        busqueda = None
    betas, aj, hat, CCT = _gwr_ajuste(y, Xd, coords, bw, kernel)
    rss = np.sum((y - aj) ** 2)
    v1 = hat.sum()
    s2 = rss / (n - v1)
    ses = np.sqrt(CCT * s2)
    # R² local
    tree_d = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2))
    r2_local = np.zeros(n)
    for i in range(n):
        h = np.sort(tree_d[i])[min(int(bw), n - 1)]
        wi = np.where(tree_d[i] < h, (1 - (tree_d[i] / h) ** 2) ** 2, 0.0)
        ybar = np.sum(wi * y) / wi.sum()
        tss = np.sum(wi * (y - ybar) ** 2)
        rssw = np.sum(wi * (y - Xd @ betas[i]) ** 2)
        r2_local[i] = 1 - rssw / tss if tss > 0 else np.nan
    sst = np.sum((y - y.mean()) ** 2)
    r2 = 1 - rss / sst
    aicc_v = n * np.log(rss / n) + n * np.log(2 * np.pi) + n * (n + v1) / (n - 2 - v1)
    # Umbral t corregido por pruebas múltiples (da Silva y Fotheringham, 2016)
    t_crit = stats.t.ppf(1 - (0.05 / (v1 / p)) / 2, n - 1)
    return {
        "bw": bw, "nombres": nombres, "betas": pd.DataFrame(betas, columns=nombres),
        "se": pd.DataFrame(ses, columns=nombres), "t": pd.DataFrame(betas / ses, columns=nombres),
        "ajustados": aj, "residuos": y - aj, "R2": r2, "R2_ajustado": 1 - (1 - r2) * (n - 1) / (n - v1),
        "R2_local": r2_local, "AICc": aicc_v, "tr_S": v1, "sigma2": s2, "t_critico": t_crit,
        "busqueda_bw": busqueda,
    }


# =============================================================================
# 11. MODELO CAR DE LEROUX (BAYESIANO, MCMC)
# =============================================================================

def _colorear_grafo(vecinos, n):
    """Coloreado voraz del grafo: nodos del mismo color no son vecinos entre sí,
    así que se pueden actualizar a la vez en el muestreador (son condicionalmente independientes)."""
    color = -np.ones(n, dtype=int)
    orden = np.argsort([-len(vecinos[i]) for i in range(n)])
    for i in orden:
        usados = {color[j] for j in vecinos[i] if color[j] >= 0}
        c = 0
        while c in usados:
            c += 1
        color[i] = c
    return color


def car_leroux(y, X, w: Pesos, offset=None, familia="negbin", n_iter=60000, burnin=20000,
               thin=10, rho_fijo=None, semilla=2026, constante=True, verbose=True, nombre=None):
    """Modelo CAR de Leroux bayesiano ajustado por MCMC (equivale a CARBayes::S.CARleroux).

        y_i ~ BinNeg(mu_i, r)  o  Poisson(mu_i)
        log(mu_i) = offset_i + X_i b + phi_i
        phi_i | phi_-i ~ N( rho sum_j w_ij phi_j / (rho n_i + 1 - rho),  tau2 / (rho n_i + 1 - rho) )

    rho mide qué fracción de la variación aleatoria es espacialmente estructurada
    (rho = 0: efectos independientes; rho = 1: CAR intrínseco).
    Priors como CARBayes: b ~ N(0, 1e5), tau2 ~ IG(1, 0.01), rho ~ U(0, 1), r ~ U(0, 1000).

    rho_fijo: fija rho (p. ej. 0 para un modelo con efectos aleatorios no espaciales,
    1 para el CAR intrínseco / ICAR).
    """
    rng = np.random.default_rng(semilla)
    Xd, nombres = _matriz_diseno(X, constante)
    y = np.asarray(y, float)
    n, p = Xd.shape
    off = np.zeros(n) if offset is None else np.asarray(offset, float)
    Wb = (w.simetrica().B > 0).astype(float)
    vec = {i: np.where(Wb[i] > 0)[0] for i in range(n)}
    ni = Wb.sum(axis=1)
    colores = _colorear_grafo(vec, n)
    grupos = [np.where(colores == c)[0] for c in range(colores.max() + 1)]
    lam_Q = np.linalg.eigvalsh(np.diag(ni) - Wb)  # autovalores de D - W

    # Valores iniciales desde un GLM
    base = glm(y, X, familia="negbin" if familia == "negbin" else "poisson", offset=off, constante=constante)
    beta = base.params.values.copy()
    phi = np.zeros(n)
    tau2 = 0.1
    rho = 0.5 if rho_fijo is None else rho_fijo
    r = 1.0 / base.alpha if familia == "negbin" else None
    cov_beta = base.cov.copy()

    def loglik_vec(eta, rr, idx=None):
        yy = y if idx is None else y[idx]
        mu = np.exp(eta)
        if familia == "poisson":
            return yy * eta - mu - special.gammaln(yy + 1)
        return (special.gammaln(yy + rr) - special.gammaln(rr) - special.gammaln(yy + 1)
                + rr * np.log(rr / (rr + mu)) + yy * np.log(mu / (rr + mu)))

    def logdet_Q(rh):
        return np.sum(np.log(rh * lam_Q + 1 - rh))

    def forma_cuad(ph, rh):
        return rh * (ni * ph**2).sum() - rh * ph @ Wb @ ph + (1 - rh) * (ph @ ph)

    # Pasos de las propuestas (adaptativos durante el burn-in)
    esc_beta = 0.5
    sd_phi = np.full(n, 0.3)
    sd_rho = 0.05
    sd_r = 0.2
    acc_b = acc_phi = acc_rho = acc_r = 0
    tot_phi = 0
    guardar = []
    n_guardar = (n_iter - burnin) // thin
    muestras = {"beta": np.zeros((n_guardar, p)), "phi": np.zeros((n_guardar, n)),
                "tau2": np.zeros(n_guardar), "rho": np.zeros(n_guardar),
                "r": np.zeros(n_guardar), "mu": np.zeros((n_guardar, n)),
                "loglik": np.zeros(n_guardar)}
    L_beta = np.linalg.cholesky(cov_beta + 1e-10 * np.eye(p))
    eta_fijo = Xd @ beta + off
    ll_actual = loglik_vec(eta_fijo + phi, r)
    k = 0
    contadores_b = []
    for it in range(n_iter):
        # ---- beta: Metropolis en bloque con la covarianza del GLM
        prop = beta + esc_beta * (L_beta @ rng.standard_normal(p))
        eta_p = Xd @ prop + off + phi
        ll_p = loglik_vec(eta_p, r)
        lpri = -0.5 * (prop @ prop - beta @ beta) / 1e5
        if np.log(rng.uniform()) < ll_p.sum() - ll_actual.sum() + lpri:
            beta = prop
            ll_actual = ll_p
            acc_b += 1
        eta_fijo = Xd @ beta + off
        # ---- phi: Metropolis por sitio, vectorizado por color
        den = rho * ni + 1 - rho
        for g in grupos:
            media = rho * (Wb[g] @ phi) / den[g]
            var = tau2 / den[g]
            prop = phi[g] + sd_phi[g] * rng.standard_normal(len(g))
            ll_old = ll_actual[g]
            ll_new = loglik_vec(eta_fijo[g] + prop, r, g)
            lp_old = -0.5 * (phi[g] - media) ** 2 / var
            lp_new = -0.5 * (prop - media) ** 2 / var
            acepta = np.log(rng.uniform(size=len(g))) < (ll_new - ll_old + lp_new - lp_old)
            phi[g[acepta]] = prop[acepta]
            ll_actual[g[acepta]] = ll_new[acepta]
            if it < burnin:
                sd_phi[g] *= np.where(acepta, 1.02, 0.99)
            acc_phi += acepta.sum()
            tot_phi += len(g)
        # Centrar phi (identificabilidad del intercepto), como CARBayes
        m_phi = phi.mean()
        phi = phi - m_phi
        if constante:
            beta[0] += m_phi
        eta_fijo = Xd @ beta + off
        ll_actual = loglik_vec(eta_fijo + phi, r)
        # ---- tau2: Gibbs (inversa gamma)
        Qf = forma_cuad(phi, rho)
        a_post = 1.0 + 0.5 * (n - (1 if rho == 1 else 0))
        b_post = 0.01 + 0.5 * Qf
        tau2 = 1.0 / rng.gamma(a_post, 1.0 / b_post)
        # ---- rho: Metropolis con propuesta normal truncada en (0, 1)
        if rho_fijo is None:
            prop_rho = rho + sd_rho * rng.standard_normal()
            if 0 < prop_rho < 1:
                lp_new = 0.5 * logdet_Q(prop_rho) - 0.5 * forma_cuad(phi, prop_rho) / tau2
                lp_old = 0.5 * logdet_Q(rho) - 0.5 * forma_cuad(phi, rho) / tau2
                if np.log(rng.uniform()) < lp_new - lp_old:
                    rho = prop_rho
                    acc_rho += 1
        # ---- r (tamaño de la binomial negativa): Metropolis en escala log
        if familia == "negbin":
            prop_r = r * np.exp(sd_r * rng.standard_normal())
            if prop_r < 1000:
                ll_p = loglik_vec(eta_fijo + phi, prop_r)
                # Jacobiano de la propuesta log-normal
                if np.log(rng.uniform()) < ll_p.sum() - ll_actual.sum() + np.log(prop_r) - np.log(r):
                    r = prop_r
                    ll_actual = ll_p
                    acc_r += 1
        # ---- adaptación durante el burn-in
        if it < burnin and (it + 1) % 200 == 0:
            tasa_b = acc_b / (it + 1)
            esc_beta *= 1.1 if tasa_b > 0.35 else 0.9
            if rho_fijo is None:
                tasa_rho = acc_rho / (it + 1)
                sd_rho = np.clip(sd_rho * (1.1 if tasa_rho > 0.4 else 0.9), 0.005, 0.5)
            if familia == "negbin":
                tasa_r = acc_r / (it + 1)
                sd_r = np.clip(sd_r * (1.1 if tasa_r > 0.4 else 0.9), 0.01, 2)
        # ---- guardar
        if it >= burnin and (it - burnin) % thin == 0 and k < n_guardar:
            muestras["beta"][k] = beta
            muestras["phi"][k] = phi
            muestras["tau2"][k] = tau2
            muestras["rho"][k] = rho
            muestras["r"][k] = r if r is not None else np.nan
            muestras["mu"][k] = np.exp(eta_fijo + phi)
            muestras["loglik"][k] = ll_actual.sum()
            k += 1
        if verbose and (it + 1) % (n_iter // 5) == 0:
            print(f"  iteración {it + 1:>6}/{n_iter}  rho={rho:.3f}  tau2={tau2:.4f}"
                  + (f"  r={r:.2f}" if r is not None else ""))

    # ---- resumen posterior
    def resumen_cadena(x):
        return [x.mean(), np.median(x), x.std(), np.percentile(x, 2.5), np.percentile(x, 97.5)]

    filas = {}
    for j, nm in enumerate(nombres):
        filas[nm] = resumen_cadena(muestras["beta"][:, j])
    filas["tau2"] = resumen_cadena(muestras["tau2"])
    if rho_fijo is None:
        filas["rho"] = resumen_cadena(muestras["rho"])
    if familia == "negbin":
        filas["r (tamaño BN)"] = resumen_cadena(muestras["r"])
    tabla = pd.DataFrame(filas, index=["Media", "Mediana", "Desv. est.", "IC 2.5%", "IC 97.5%"]).T
    # Probabilidad posterior de que el coeficiente sea > 0
    tabla["P(>0)"] = [np.mean(muestras["beta"][:, j] > 0) for j in range(p)] + [np.nan] * (len(tabla) - p)
    # Diagnóstico de Geweke (z) por parámetro
    def geweke(x):
        a, b = x[: len(x) // 10], x[len(x) // 2:]
        return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b) + 1e-300)
    tabla["Geweke z"] = [geweke(muestras["beta"][:, j]) for j in range(p)] + \
                        [geweke(muestras["tau2"])] + \
                        ([geweke(muestras["rho"])] if rho_fijo is None else []) + \
                        ([geweke(muestras["r"])] if familia == "negbin" else [])

    # DIC y WAIC
    mu_med = muestras["mu"].mean(axis=0)
    r_med = np.nanmean(muestras["r"]) if familia == "negbin" else None
    D_bar = -2 * muestras["loglik"].mean()
    D_hat = -2 * loglik_vec(np.log(mu_med), r_med).sum()
    pD = D_bar - D_hat
    DIC = D_bar + pD
    # WAIC con la log-verosimilitud puntual
    LL = np.array([loglik_vec(np.log(muestras["mu"][s]), muestras["r"][s] if familia == "negbin" else None)
                   for s in range(n_guardar)])
    lppd = np.sum(np.log(np.mean(np.exp(LL - LL.max(axis=0)), axis=0)) + LL.max(axis=0))
    p_waic = np.sum(LL.var(axis=0))
    WAIC = -2 * (lppd - p_waic)
    tasas = {"beta": acc_b / n_iter, "phi": acc_phi / max(tot_phi, 1),
             "rho": acc_rho / n_iter if rho_fijo is None else np.nan,
             "r": acc_r / n_iter if familia == "negbin" else np.nan}
    return {
        "nombre": nombre or ("CAR Leroux" + (f" (rho = {rho_fijo})" if rho_fijo is not None else "")),
        "tabla": tabla, "muestras": muestras, "ajustados": mu_med,
        "phi": muestras["phi"].mean(axis=0), "DIC": DIC, "pD": pD, "WAIC": WAIC, "p_waic": p_waic,
        "loglik_media": muestras["loglik"].mean(), "tasas_aceptacion": tasas, "nombres": nombres,
        "y": y,
    }


# =============================================================================
# 12. GEOESTADÍSTICA: SEMIVARIOGRAMA Y KRIGING ORDINARIO
# =============================================================================

def semivariograma_empirico(xy, z, n_clases=15, d_max=None):
    """Semivariograma experimental (skgstat.Variogram / pykrige)."""
    xy = np.asarray(xy, float)
    z = np.asarray(z, float)
    i, j = np.triu_indices(len(z), k=1)
    d = np.sqrt(((xy[i] - xy[j]) ** 2).sum(axis=1))
    g = 0.5 * (z[i] - z[j]) ** 2
    if d_max is None:
        d_max = d.max() / 2
    bordes = np.linspace(0, d_max, n_clases + 1)
    h, gam, npar = [], [], []
    for a, b in zip(bordes[:-1], bordes[1:]):
        s = (d > a) & (d <= b)
        if s.sum() >= 5:
            h.append(d[s].mean())
            gam.append(g[s].mean())
            npar.append(s.sum())
    return np.array(h), np.array(gam), np.array(npar)


def modelo_variograma(h, nugget, meseta_parcial, rango, tipo="esferico"):
    h = np.asarray(h, float)
    if tipo == "esferico":
        g = np.where(h < rango, meseta_parcial * (1.5 * h / rango - 0.5 * (h / rango) ** 3), meseta_parcial)
    elif tipo == "exponencial":
        g = meseta_parcial * (1 - np.exp(-3 * h / rango))
    elif tipo == "gaussiano":
        g = meseta_parcial * (1 - np.exp(-3 * (h / rango) ** 2))
    else:
        raise ValueError(tipo)
    return nugget + g


def ajustar_variograma(h, gam, npar, tipo="esferico", rango_min=None, rango_max=None):
    """Ajuste por mínimos cuadrados ponderados (pesos = n pares / h^2, criterio de Cressie).

    El rango se acota entre la primera distancia y el doble de la distancia máxima para evitar
    soluciones degeneradas cuando el semivariograma es plano (efecto pepita puro).
    """
    w = npar / np.maximum(h, 1e-9) ** 2
    w = w / w.sum()
    rmin = rango_min if rango_min is not None else max(h.min() * 0.5, 1e-6)
    rmax = rango_max if rango_max is not None else 2 * h.max()
    gmax = max(gam.max(), 1e-12)

    def obj(th):
        nug, ps, rg = np.exp(th)
        return np.sum(w * (gam - modelo_variograma(h, nug, ps, rg, tipo)) ** 2) / gmax**2

    mejor = None
    for r0 in np.linspace(rmin * 1.5, rmax * 0.7, 6):
        x0 = np.log([max(gam.min() * 0.5, gmax * 1e-3), max(gam.max() - gam.min(), gmax * 1e-3), r0])
        opt = optimize.minimize(obj, x0, method="L-BFGS-B",
                                bounds=[(np.log(gmax * 1e-6), np.log(gmax * 5)), (np.log(gmax * 1e-6), np.log(gmax * 5)),
                                        (np.log(rmin), np.log(rmax))])
        if mejor is None or opt.fun < mejor.fun:
            mejor = opt
    nug, ps, rg = np.exp(mejor.x)
    pred = modelo_variograma(h, nug, ps, rg, tipo)
    ss_res = np.sum(npar * (gam - pred) ** 2)
    ss_tot = np.sum(npar * (gam - np.average(gam, weights=npar)) ** 2)
    return {"tipo": tipo, "nugget": nug, "meseta_parcial": ps, "meseta": nug + ps, "rango": rg,
            "R2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan, "obj": mejor.fun}


def kriging_ordinario(xy, z, xy_pred, vario, n_vecinos=None):
    """Kriging ordinario (pykrige.ok.OrdinaryKriging). Devuelve (predicción, varianza)."""
    xy = np.asarray(xy, float)
    z = np.asarray(z, float)
    xy_pred = np.asarray(xy_pred, float)
    n = len(z)
    gfun = lambda h: modelo_variograma(h, vario["nugget"], vario["meseta_parcial"], vario["rango"], vario["tipo"])
    if n_vecinos is None or n_vecinos >= n:
        D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(axis=2))
        G = gfun(D)
        np.fill_diagonal(G, 0.0)
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = G
        A[n, :n] = A[:n, n] = 1.0
        Ainv = np.linalg.inv(A)
        pred = np.empty(len(xy_pred))
        var = np.empty(len(xy_pred))
        for s in range(0, len(xy_pred), 5000):
            P = xy_pred[s:s + 5000]
            d0 = np.sqrt(((P[:, None] - xy[None]) ** 2).sum(axis=2))
            b = np.column_stack([gfun(d0), np.ones(len(P))])
            lam = b @ Ainv.T
            pred[s:s + 5000] = lam[:, :n] @ z
            var[s:s + 5000] = np.sum(lam * b, axis=1)
        return pred, var
    tree = cKDTree(xy)
    pred = np.empty(len(xy_pred))
    var = np.empty(len(xy_pred))
    for k, p0 in enumerate(xy_pred):
        _, idx = tree.query(p0, k=n_vecinos)
        P = xy[idx]
        D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(axis=2))
        m = len(idx)
        A = np.ones((m + 1, m + 1))
        A[:m, :m] = gfun(D)
        np.fill_diagonal(A[:m, :m], 0.0)
        A[m, m] = 0.0
        b = np.ones(m + 1)
        b[:m] = gfun(np.sqrt(((P - p0) ** 2).sum(axis=1)))
        lam = np.linalg.solve(A, b)
        pred[k] = lam[:m] @ z[idx]
        var[k] = lam @ b
    return pred, var


def validacion_cruzada_kriging(xy, z, vario):
    """Validación cruzada dejando uno fuera para el kriging ordinario."""
    n = len(z)
    pred = np.empty(n)
    for i in range(n):
        m = np.arange(n) != i
        p_, _ = kriging_ordinario(xy[m], z[m], xy[i:i + 1], vario)
        pred[i] = p_[0]
    return pred


# =============================================================================
# 13. UTILIDADES VARIAS
# =============================================================================

def radiacion_extraterrestre(lat_grados, mes):
    """Radiación extraterrestre diaria media Ra (MJ m-2 dia-1) para el día 15 de cada mes
    (FAO-56, ec. 21). Sirve como control del ciclo astronómico de la radiación."""
    lat = np.radians(np.asarray(lat_grados, float))
    dias = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
    J = dias[np.asarray(mes, int) - 1]
    dr = 1 + 0.033 * np.cos(2 * np.pi * J / 365)
    dec = 0.409 * np.sin(2 * np.pi * J / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(lat) * np.tan(dec), -1, 1))
    Gsc = 0.0820
    return (24 * 60 / np.pi) * Gsc * dr * (ws * np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.sin(ws))


def vif(X):
    """Factor de inflación de varianza para cada columna de X (statsmodels variance_inflation_factor)."""
    Xv = X.values.astype(float) if isinstance(X, pd.DataFrame) else np.asarray(X, float)
    nombres = list(X.columns) if isinstance(X, pd.DataFrame) else [f"x{i}" for i in range(Xv.shape[1])]
    out = []
    for j in range(Xv.shape[1]):
        otros = np.delete(Xv, j, axis=1)
        A = np.column_stack([np.ones(len(Xv)), otros])
        b = np.linalg.lstsq(A, Xv[:, j], rcond=None)[0]
        r2 = 1 - np.sum((Xv[:, j] - A @ b) ** 2) / np.sum((Xv[:, j] - Xv[:, j].mean()) ** 2)
        out.append(1 / (1 - r2) if r2 < 1 else np.inf)
    return pd.Series(out, index=nombres, name="VIF")


def agregar_norte_escala(fig):
    """Añade flecha de norte y barra de escala a cada eje que sea un mapa de Colombia.

    Reconoce los mapas por su aspecto igual y sus límites: en grados (lon/lat) o en metros
    MAGNA-SIRGAS Origen Nacional (EPSG:9377). No repite la flecha si el eje ya tiene una "N",
    y pone la barra en la esquina inferior que no tape la leyenda.
    """
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for ax in fig.axes:
        asp = ax.get_aspect()
        if not (asp == "equal" or (isinstance(asp, (int, float)) and abs(asp - 1) < 1e-9)):
            continue
        x0, x1 = sorted(ax.get_xlim()); y0, y1 = sorted(ax.get_ylim())
        grados = -82 <= x0 and x1 <= -64 and -6 <= y0 and y1 <= 15
        metros = 3.5e6 <= x0 and x1 <= 6.5e6 and 0.8e6 <= y0 and y1 <= 3.5e6
        if not (grados or metros):
            continue
        ax.set_autoscale_on(False)
        # cajas que no se deben tapar (leyendas y flechas ya existentes), en fracción del eje
        inv = ax.transAxes.inverted()
        ocupado = []
        if ax.get_legend() is not None:
            ocupado.append(ax.get_legend().get_window_extent(rend).transformed(inv))
        tiene_n = False
        for t in ax.texts:
            if t.get_text().strip() == "N":
                tiene_n = True
                ocupado.append(t.get_window_extent(rend).transformed(inv).expanded(1.5, 4))
        if not tiene_n:
            ax.annotate("N", xy=(0.07, 0.96), xytext=(0.07, 0.86), xycoords="axes fraction", textcoords="axes fraction",
                        ha="center", va="center", fontsize=10, fontweight="bold", zorder=20,
                        arrowprops=dict(facecolor="black", edgecolor="black", width=2.2, headwidth=7.5, headlength=7))
        yb = y0 + 0.05 * (y1 - y0)
        km_por_unidad = 111.32 * np.cos(np.radians(yb)) if grados else 1 / 1000
        ancho_km = (x1 - x0) * km_por_unidad
        opciones = [10, 20, 25, 50, 100, 150, 200, 250, 300, 400, 500]
        km = max([v for v in opciones if v <= 0.22 * ancho_km] or [10])
        largo = km / km_por_unidad
        fx = largo / (x1 - x0)                      # largo de la barra en fracción del eje
        caja_w, caja_h = fx + 0.14, 0.09
        sitio = None
        for cx, cy in [(0.035, 0.01), (0.965 - caja_w, 0.01), (0.965 - caja_w, 0.89)]:
            caja = Bbox.from_bounds(cx, cy, caja_w, caja_h)
            if not any(caja.overlaps(o) for o in ocupado):
                sitio = (cx, cy); break
        if sitio is None:
            sitio = (0.965 - caja_w, 0.01)
        xb = x0 + (sitio[0] + 0.015) * (x1 - x0)
        yb = y0 + (sitio[1] + 0.04) * (y1 - y0)
        alto = 0.012 * (y1 - y0)
        ax.add_patch(Rectangle((x0 + sitio[0] * (x1 - x0), y0 + sitio[1] * (y1 - y0)), caja_w * (x1 - x0), caja_h * (y1 - y0),
                               facecolor="white", edgecolor="none", alpha=0.75, zorder=18))
        for i in range(2):
            ax.add_patch(Rectangle((xb + i * largo / 2, yb), largo / 2, alto, facecolor="black" if i == 0 else "white",
                                   edgecolor="black", linewidth=0.7, zorder=19))
        for i, t in enumerate(["0", f"{km / 2:g}", f"{km:g} km"]):
            ax.text(xb + i * largo / 2, yb - 0.008 * (y1 - y0), t, ha="left" if i == 2 else "center", va="top",
                    fontsize=8, zorder=20)


def guardar_figura(fig, ruta, dpi=200):
    """Guarda una figura creando la carpeta si no existe. A los mapas les añade norte y escala."""
    from pathlib import Path
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    agregar_norte_escala(fig)
    fig.savefig(ruta, dpi=dpi, bbox_inches="tight")


def guardar_geotiff(ruta, arr, transform, nodata=-9999.0):
    """Guarda un ráster de una banda en EPSG:4326 como GeoTIFF (para abrirlo en QGIS/ArcGIS).

    transform = (x0, dx, y0, dy) como en leer_geotiff. Usa rasterio si está instalado; si no, tifffile.
    """
    from pathlib import Path
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    a = np.where(np.isfinite(arr), arr, nodata).astype("float32")
    x0, dx, y0, dy = transform
    try:
        import rasterio
        from rasterio.transform import from_origin
        with rasterio.open(ruta, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype="float32",
                           crs="EPSG:4326", transform=from_origin(x0, y0, dx, -dy), nodata=nodata, compress="lzw") as dst:
            dst.write(a, 1)
        return
    except ImportError:
        pass
    import tifffile
    geokeys = (1, 1, 0, 4, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326, 2054, 0, 1, 9102)
    extratags = [(33550, "d", 3, (dx, -dy, 0.0), False),
                 (33922, "d", 6, (0.0, 0.0, 0.0, x0, y0, 0.0), False),
                 (34735, "H", len(geokeys), geokeys, False),
                 (42113, "s", 0, str(nodata), False)]
    tifffile.imwrite(ruta, a, extratags=extratags)


def latente_gpc(gpc, X):
    """Media y varianza posterior de la función latente de un GaussianProcessClassifier binario.

    Usa gpc.latent_mean_and_variance (scikit-learn >= 1.7); en versiones anteriores reproduce el
    mismo cálculo con los atributos internos del estimador (aproximación de Laplace).
    """
    if hasattr(gpc, "latent_mean_and_variance"):
        return gpc.latent_mean_and_variance(X)
    from scipy.linalg import solve
    est = gpc.base_estimator_
    K_star = est.kernel_(est.X_train_, X)
    f_star = K_star.T.dot(est.y_train_ - est.pi_)
    v = solve(est.L_, est.W_sr_[:, np.newaxis] * K_star)
    var_f = est.kernel_.diag(X) - np.einsum("ij,ij->j", v, v)
    return f_star, var_f


# =============================================================================
# Apoyo para las librerías originales (libpysal / esda)
# =============================================================================

def grafica_moran_esda(ax, mi, titulo=None, etiqueta="Variable"):
    """Diagrama de dispersión de Moran a partir de un objeto esda.Moran (como splot.esda.plot_moran_simulation
    deja el diagrama): valores estandarizados frente a su rezago espacial, con la recta de pendiente I."""
    from libpysal.weights import lag_spatial
    z = np.asarray(mi.z, float)
    lag = lag_spatial(mi.w, z)
    ax.scatter(z, lag, s=25, color="#4c72b0", edgecolor="white", linewidth=0.4, alpha=0.85)
    xx = np.linspace(z.min(), z.max(), 50)
    ax.plot(xx, mi.I * xx, color="#c44e52", lw=2)
    ax.axhline(0, color="0.4", lw=0.8, ls="--")
    ax.axvline(0, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel(f"{etiqueta} (estandarizada)")
    ax.set_ylabel("Rezago espacial")
    ax.set_title(titulo or f"Moran: I = {mi.I:.3f}, p = {mi.p_sim:.3f}", fontsize=11, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    return mi


def a_shapely(geom):
    """Convierte una geometría de este módulo (lista de polígonos con anillos) en un objeto de shapely,
    para pasarla a libpysal, pointpats o spopt."""
    from shapely.geometry import MultiPolygon, Point, Polygon
    if isinstance(geom, tuple):
        return Point(geom)
    polis = [Polygon(p[0], p[1:]) for p in _poligonos(geom)]
    if not polis:
        return Polygon()
    return polis[0] if len(polis) == 1 else MultiPolygon(polis)
