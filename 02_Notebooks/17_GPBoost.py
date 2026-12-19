# %% [markdown]
# # 17 · GPBoost: árboles de boosting + proceso gaussiano espacial
#
# Capítulo «GPBoost» (`18_GPBoost`) del libro.
#
# GPBoost (Sigrist, 2022) combina un modelo de **árboles de boosting** para la parte fija F(X), que capta relaciones no lineales e interacciones entre covariables, con un **proceso gaussiano** b(s) para el efecto aleatorio espacial:
#
# y = F(X) + b(s) + ε
#
# Aquí se predice el **factor de planta mensual** de cada planta (1 929 plantas-mes) con el clima del mes (nubosidad, precipitación climatológica y su anomalía, radiación extraterrestre Ra), la zona de radiación IDEAM, la elevación y la capacidad. Se comparan cinco modelos:
#
# | Modelo | Parte fija | Efecto espacial |
# |---|---|---|
# | Lineal | OLS | — |
# | Lineal + GP | OLS | GP (Matérn 1,5) |
# | Boosting | árboles | — |
# | Boosting + coordenadas | árboles con lon y lat como covariables | — |
# | **GPBoost** | árboles | GP (Matérn 1,5) |
#
# con dos esquemas de validación: **aleatorio** (80/20 de plantas-mes: la planta ya se conoce) y **por planta** (5 grupos de plantas: predecir plantas nuevas, que es la extrapolación espacial).
#
# > El paquete `gpboost` (`pip install gpboost`) estima F y b de forma conjunta; aquí se usa un retroajuste equivalente con `GradientBoostingRegressor` de scikit-learn y el GP de scikit-learn (`GPBoostSimple`).

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.inspection import partial_dependence

from herramientas_espaciales import *
from modelos_avanzados import GPBoostSimple, gp_espacial, texto_a_imagen

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "17_gpboost"
SAL = SALIDA / "figuras" / "salidas"
FIG.mkdir(parents=True, exist_ok=True); SAL.mkdir(parents=True, exist_ok=True)
dep = leer_gpkg(PROC / "departamentos.gpkg")
geo_dep = dep.geometry.tolist()

pm = pd.read_csv(SALIDA / "datos" / "plantas_mes.csv")
pm["x"], pm["y"] = proyectar_magna(pm["lon"], pm["lat"])
COV = {"nubosidad": "Nubosidad mes (%)", "precip_clim": "Precip. climatológica del mes (mm)", "pre_anom": "Anomalía de precipitación (mm)", "Ra": "Ra (MJ/m²/día)",
       "rad_ideam": "Radiación IDEAM", "elevacion_m": "Elevación (m)", "capacidad_mw": "Capacidad (MW)"}
X = pm[list(COV)].astype(float)
y = pm["factor_planta"].values
coords = pm[["x", "y"]].values / 1000
grupos = pm["codigo_xm"].values
print(f"{len(pm)} plantas-mes de {pm.codigo_xm.nunique()} plantas | factor de planta {y.mean():.4f} ± {y.std():.4f}")
print(X.describe().round(2).to_string())

# %% [markdown]
# ## 1. Definición de los modelos

# %%
class Lineal:
    def fit(self, X, y, c): self.m = LinearRegression().fit(X, y); return self
    def predict(self, X, c): return self.m.predict(X)

class LinealGP:
    """Efectos fijos lineales + GP espacial (equivale a gpb.GPModel(gp_coords=..., cov_function='matern', cov_fct_shape=1.5) con X lineal)."""
    def fit(self, X, y, c):
        self.m = LinearRegression().fit(X, y); b = np.zeros(len(y))
        for _ in range(4):
            self.m = LinearRegression().fit(X, y - b)
            self.gp = gp_espacial(c, y - self.m.predict(X)); b = self.gp.predict(np.round(c, 3))
        return self
    def predict(self, X, c): return self.m.predict(X) + self.gp.predict(np.round(c, 3))

class Boosting:
    def __init__(self, con_coords=False): self.cc = con_coords
    def _X(self, X, c): return np.column_stack([X, c]) if self.cc else np.asarray(X)
    def fit(self, X, y, c):
        self.m = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=0).fit(self._X(X, c), y)
        return self
    def predict(self, X, c): return self.m.predict(self._X(X, c))

MODELOS = {"Lineal": lambda: Lineal(), "Lineal + GP": lambda: LinealGP(), "Boosting": lambda: Boosting(),
           "Boosting + coordenadas": lambda: Boosting(True), "GPBoost (boosting + GP)": lambda: GPBoostSimple(rondas=200, tasa=0.05, profundidad=3, ciclos=4)}

def metricas(p, yt):
    e = p - yt
    return {"RMSE": np.sqrt(np.mean(e**2)), "MAE": np.mean(np.abs(e)), "R²": 1 - np.sum(e**2) / np.sum((yt - yt.mean()) ** 2)}

# %% [markdown]
# ## 2. Validación aleatoria (80/20 de plantas-mes)

# %%
tr_i, te_i = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42)
res_a, pred_a = {}, {}
t0 = time.time()
for nom, f in MODELOS.items():
    m = f().fit(X.iloc[tr_i], y[tr_i], coords[tr_i])
    pred_a[nom] = m.predict(X.iloc[te_i], coords[te_i])
    res_a[nom] = metricas(pred_a[nom], y[te_i])
res_a = pd.DataFrame(res_a).T
print(res_a.round(5).to_string()); print(f"[{time.time() - t0:.0f} s]")

# %% [markdown]
# ## 3. Validación por planta (5 grupos de plantas: plantas nuevas)

# %%
gkf = GroupKFold(n_splits=5)
pred_g = {nom: np.empty(len(y)) for nom in MODELOS}
t0 = time.time()
for trn, tst in gkf.split(X, y, grupos):
    for nom, f in MODELOS.items():
        m = f().fit(X.iloc[trn], y[trn], coords[trn])
        pred_g[nom][tst] = m.predict(X.iloc[tst], coords[tst])
res_g = pd.DataFrame({nom: metricas(p, y) for nom, p in pred_g.items()}).T
print(res_g.round(5).to_string()); print(f"[{time.time() - t0:.0f} s]")

tabla = pd.concat({"Aleatoria 80/20": res_a, "Por planta (GroupKFold 5)": res_g}, axis=1)
print("\n", tabla.round(5).to_string())
_ = texto_a_imagen(f"Factor de planta mensual — {len(y)} plantas-mes (desv. est. {y.std():.4f})\n\n" + tabla.round(5).to_string(), SAL / "17_gpboost_validacion.png")

fig, axs = plt.subplots(1, 2, figsize=(14, 4.2))
for ax, r, tit in [(axs[0], res_a, "Validación aleatoria 80/20"), (axs[1], res_g, "Validación por planta (plantas nuevas)")]:
    c = ["#c44e52" if "GPBoost" in i else ("#dd8452" if "GP" in i else "#4c72b0") for i in r.index]
    ax.barh(r.index, r["RMSE"], color=c); ax.invert_yaxis(); ax.set_xlim(r["RMSE"].min() * 0.95, r["RMSE"].max() * 1.02)
    for i, v in enumerate(r["RMSE"]): ax.text(v, i, f" {v:.4f}", va="center", fontsize=8)
    ax.set_xlabel("RMSE del factor de planta"); ax.set_title(tit); ax.grid(True, axis="x", ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "validacion_modelos.png"); plt.show()

# %% [markdown]
# ## 4. Modelo GPBoost con todos los datos
# ### Parámetros de covarianza (equivale a `gp_model.summary()`)

# %%
gpb = GPBoostSimple(rondas=200, tasa=0.05, profundidad=3, ciclos=4).fit(X, y, coords)
par = gpb.resumen(X, y, coords)
print("Convergencia del retroajuste (RMSE por ciclo):", np.round(gpb.historial, 5))
print(f"\nKernel GP ajustado: {gpb.gp.kernel_}")
txt = ("=====================================================\n"
       "Model summary (GPBoost: boosting + GP espacial)\n"
       f"Nb. observations: {len(y)}   Nb. groups / sites: {len(np.unique(np.round(coords, 3), axis=0))}\n"
       "-----------------------------------------------------\nCovariance parameters:\n"
       + "\n".join(f"  {k:<12}{v:>14.6g}" for k, v in par.items())
       + f"\n  (GP_range en km, Matérn ν = 1,5; rango práctico ≈ {par['GP_range'] * 4.75:.0f} km)"
       + "\n-----------------------------------------------------\nTree-boosting: 200 árboles, tasa 0.05, profundidad 3\n=====================================================")
print(txt)
_ = texto_a_imagen(txt, SAL / "17_gpboost_resumen.png")

# %% [markdown]
# ### Importancia de las variables y dependencia parcial de la parte de árboles F(X)

# %%
imp = pd.Series(gpb.F.feature_importances_, index=[COV[c] for c in COV]).sort_values()
fig, axs = plt.subplots(1, 4, figsize=(21, 4.2))
axs[0].barh(imp.index, imp.values, color="#4c72b0"); axs[0].set_title("Importancia (reducción de impureza)"); axs[0].grid(True, axis="x", ls="--", alpha=0.4)
for ax, j in zip(axs[1:], [0, 2, 3]):
    pdp = partial_dependence(gpb.F, X.values, [j], grid_resolution=40)
    ax.plot(pdp["grid_values"][0], pdp["average"][0], color="#c44e52", lw=2)
    ax.plot(X.iloc[:, j], np.full(len(X), pdp["average"][0].min()), "|", color="0.4", alpha=0.2)
    ax.set_xlabel(list(COV.values())[j]); ax.set_ylabel("Efecto parcial sobre el FP"); ax.set_title(f"Dependencia parcial: {list(COV.values())[j]}", fontsize=10)
    ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "importancia_dependencia_parcial.png"); plt.show()

# %% [markdown]
# ### Efecto aleatorio espacial b(s) de cada planta

# %%
u = pm.groupby("codigo_xm").agg(lon=("lon", "first"), lat=("lat", "first"), x=("x", "first"), y=("y", "first"), fp=("factor_planta", "mean")).reset_index()
u["b"] = gpb.gp.predict(np.round(u[["x", "y"]].values / 1000, 3))
fig, axs = plt.subplots(1, 2, figsize=(14, 7.5))
dibujar_poligonos(axs[0], geo_dep, facecolor="#f4f4f4", edgecolor="0.6", linewidth=0.3)
lim = np.abs(u["b"]).max()
sc = axs[0].scatter(u.lon, u.lat, c=u["b"], cmap="RdBu", vmin=-lim, vmax=lim, s=60, edgecolor="k", linewidth=0.4, zorder=4)
plt.colorbar(sc, ax=axs[0], shrink=0.6, label="b(s): efecto espacial sobre el FP")
formato_mapa(axs[0], "GPBoost: efecto aleatorio espacial por planta", extension=(-78, -70.2, 1.8, 12.3))
axs[1].scatter(pred_g["Boosting"], y, s=6, alpha=0.35, color="#4c72b0", label=f"Boosting (RMSE {res_g.loc['Boosting', 'RMSE']:.4f})")
axs[1].scatter(pred_g["GPBoost (boosting + GP)"], y, s=6, alpha=0.35, color="#c44e52", label=f"GPBoost (RMSE {res_g.loc['GPBoost (boosting + GP)', 'RMSE']:.4f})")
axs[1].plot([y.min(), y.max()], [y.min(), y.max()], "k--", lw=0.8)
axs[1].set_xlabel("Predicho (validación por planta)"); axs[1].set_ylabel("Observado"); axs[1].legend(fontsize=8, markerscale=3)
axs[1].set_title("Factor de planta mensual: plantas nuevas"); axs[1].grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "efecto_espacial_gpboost.png"); plt.show()

# %% [markdown]
# ## 5. Conclusiones
# * **Validación aleatoria** (la planta ya se conoce): el efecto espacial mejora mucho al modelo lineal (RMSE 0,0344 → 0,0294, R² 0,26 → 0,46) y los árboles hacen casi todo el trabajo (boosting 0,0286). GPBoost es el mejor por poco (0,0285, R² 0,49).
# * **Validación por planta** (plantas nuevas): el GP **empeora** al lineal (0,0361 → 0,0374) y no ayuda a los árboles (boosting 0,0334 frente a GPBoost 0,0339). El rango del GP queda en el límite inferior (5 km, rango práctico ≈ 24 km): b(s) es en la práctica un efecto propio de cada sitio, que no se transfiere a plantas vecinas.
# * Es la misma conclusión de los cuadernos 11, 14 y 15 desde un modelo de aprendizaje automático: **lo que se puede predecir de una planta nueva viene del clima** y del tamaño de la planta, con relaciones no lineales que los árboles capturan: la capacidad y la nubosidad del mes son las variables más importantes, y el efecto parcial de la nubosidad es casi plano hasta ≈ 80 % y cae con fuerza por encima de ese valor; lo que la diferencia de sus vecinas es propio de la planta.

# %%
tabla.to_csv(SALIDA / "datos" / "gpboost_validacion.csv")
