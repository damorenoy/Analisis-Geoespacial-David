# %% [markdown]
# # 12 · Modelos CAR, jerárquicos y CAR + jerárquicos (bayesianos)
#
# Capítulos «CAR» (`11_CAR`), «Heterogeneidad espacial: modelos jerárquicos» (`12_Jerarquicos`) y «Dependencia y heterogeneidad espacial» (`12_CARJerarquicos`) del libro. En el libro se ajustan con **R-INLA**; aquí con un MCMC propio (`modelo_bayes`, mismos priors que CARBayes) y las salidas se imprimen con el formato de `summary(inla_model)`.
#
# **Parte A — CAR (áreas).** Conteo de meses de bajo rendimiento en los 49 municipios con plantas, con offset log(meses observados):
# GLM Poisson → efecto aleatorio iid → **ICAR (Besag)** → **BYM** (ICAR + iid) → **Leroux** (ρ libre).
#
# **Parte B — Jerárquicos.** Probabilidad de que un mes de una planta sea de bajo rendimiento (1 929 plantas-mes), con las anomalías estandarizadas de nubosidad, precipitación y radiación extraterrestre:
# intercepto aleatorio por **planta**, por **departamento**, y **pendiente aleatoria** de la anomalía de nubosidad por departamento (¿la nubosidad pesa distinto en cada región?).
#
# **Parte C — CAR + jerárquico.** Dependencia espacial (ICAR entre municipios) y heterogeneidad (efecto por departamento o por planta) en el mismo modelo.

# %%
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from herramientas_espaciales import *
from modelos_avanzados import modelo_bayes, resumen_bayes, resumen_glm, texto_a_imagen

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titleweight": "bold"})
RAIZ = Path("..")
PROC = RAIZ / "datos" / "procesados"
SALIDA = RAIZ / "resultados" / "analisis_espacial"
FIG = SALIDA / "figuras" / "12_car_jerarquicos"
SAL = SALIDA / "figuras" / "salidas"
FIG.mkdir(parents=True, exist_ok=True); SAL.mkdir(parents=True, exist_ok=True)
N_ITER, BURN = 40000, 15000

mun = leer_gpkg(PROC / "municipios.gpkg")
var_mun = pd.read_csv(SALIDA / "datos" / "municipios_variables.csv", index_col="id_mun")
mun = mun.join(var_mun.drop(columns=[c for c in var_mun.columns if c in mun.columns]))
dep = leer_gpkg(PROC / "departamentos.gpkg")
geo_dep = dep.geometry.tolist()
ma = mun[mun.tiene_plantas.fillna(False).astype(bool)].copy().reset_index()
ma["x"], ma["y"] = proyectar_magna(ma["lon_c"], ma["lat_c"])
w = pesos_knn(ma[["x", "y"]].values, k=4).simetrica()
w.transform = "R"
COV = {"nubosidad": "Nubosidad", "precip_anual": "Precipitacion", "estacionalidad_precip": "Estacionalidad", "rad_ideam": "Radiacion"}
Xa = ((ma[list(COV)] - ma[list(COV)].mean()) / ma[list(COV)].std()).rename(columns=COV)
ya = ma["n_bajo"].values
off = np.log(ma["n_meses"].values)
idx_mun = np.arange(len(ma))
_, idx_dep_mun = np.unique(ma["departamento"], return_inverse=True)
print(f"Parte A: {len(ma)} municipios, {ya.sum():.0f} meses de bajo rendimiento, {len(np.unique(idx_dep_mun))} departamentos | {w}")

pm = pd.read_csv(SALIDA / "datos" / "plantas_mes.csv")
ANOM = {"nub_anom": "Anom_nubosidad", "pre_anom": "Anom_precip", "Ra_anom": "Anom_Ra"}
Xp = ((pm[list(ANOM)] - pm[list(ANOM)].mean()) / pm[list(ANOM)].std()).rename(columns=ANOM)
yp = pm["bajo_rend"].values
_, idx_pl = np.unique(pm["codigo_xm"], return_inverse=True)
nombres_dep, idx_dep = np.unique(pm["departamento"], return_inverse=True)
pos_mun = {m_: i for i, m_ in enumerate(ma["index"])}
idx_mun_pm = pm["id_mun"].map(pos_mun).values.astype(int)
print(f"Parte B: {len(pm)} plantas-mes, {yp.sum()} de bajo rendimiento, {idx_pl.max() + 1} plantas, {len(nombres_dep)} departamentos")
print(pd.Series(nombres_dep[idx_dep]).value_counts().to_string())

def ajustar(*args, **kw):
    t0 = time.time()
    r = modelo_bayes(*args, n_iter=N_ITER, burnin=BURN, verbose=False, **kw)
    print(f"[{r['nombre']}: {time.time() - t0:.0f} s]")
    return r

# %% [markdown]
# # Parte A · Modelos CAR para los municipios
# ## A.1 GLM Poisson (`sm.GLM(y, X, family=Poisson(), offset=log(E))`)

# %%
glm_p = glm(ya, Xa, familia="poisson", offset=off, nombre="GLM Poisson")
t = resumen_glm(glm_p, "n_bajo")
_ = texto_a_imagen(t, SAL / "12_glm_poisson_municipios.png")
rp = (ya - glm_p.fittedvalues) / np.sqrt(glm_p.fittedvalues)
mi_glm = moran(rp, w)
print(f"\nPearson χ²/gl = {np.sum(rp**2) / (len(ya) - glm_p.k):.2f} (sobredispersión) | Moran residuos: I = {mi_glm['I']:.3f}, p = {mi_glm['p_sim']:.3f}")

# %% [markdown]
# ## A.2 Efecto iid, ICAR (Besag), BYM y Leroux
# * iid: `f(id, model = "iid")` — heterogeneidad no estructurada.
# * ICAR: `f(id, model = "besag", graph = W)` — dependencia espacial pura (ρ = 1).
# * BYM: `f(id, model = "bym", graph = W)` — ICAR + iid.
# * Leroux: `f(id, model = "besagproper2")` / CARBayes `S.CARleroux` — mezcla con ρ estimado.

# %%
mods_a = {}
mods_a["iid"] = ajustar(ya, Xa, "poisson", off, [{"nombre": "id_mun (iid)", "indice": idx_mun, "tipo": "iid"}], nombre="Poisson + iid")
mods_a["ICAR"] = ajustar(ya, Xa, "poisson", off, [{"nombre": "id_mun (besag)", "indice": idx_mun, "tipo": "icar", "w": w}], nombre="Poisson + ICAR (besag)")
mods_a["BYM"] = ajustar(ya, Xa, "poisson", off, [{"nombre": "id_mun (besag)", "indice": idx_mun, "tipo": "icar", "w": w},
                                                {"nombre": "id_mun (iid)", "indice": idx_mun, "tipo": "iid"}], nombre="Poisson + BYM")
mods_a["Leroux"] = ajustar(ya, Xa, "poisson", off, [{"nombre": "id_mun (leroux)", "indice": idx_mun, "tipo": "leroux", "w": w}], nombre="Poisson + Leroux")
for nom, r in mods_a.items():
    print()
    modelo_inla = {"iid": "iid", "ICAR": "besag", "BYM": "bym", "Leroux": "besagproper2"}[nom]
    t = resumen_bayes(r, f"Call:\n   inla(n_bajo ~ Nubosidad + Precipitacion + Estacionalidad + Radiacion\n        + f(id_mun, model = \"{modelo_inla}\", graph = W), family = \"poisson\", offset = log(E))")
    texto_a_imagen(t, SAL / f"12_A_{nom.lower()}.png")

# %% [markdown]
# ## A.3 Comparación y razones de tasas (IRR)

# %%
def moran_resid(r, y_, w_):
    mu = r["ajustados"]
    return moran((y_ - mu) / np.sqrt(mu), w_)

filas = [{"Modelo": "GLM Poisson", "DIC": -2 * glm_p.llf + 2 * glm_p.k, "pD": glm_p.k, "WAIC": np.nan,
          "Moran resid.": mi_glm["I"], "p Moran": mi_glm["p_sim"]}]
for nom, r in mods_a.items():
    mr = moran_resid(r, ya, w)
    filas.append({"Modelo": r["nombre"], "DIC": r["DIC"], "pD": r["pD"], "WAIC": r["WAIC"], "Moran resid.": mr["I"], "p Moran": mr["p_sim"]})
comp_a = pd.DataFrame(filas).set_index("Modelo")
print(comp_a.round(3).to_string())
_ = texto_a_imagen("Parte A — municipios (Poisson, offset log E). Para el GLM: AIC en la columna DIC\n\n" + comp_a.round(3).to_string(), SAL / "12_A_comparacion.png")

irr = pd.DataFrame({nom: np.exp(r["fijos"]["mean"]) for nom, r in mods_a.items()}).drop("Constante")
irr.insert(0, "GLM Poisson", np.exp(glm_p.params.drop("Constante")))
print("\nRazón de tasas (IRR) por 1 desviación estándar de cada covariable:\n", irr.round(3).to_string())

# %% [markdown]
# ## A.4 Mapas: tasa estandarizada observada, efecto espacial y riesgo relativo ajustado (BYM)

# %%
geo_a = ma.geometry.tolist()
smr = ya / (ma["n_meses"].values * ya.sum() / ma["n_meses"].sum())
u_sp = mods_a["BYM"]["aleatorios"]["id_mun (besag)"]["mean"].values
u_iid = mods_a["BYM"]["aleatorios"]["id_mun (iid)"]["mean"].values
rr = mods_a["BYM"]["ajustados"] / (ma["n_meses"].values * ya.sum() / ma["n_meses"].sum())
fig, axs = plt.subplots(1, 4, figsize=(22, 7))
for ax, val, tit, cm, centro in [(axs[0], smr, "Razón observada / esperada (SMR)", "RdYlBu_r", 1),
                                  (axs[1], np.exp(u_sp), "exp(efecto espacial ICAR) — BYM", "RdYlBu_r", 1),
                                  (axs[2], np.exp(u_iid), "exp(efecto no estructurado iid) — BYM", "RdYlBu_r", 1),
                                  (axs[3], rr, "Riesgo relativo ajustado (BYM)", "RdYlBu_r", 1)]:
    dibujar_poligonos(ax, geo_dep, facecolor="#f4f4f4", edgecolor="0.6", linewidth=0.3)
    lim = min(max(abs(np.log(np.clip(val, 0.05, None))).max(), 0.1), np.log(5))
    pc = dibujar_poligonos(ax, geo_a, valores=np.log(np.clip(val, 0.05, None)), cmap=cm, vmin=-lim, vmax=lim, edgecolor="k", linewidth=0.2, zorder=2)
    cb = plt.colorbar(pc, ax=ax, shrink=0.55)
    tk = np.linspace(-lim, lim, 5); cb.set_ticks(tk); cb.set_ticklabels([f"{np.exp(v):.2f}" for v in tk])
    formato_mapa(ax, tit, ejes=False, extension=(-78, -70.2, 1.8, 12.3)); ax.title.set_fontsize(10)
plt.tight_layout(); guardar_figura(fig, FIG / "mapas_bym.png"); plt.show()

# %% [markdown]
# # Parte B · Modelos jerárquicos (plantas-mes)
# ## B.1 GLM logístico sin efectos aleatorios y con intercepto aleatorio

# %%
glm_b = glm(yp, Xp, familia="binomial", nombre="GLM logit")
mods_b = {}
mods_b["Intercepto planta"] = ajustar(yp, Xp, "binomial", None, [{"nombre": "planta (iid)", "indice": idx_pl, "tipo": "iid"}],
                                     nombre="Logit + intercepto aleatorio por planta")
mods_b["Intercepto departamento"] = ajustar(yp, Xp, "binomial", None, [{"nombre": "departamento (iid)", "indice": idx_dep, "tipo": "iid"}],
                                           nombre="Logit + intercepto aleatorio por departamento")
mods_b["Planta + pendiente nub. por depto."] = ajustar(
    yp, Xp, "binomial", None,
    [{"nombre": "planta (iid)", "indice": idx_pl, "tipo": "iid"},
     {"nombre": "pendiente Anom_nub | depto", "indice": idx_dep, "tipo": "iid", "z": Xp["Anom_nubosidad"].values}],
    nombre="Logit + intercepto por planta + pendiente aleatoria de la anomalía de nubosidad por departamento")
FORM_B = {"Intercepto planta": ("f(planta, model = \"iid\")", "intercepto_planta"),
          "Intercepto departamento": ("f(depto, model = \"iid\")", "intercepto_depto"),
          "Planta + pendiente nub. por depto.": ("f(planta, model = \"iid\") + f(depto, Anom_nubosidad, model = \"iid\")", "pendiente_depto")}
for nom, r in mods_b.items():
    print()
    f_, arch = FORM_B[nom]
    t = resumen_bayes(r, f"Call:\n   inla(bajo_rend ~ Anom_nubosidad + Anom_precip + Anom_Ra\n        + {f_}, family = \"binomial\")")
    texto_a_imagen(t, SAL / f"12_B_{arch}.png")

# %% [markdown]
# ### Correlación intraclase (ICC)
# En un logit, ICC = σ²ᵤ / (σ²ᵤ + π²/3): la fracción de la variación latente que se debe a la planta (o al departamento).

# %%
for nom in ["Intercepto planta", "Intercepto departamento"]:
    r = mods_b[nom]
    ef = [k for k in r["aleatorios"]][0]
    s2 = r["muestras"][ef + "_var"].mean()
    print(f"{nom}: σ²ᵤ = {s2:.3f} → ICC = {s2 / (s2 + np.pi**2 / 3):.3f}")

# %% [markdown]
# ## B.2 Pendientes aleatorias: efecto de la anomalía de nubosidad en cada departamento

# %%
r = mods_b["Planta + pendiente nub. por depto."]
b_nub = r["fijos"].loc["Anom_nubosidad", "mean"]
pend = r["aleatorios"]["pendiente Anom_nub | depto"].copy()
pend.index = nombres_dep
pend["n plantas-mes"] = pd.Series(nombres_dep[idx_dep]).value_counts().reindex(nombres_dep).values
pend["pendiente total"] = b_nub + pend["mean"]
pend["OR por SD"] = np.exp(pend["pendiente total"])
pend = pend.sort_values("pendiente total")
print(pend.round(3).to_string())
_ = texto_a_imagen("Pendiente de la anomalía de nubosidad por departamento\n(β fijo + efecto aleatorio; OR por 1 SD)\n\n" + pend.round(3).to_string(), SAL / "12_B_pendientes.png")

fig, axs = plt.subplots(1, 2, figsize=(14, 5))
ax = axs[0]
yy = np.arange(len(pend))
ax.errorbar(pend["pendiente total"], yy, xerr=[pend["mean"] - pend["0.025quant"], pend["0.975quant"] - pend["mean"]], fmt="o", color="#4c72b0", capsize=3)
ax.axvline(b_nub, color="#c44e52", ls="--", label=f"Efecto fijo = {b_nub:.2f}")
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels([f"{d} (n={n})" for d, n in zip(pend.index, pend["n plantas-mes"])], fontsize=8)
ax.set_xlabel("Pendiente de la anomalía de nubosidad (log-odds por SD)"); ax.set_title("Pendientes aleatorias por departamento (IC 95 %)"); ax.legend(fontsize=8)
ax.grid(True, ls="--", alpha=0.4)
ax = axs[1]
ri = mods_b["Intercepto planta"]["aleatorios"]["planta (iid)"].sort_values("mean").reset_index(drop=True)
ax.errorbar(np.arange(len(ri)), ri["mean"], yerr=[ri["mean"] - ri["0.025quant"], ri["0.975quant"] - ri["mean"]], fmt="o", ms=3, color="#55a868", elinewidth=0.7)
ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("Plantas (ordenadas)"); ax.set_ylabel("Intercepto aleatorio (log-odds)")
ax.set_title("Diagrama de oruga: intercepto aleatorio por planta"); ax.grid(True, ls="--", alpha=0.4)
plt.tight_layout(); guardar_figura(fig, FIG / "jerarquicos_efectos.png"); plt.show()

# %% [markdown]
# # Parte C · CAR + jerárquico
# * C.1 Municipios: ICAR + intercepto aleatorio por departamento.
# * C.2 Municipios: Leroux + intercepto aleatorio por departamento.
# * C.3 Plantas-mes: intercepto por planta (iid) + efecto espacial ICAR del municipio + pendiente aleatoria de la nubosidad por departamento.

# %%
mods_c = {}
mods_c["ICAR + depto"] = ajustar(ya, Xa, "poisson", off, [{"nombre": "id_mun (besag)", "indice": idx_mun, "tipo": "icar", "w": w},
                                                         {"nombre": "departamento (iid)", "indice": idx_dep_mun, "tipo": "iid"}],
                                 nombre="Poisson + ICAR + departamento")
mods_c["Leroux + depto"] = ajustar(ya, Xa, "poisson", off, [{"nombre": "id_mun (leroux)", "indice": idx_mun, "tipo": "leroux", "w": w},
                                                           {"nombre": "departamento (iid)", "indice": idx_dep_mun, "tipo": "iid"}],
                                   nombre="Poisson + Leroux + departamento")
mods_c["Logit planta + ICAR mun + pendiente depto"] = ajustar(
    yp, Xp, "binomial", None,
    [{"nombre": "planta (iid)", "indice": idx_pl, "tipo": "iid"},
     {"nombre": "id_mun (besag)", "indice": idx_mun_pm, "tipo": "icar", "w": w},
     {"nombre": "pendiente Anom_nub | depto", "indice": idx_dep, "tipo": "iid", "z": Xp["Anom_nubosidad"].values}],
    nombre="Logit + planta + ICAR municipal + pendiente por departamento")
FORM_C = {"ICAR + depto": ("n_bajo ~ Nubosidad + Precipitacion + Estacionalidad + Radiacion\n        + f(id_mun, model = \"besag\", graph = W) + f(depto, model = \"iid\"), family = \"poisson\"", "icar_depto"),
          "Leroux + depto": ("n_bajo ~ Nubosidad + Precipitacion + Estacionalidad + Radiacion\n        + f(id_mun, model = \"besagproper2\", graph = W) + f(depto, model = \"iid\"), family = \"poisson\"", "leroux_depto"),
          "Logit planta + ICAR mun + pendiente depto": ("bajo_rend ~ Anom_nubosidad + Anom_precip + Anom_Ra + f(planta, model = \"iid\")\n        + f(id_mun, model = \"besag\", graph = W) + f(depto, Anom_nubosidad, model = \"iid\"), family = \"binomial\"", "logit_icar")}
for nom, r in mods_c.items():
    print()
    f_, arch = FORM_C[nom]
    t = resumen_bayes(r, f"Call:\n   inla({f_})")
    texto_a_imagen(t, SAL / f"12_C_{arch}.png")

# %% [markdown]
# ## Comparación de todos los modelos bayesianos

# %%
filas = []
for grupo, dic in [("A · municipios", mods_a), ("B · plantas-mes", mods_b), ("C · municipios", {k: v for k, v in mods_c.items() if "Logit" not in k}),
                   ("C · plantas-mes", {k: v for k, v in mods_c.items() if "Logit" in k})]:
    for nom, r in dic.items():
        h = r["hiper"]
        rho = h.loc[[i for i in h.index if i.startswith("Rho")][0], "mean"] if any(i.startswith("Rho") for i in h.index) else np.nan
        filas.append({"Grupo": grupo, "Modelo": nom, "DIC": r["DIC"], "pD": r["pD"], "WAIC": r["WAIC"], "rho Leroux": rho})
filas.append({"Grupo": "B · plantas-mes", "Modelo": "GLM logit (AIC)", "DIC": glm_b.aic, "pD": glm_b.k, "WAIC": np.nan, "rho Leroux": np.nan})
comp = pd.DataFrame(filas).set_index(["Grupo", "Modelo"])
print(comp.round(2).to_string())
_ = texto_a_imagen("Comparación de modelos bayesianos (DIC y WAIC: menor es mejor)\n\n" + comp.round(2).to_string(), SAL / "12_comparacion_todos.png")

# %% [markdown]
# ## Conclusiones
# * **Parte A.** El GLM Poisson tiene sobredispersión (Pearson χ²/gl = 1,8) y algo de autocorrelación en los residuos (Moran I = 0,11, p = 0,07). Cualquier efecto aleatorio baja el DIC (224 → 201–209); el mejor es el **BYM** (DIC 200,9), seguido del ICAR (203,2). En el BYM casi toda la varianza del efecto aleatorio es la parte espacial (precisión 6 frente a 194 de la parte iid) y los residuos dejan de tener autocorrelación. El ρ de Leroux (0,50, IC 0,02–0,95) repite lo del cuaderno 05: con 49 áreas la estructura espacial existe, pero no se separa bien.
# * Una vez se modela el efecto espacial, ninguna covariable climática media es significativa: las diferencias entre municipios en la frecuencia de meses malos las absorbe el efecto aleatorio.
# * **Parte B.** En plantas-mes las tres anomalías son claramente significativas en todos los modelos (nubosidad +0,71, precipitación +0,44, Ra −0,62 log-odds por SD). El intercepto por planta es el que más baja el DIC (1 108 → 1 080) y su ICC es 0,09: un 9 % de la variación latente es propia de cada planta (operación, tecnología, calidad del dato). El intercepto por departamento explica menos (ICC 0,06).
# * **Pendientes aleatorias.** La pendiente de la anomalía de nubosidad casi no cambia entre departamentos (todas entre 0,65 y 0,77, con intervalos que se solapan, y el DIC no mejora): el **efecto de la nubosidad es homogéneo** entre departamentos. La heterogeneidad que detectaron el GWR estacional y la prueba de Chow es entre regímenes de lluvia, no entre departamentos.
# * **Parte C.** En municipios, agregar el departamento al ICAR o al Leroux no mejora al BYM. En plantas-mes, el ICAR municipal toma la varianza que antes tenía el intercepto por planta (su precisión sube de 8 a 139) con el mismo DIC (1 079,5): la parte «propia de cada planta» tiene estructura espacial entre municipios vecinos, pero no agrega capacidad predictiva.

# %%
comp.to_csv(SALIDA / "datos" / "car_jerarquicos_comparacion.csv")
pend.to_csv(SALIDA / "datos" / "pendientes_aleatorias_departamento.csv")
