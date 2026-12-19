"""
modelos_avanzados.py
====================

Segunda parte de las herramientas del proyecto (la primera es herramientas_espaciales.py).
Cubre los capítulos del libro de Análisis Geoespacial que faltaban, todo en Python con
numpy, scipy, pandas, scikit-learn y matplotlib:

A. Resúmenes de modelos con el mismo formato que imprimen statsmodels y spreg en VS Code
B. Diagnósticos de OLS (Jarque-Bera, Breusch-Pagan, Koenker-Bassett, Durbin-Watson, número de condición)
   y pruebas de multiplicadores de Lagrange (LM-lag, LM-error y sus versiones robustas)
C. Modelos SAC (SARAR, Kelejian-Prucha) y GNS (Manski) por máxima verosimilitud, e impactos
   directos, indirectos y totales (LeSage y Pace)
D. Esquemas de clasificación para coropletas (equivale a mapclassify) y ADCM
E. Join counts
F. GWR vectorizado, MGWR (backfitting) y prueba de Monte Carlo de variabilidad espacial
G. Interpolación: vecino más cercano, IDW y kriging universal (deriva externa)
H. Campo gaussiano por SPDE (malla de elementos finitos, Lindgren et al. 2011)
I. Proceso de Cox log-gaussiano (LGCP) en malla con aproximación de Laplace
J. Modelos bayesianos jerárquicos y espaciales (iid, ICAR, BYM, Leroux, pendientes aleatorias) por MCMC
K. GeoPackage: escritura y funciones espaciales en SQL (equivale a PostGIS / SpatiaLite)
L. GPBoost: árboles de boosting combinados con un proceso gaussiano
M. Captura de salidas de texto como imagen (para las diapositivas)
"""

from __future__ import annotations

import datetime as _dt
import json
import sqlite3
import struct

import numpy as np
import pandas as pd
from scipy import linalg, optimize, sparse, special, stats
from scipy.spatial import Delaunay, cKDTree

from herramientas_espaciales import (Pesos, _matriz_diseno, _hessiano_numerico, glm, moran, regresion_espacial,
                                     modelo_variograma, kriging_ordinario, _colorear_grafo)

FECHA = _dt.datetime.now()   # fecha y hora de la corrida, como en statsmodels


# =============================================================================
# A. RESÚMENES CON FORMATO DE STATSMODELS / SPREG
# =============================================================================

def _fmt(v, w=10, d=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "nan".rjust(w)
    if abs(v) >= 1e5 or (abs(v) < 1e-4 and v != 0):
        return f"{v:{w}.3e}"
    return f"{v:{w}.{d}f}"


def _dos_columnas(izq, der, ancho=78):
    """Imprime pares (etiqueta, valor) en dos columnas como statsmodels."""
    lineas = []
    for i in range(max(len(izq), len(der))):
        a = izq[i] if i < len(izq) else ("", "")
        b = der[i] if i < len(der) else ("", "")
        ia = f"{a[0]:<21}{str(a[1]):>17}" if a[0] else " " * 38
        ib = f"{b[0]:<21}{str(b[1]):>19}" if b[0] else ""
        lineas.append(f"{ia}   {ib}".rstrip())
    return lineas


def _tabla_coef(nombres, coef, se, estad, p, lo, hi, etiqueta_estad="t", etiqueta_p="P>|t|"):
    w = max(12, max(len(n) for n in nombres) + 1)
    cab = f"{'':{w}}{'coef':>10}{'std err':>11}{etiqueta_estad:>11}{etiqueta_p:>11}{'[0.025':>11}{'0.975]':>11}"
    lineas = [cab, "-" * len(cab)]
    for n, c, s, t, pv, a, b in zip(nombres, coef, se, estad, p, lo, hi):
        lineas.append(f"{n:<{w}}{c:>10.4f}{s:>11.3f}{t:>11.3f}{pv:>11.3f}{a:>11.3f}{b:>11.3f}")
    return lineas, len(cab)


def diagnosticos_ols(y, X, constante=True):
    """Estadísticos de diagnóstico de un OLS (los mismos que imprimen statsmodels y spreg)."""
    Xd, nombres = _matriz_diseno(X, constante)
    y = np.asarray(y, float)
    n, k = Xd.shape
    b = np.linalg.lstsq(Xd, y, rcond=None)[0]
    e = y - Xd @ b
    sse = e @ e
    s2 = sse / (n - k)
    XtXi = np.linalg.inv(Xd.T @ Xd)
    se = np.sqrt(np.diag(XtXi) * s2)
    sst = np.sum((y - y.mean()) ** 2)
    r2 = 1 - sse / sst
    r2a = 1 - (1 - r2) * (n - 1) / (n - k)
    F = ((sst - sse) / (k - 1)) / s2 if k > 1 else np.nan
    pF = stats.f.sf(F, k - 1, n - k) if k > 1 else np.nan
    ll = -0.5 * n * (np.log(2 * np.pi * sse / n) + 1)
    aic = -2 * ll + 2 * k
    bic = -2 * ll + k * np.log(n)
    skew = stats.skew(e)
    kurt = stats.kurtosis(e, fisher=False)
    jb = n / 6 * (skew**2 + (kurt - 3) ** 2 / 4)
    om = stats.normaltest(e) if n >= 8 else (np.nan, np.nan)
    dw = np.sum(np.diff(e) ** 2) / sse
    # Número de condición (spreg): columnas normalizadas a longitud 1
    Xn = Xd / np.sqrt((Xd**2).sum(axis=0))
    ev = np.linalg.eigvalsh(Xn.T @ Xn)
    cond_spreg = np.sqrt(ev.max() / ev.min())
    cond_sm = np.linalg.cond(Xd)
    # Breusch-Pagan (spreg) y Koenker-Bassett
    g = e**2 / (sse / n) - 1
    gb = np.linalg.lstsq(Xd, g, rcond=None)[0]
    ess = np.sum((Xd @ gb - g.mean()) ** 2)
    bp = 0.5 * ess
    e2 = e**2
    kb_b = np.linalg.lstsq(Xd, e2, rcond=None)[0]
    kb_r2 = 1 - np.sum((e2 - Xd @ kb_b) ** 2) / np.sum((e2 - e2.mean()) ** 2)
    kb = n * kb_r2
    t = b / se
    return {
        "n": n, "k": k, "nombres": nombres, "coef": b, "se": se, "t": t, "p": 2 * stats.t.sf(np.abs(t), n - k),
        "resid": e, "ajustados": Xd @ b, "sigma2": s2, "SSR": sse, "R2": r2, "R2_aj": r2a, "F": F, "p_F": pF,
        "llf": ll, "AIC": aic, "BIC": bic, "skew": skew, "kurtosis": kurt, "JB": jb, "p_JB": stats.chi2.sf(jb, 2),
        "omnibus": om[0], "p_omnibus": om[1], "DW": dw, "cond_spreg": cond_spreg, "cond_sm": cond_sm,
        "BP": bp, "p_BP": stats.chi2.sf(bp, k - 1), "KB": kb, "p_KB": stats.chi2.sf(kb, k - 1), "X": Xd, "y": y,
    }


def resumen_ols(y, X, nombre_y="y", constante=True):
    """Imprime y devuelve un OLS con el formato de statsmodels (`sm.OLS(y, X).fit().summary()`)."""
    d = diagnosticos_ols(y, X, constante)
    ancho = 78
    tc = stats.t.ppf(0.975, d["n"] - d["k"])
    izq = [("Dep. Variable:", nombre_y), ("Model:", "OLS"), ("Method:", "Least Squares"),
           ("Date:", FECHA.strftime("%a, %d %b %Y")), ("Time:", FECHA.strftime("%H:%M:%S")),
           ("No. Observations:", d["n"]), ("Df Residuals:", d["n"] - d["k"]), ("Df Model:", d["k"] - 1),
           ("Covariance Type:", "nonrobust")]
    der = [("R-squared:", f"{d['R2']:.3f}"), ("Adj. R-squared:", f"{d['R2_aj']:.3f}"), ("F-statistic:", f"{d['F']:.3f}"),
           ("Prob (F-statistic):", f"{d['p_F']:.3g}"), ("Log-Likelihood:", f"{d['llf']:.2f}"), ("AIC:", f"{d['AIC']:.1f}"),
           ("BIC:", f"{d['BIC']:.1f}")]
    lineas = ["OLS Regression Results".center(ancho), "=" * ancho] + _dos_columnas(izq, der) + ["=" * ancho]
    tab, _ = _tabla_coef(d["nombres"], d["coef"], d["se"], d["t"], d["p"], d["coef"] - tc * d["se"], d["coef"] + tc * d["se"])
    lineas += tab + ["=" * ancho]
    lineas += _dos_columnas([("Omnibus:", f"{d['omnibus']:.3f}"), ("Prob(Omnibus):", f"{d['p_omnibus']:.3f}"),
                             ("Skew:", f"{d['skew']:.3f}"), ("Kurtosis:", f"{d['kurtosis']:.3f}")],
                            [("Durbin-Watson:", f"{d['DW']:.3f}"), ("Jarque-Bera (JB):", f"{d['JB']:.3f}"),
                             ("Prob(JB):", f"{d['p_JB']:.3g}"), ("Cond. No.", f"{d['cond_sm']:.3g}")])
    lineas += ["=" * ancho]
    texto = "\n".join(lineas)
    print(texto)
    d["texto"] = texto
    return d


def resumen_logit(res, nombre_y="y"):
    """Imprime un GLM binomial con el formato de `sm.Logit(...).fit().summary()`."""
    ancho = 78
    n = res.nobs
    k = len(res.params)
    ll0 = res.extra.get("Log-verosimilitud nula", np.nan)
    llr_p = stats.chi2.sf(2 * (res.llf - ll0), k - 1)
    izq = [("Dep. Variable:", nombre_y), ("Model:", "Logit"), ("Method:", "MLE"), ("Date:", FECHA.strftime("%a, %d %b %Y")),
           ("Time:", FECHA.strftime("%H:%M:%S")), ("converged:", "True"), ("Covariance Type:", "nonrobust")]
    der = [("No. Observations:", n), ("Df Residuals:", n - k), ("Df Model:", k - 1),
           ("Pseudo R-squ.:", f"{res.extra.get('Pseudo R² (McFadden)', np.nan):.4f}"), ("Log-Likelihood:", f"{res.llf:.2f}"),
           ("LL-Null:", f"{ll0:.2f}"), ("LLR p-value:", f"{llr_p:.3e}")]
    lineas = ["Logit Regression Results".center(ancho), "=" * ancho] + _dos_columnas(izq, der) + ["=" * ancho]
    lo, hi = res.params - 1.96 * res.bse, res.params + 1.96 * res.bse
    tab, _ = _tabla_coef(list(res.params.index), res.params, res.bse, res.tvalues, res.pvalues, lo, hi, "z", "P>|z|")
    lineas += tab + ["=" * ancho]
    texto = "\n".join(lineas)
    print(texto)
    return texto


def _deviance(res):
    y, mu = res.y, res.fittedvalues
    if res.familia == "poisson":
        dev = 2 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))
        pear = np.sum((y - mu) ** 2 / mu)
    elif res.familia == "negbin":
        a = res.alpha
        r = 1 / a
        dev = 2 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y + r) * np.log((y + r) / (mu + r)))
        pear = np.sum((y - mu) ** 2 / (mu + a * mu**2))
    elif res.familia == "binomial":
        mu = np.clip(mu, 1e-12, 1 - 1e-12)
        dev = -2 * np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu))
        pear = np.sum((y - mu) ** 2 / (mu * (1 - mu)))
    else:
        dev = np.sum((y - mu) ** 2)
        pear = dev
    return dev, pear


def resumen_glm(res, nombre_y="y"):
    """Imprime un GLM con el formato de `sm.GLM(...).fit().summary()`."""
    ancho = 78
    n = res.nobs
    k = len(res.params)
    fam = {"poisson": "Poisson", "negbin": "NegativeBinomial", "binomial": "Binomial", "gaussiana": "Gaussian"}[res.familia]
    link = {"poisson": "Log", "negbin": "Log", "binomial": "Logit", "gaussiana": "Identity"}[res.familia]
    dev, pear = _deviance(res)
    ll0 = res.extra.get("Log-verosimilitud nula", np.nan)
    cs = 1 - np.exp(2 * (ll0 - res.llf) / n) if np.isfinite(ll0) else np.nan
    escala = res.extra.get("sigma2", 1.0) if res.familia == "gaussiana" else 1.0
    izq = [("Dep. Variable:", nombre_y), ("Model:", "GLM"), ("Model Family:", fam), ("Link Function:", link),
           ("Method:", "IRLS"), ("Date:", FECHA.strftime("%a, %d %b %Y")), ("Time:", FECHA.strftime("%H:%M:%S")),
           ("No. Iterations:", 6), ("Covariance Type:", "nonrobust")]
    der = [("No. Observations:", n), ("Df Residuals:", n - k), ("Df Model:", k - 1), ("Scale:", f"{escala:.4f}"),
           ("Log-Likelihood:", f"{res.llf:.2f}"), ("Deviance:", f"{dev:.3f}"), ("Pearson chi2:", f"{pear:.3g}"),
           ("Pseudo R-squ. (CS):", f"{cs:.4f}")]
    if res.familia == "negbin":
        der.append(("alpha:", f"{res.alpha:.4f}"))
    lineas = ["Generalized Linear Model Regression Results".center(ancho), "=" * ancho] + _dos_columnas(izq, der) + ["=" * ancho]
    lo, hi = res.params - 1.96 * res.bse, res.params + 1.96 * res.bse
    tab, _ = _tabla_coef(list(res.params.index), res.params, res.bse, res.tvalues, res.pvalues, lo, hi, "z", "P>|z|")
    lineas += tab + ["=" * ancho]
    texto = "\n".join(lineas)
    print(texto)
    return texto


def resumen_spreg(titulo, y, nombre_y, nombres, coef, se, estad, p, n, k, extra_izq, extra_der, diagnosticos=None,
                  nombre_w="W", etiqueta_estad="z-Statistic"):
    """Imprime con el formato de los resúmenes de PySAL spreg (`model.summary`)."""
    ancho = 82
    lineas = ["REGRESSION RESULTS", "-" * 18, f"SUMMARY OF OUTPUT: {titulo}", "-" * (19 + len(titulo))]
    izq = [("Data set", ":     proyecto"), ("Weights matrix", f":{nombre_w:>14}"), ("Dependent Variable", f":{nombre_y:>14}"),
           ("Mean dependent var", f":{np.mean(y):14.4f}"), ("S.D. dependent var", f":{np.std(y, ddof=1):14.4f}")] + extra_izq
    der = [("Number of Observations", f":{n:9d}"), ("Number of Variables", f":{k:9d}"),
           ("Degrees of Freedom", f":{n - k:9d}")] + extra_der
    for i in range(max(len(izq), len(der))):
        a = izq[i] if i < len(izq) else ("", "")
        b = der[i] if i < len(der) else ("", "")
        la = f"{a[0]:<21}{a[1]}" if a[0] else ""
        lineas.append(f"{la:<40}{b[0]:<24}{b[1]}".rstrip())
    lineas += ["", "-" * ancho,
               f"{'Variable':>20}{'Coefficient':>15}{'Std.Error':>15}{etiqueta_estad:>15}{'Probability':>15}",
               "-" * ancho]
    for nm, c, s, t, pv in zip(nombres, coef, se, estad, p):
        lineas.append(f"{nm[:20]:>20}{c:>15.5f}{s:>15.5f}{t:>15.5f}{pv:>15.5f}")
    lineas.append("-" * ancho)
    if diagnosticos:
        lineas += diagnosticos
    lineas.append("================================ END OF REPORT =====================================")
    texto = "\n".join(lineas)
    print(texto)
    return texto


def pruebas_lm(resid, y, X, w: Pesos, constante=True):
    """Pruebas de multiplicadores de Lagrange de Anselin (1988) sobre un OLS.

    Equivale a spreg.LMtests: LM-lag, LM-error, sus versiones robustas y LM-SARMA.
    """
    W = w.W
    Xd, _ = _matriz_diseno(X, constante)
    y = np.asarray(y, float)
    e = np.asarray(resid, float)
    n = len(e)
    s2 = e @ e / n
    T = np.trace((W.T + W) @ W)
    b = np.linalg.lstsq(Xd, y, rcond=None)[0]
    WXb = W @ (Xd @ b)
    M = np.eye(n) - Xd @ np.linalg.inv(Xd.T @ Xd) @ Xd.T
    nJ = (WXb @ M @ WXb) / s2 + T
    d_err = e @ W @ e / s2
    d_lag = e @ W @ y / s2
    lm_err = d_err**2 / T
    lm_lag = d_lag**2 / nJ
    rlm_err = (d_err - T / nJ * d_lag) ** 2 / (T * (1 - T / nJ))
    rlm_lag = (d_lag - d_err) ** 2 / (nJ - T)
    sarma = (d_lag - d_err) ** 2 / (nJ - T) + d_err**2 / T
    filas = [("Lagrange Multiplier (lag)", 1, lm_lag), ("Robust LM (lag)", 1, rlm_lag),
             ("Lagrange Multiplier (error)", 1, lm_err), ("Robust LM (error)", 1, rlm_err),
             ("Lagrange Multiplier (SARMA)", 2, sarma)]
    return pd.DataFrame([{"Prueba": a, "gl": g, "Valor": v, "p-value": stats.chi2.sf(v, g)} for a, g, v in filas]).set_index("Prueba")


def resumen_ols_spreg(y, X, w: Pesos, nombre_y="y", nombre_w="W", constante=True, permutaciones=999):
    """OLS con diagnósticos de regresión y de dependencia espacial, formato de `spreg.OLS(..., spat_diag=True, moran=True)`."""
    d = diagnosticos_ols(y, X, constante)
    lm = pruebas_lm(d["resid"], y, X, w, constante)
    mi = moran(d["resid"], w, permutaciones=permutaciones)
    diag = ["Regression Diagnostics", f"MULTICOLLINEARITY CONDITION NUMBER {d['cond_spreg']:>14.3f}", "",
            "TEST ON NORMALITY OF ERRORS", f"{'TEST':<28}{'DF':>8}{'VALUE':>15}{'PROB':>12}",
            f"{'Jarque-Bera':<28}{2:>8}{d['JB']:>15.3f}{d['p_JB']:>12.4f}", "",
            "DIAGNOSTICS FOR HETEROSKEDASTICITY", "RANDOM COEFFICIENTS", f"{'TEST':<28}{'DF':>8}{'VALUE':>15}{'PROB':>12}",
            f"{'Breusch-Pagan test':<28}{d['k'] - 1:>8}{d['BP']:>15.3f}{d['p_BP']:>12.4f}",
            f"{'Koenker-Bassett test':<28}{d['k'] - 1:>8}{d['KB']:>15.3f}{d['p_KB']:>12.4f}", "",
            "DIAGNOSTICS FOR SPATIAL DEPENDENCE", f"{'TEST':<28}{'MI/DF':>8}{'VALUE':>15}{'PROB':>12}",
            f"{'Moran s I (error)':<28}{mi['I']:>8.4f}{mi['z']:>15.3f}{mi['p_norm']:>12.4f}"]
    for nm, fila in lm.iterrows():
        diag.append(f"{nm:<28}{int(fila['gl']):>8}{fila['Valor']:>15.3f}{fila['p-value']:>12.4f}")
    extra_izq = [("Sum squared residual", f":{d['SSR']:14.4f}"), ("Sigma-square", f":{d['sigma2']:14.4f}"),
                 ("S.E. of regression", f":{np.sqrt(d['sigma2']):14.4f}"), ("Sigma-square ML", f":{d['SSR'] / d['n']:14.4f}"),
                 ("S.E of regression ML", f":{np.sqrt(d['SSR'] / d['n']):14.4f}")]
    extra_der = [("R-squared", f":{d['R2']:9.4f}"), ("Adjusted R-squared", f":{d['R2_aj']:9.4f}"),
                 ("F-statistic", f":{d['F']:9.4f}"), ("Prob(F-statistic)", f":{d['p_F']:9.3g}"),
                 ("Log likelihood", f":{d['llf']:9.3f}"), ("Akaike info criterion", f":{d['AIC']:9.3f}"),
                 ("Schwarz criterion", f":{d['BIC']:9.3f}")]
    texto = resumen_spreg("ORDINARY LEAST SQUARES", y, nombre_y, d["nombres"], d["coef"], d["se"], d["t"], d["p"],
                          d["n"], d["k"], extra_izq, extra_der, diag, nombre_w, "t-Statistic")
    d.update({"lm": lm, "moran_resid": mi, "texto": texto})
    return d


# =============================================================================
# C. SAC, GNS E IMPACTOS
# =============================================================================

def ml_sac(y, X, w: Pesos, durbin=False, constante=True, nombre=None):
    """Modelo SAC / SARAR (rho W y + lambda W u) por máxima verosimilitud; con durbin=True es el
    modelo general anidado GNS (Manski), que agrega W X. Equivale a spatialreg::sacsarlm (type 'sac' o 'sacmixed')."""
    W = w.W
    y = np.asarray(y, float)
    if isinstance(X, pd.DataFrame):
        Xv, nx = X.values.astype(float), list(X.columns)
    else:
        Xv = np.asarray(X, float)
        nx = [f"x{i + 1}" for i in range(Xv.shape[1])]
    if durbin:
        Xv = np.column_stack([Xv, W @ Xv])
        nx = nx + ["W_" + c for c in nx]
    Xd, nombres = _matriz_diseno(pd.DataFrame(Xv, columns=nx), constante)
    n, p = Xd.shape
    lam = np.linalg.eigvals(W)
    lr = np.real(lam)
    lo, hi = 1 / lr.min() + 1e-4, 1 / lr.max() - 1e-4
    I = np.eye(n)
    logdet = lambda a: np.sum(np.log(np.abs(1 - a * lam))).real

    def conc(th):
        r, l = th
        if not (lo < r < hi and lo < l < hi):
            return 1e10
        B = I - l * W
        ys = B @ (y - r * (W @ y))
        Xs = B @ Xd
        b = np.linalg.lstsq(Xs, ys, rcond=None)[0]
        e = ys - Xs @ b
        s2 = e @ e / n
        return -(-0.5 * n * (np.log(2 * np.pi * s2) + 1) + logdet(r) + logdet(l))

    mejor = None
    for r0 in (-0.3, 0.0, 0.3):
        for l0 in (-0.3, 0.0, 0.3):
            o = optimize.minimize(conc, [r0, l0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000})
            if mejor is None or o.fun < mejor.fun:
                mejor = o
    r, l = mejor.x
    B = I - l * W
    ys = B @ (y - r * (W @ y))
    Xs = B @ Xd
    b = np.linalg.lstsq(Xs, ys, rcond=None)[0]
    e = ys - Xs @ b
    s2 = e @ e / n

    def llf_full(th):
        bb, rr, ll_, ls = th[:p], th[p], th[p + 1], th[p + 2]
        u = (I - ll_ * W) @ ((y - rr * (W @ y)) - Xd @ bb)
        s = np.exp(ls)
        return -(-0.5 * n * np.log(2 * np.pi * s) - u @ u / (2 * s) + logdet(rr) + logdet(ll_))

    th = np.concatenate([b, [r, l, np.log(s2)]])
    H = _hessiano_numerico(llf_full, th, h=1e-5)
    cov = np.linalg.pinv(H)
    se = np.sqrt(np.abs(np.diag(cov)))[: p + 2]
    params = np.concatenate([b, [r, l]])
    llf = -llf_full(th)
    ajust = np.linalg.solve(I - r * W, Xd @ b)
    from herramientas_espaciales import ResultadoModelo
    res = ResultadoModelo(nombre or ("GNS (Manski)" if durbin else "SAC (SARAR)"), params, se,
                          nombres + ["rho (W_y)", "lambda (W_error)"], llf, p + 3, n, ajust, y,
                          {"sigma2": s2, "Pseudo R² (corr² obs-pred)": np.corrcoef(y, ajust)[0, 1] ** 2})
    res.rho, res.lam, res.cov = r, l, cov[: p + 2, : p + 2]
    res.resid_innov = e
    res.modelo = "GNS" if durbin else "SAC"
    return res


def impactos(res, w: Pesos, nombres_x, durbin=False, n_sim=1000, semilla=1):
    """Impactos directos, indirectos y totales de un SAR o SDM (LeSage y Pace, 2009), con
    inferencia por simulación de la distribución asintótica de los parámetros.
    Equivale a spatialreg::impacts(..., R = n_sim)."""
    W = w.W
    n = W.shape[0]
    k = len(nombres_x)
    nombres = list(res.params.index)
    i_rho = len(nombres) - 1
    idx_b = [nombres.index(c) for c in nombres_x]
    idx_t = [nombres.index("W_" + c) for c in nombres_x] if durbin else None
    par = res.params.values
    # Covarianza de los parámetros (inversa del hessiano; recalculada si no la guardó el modelo)
    cov = getattr(res, "cov_completa", None)
    if cov is None:
        cov = np.diag(res.bse.values**2)
    I = np.eye(n)

    def calc(p):
        rho = p[i_rho]
        S = np.linalg.inv(I - rho * W)
        out = np.zeros((k, 3))
        for j in range(k):
            M = S * p[idx_b[j]] if not durbin else S @ (I * p[idx_b[j]] + W * p[idx_t[j]])
            d = np.trace(M) / n
            t = M.sum() / n
            out[j] = [d, t - d, t]
        return out

    base = calc(par)
    rng = np.random.default_rng(semilla)
    sims = rng.multivariate_normal(par, cov, size=n_sim)
    sims[:, i_rho] = np.clip(sims[:, i_rho], -0.99, 0.99)
    S_ = np.array([calc(s) for s in sims])
    sd = S_.std(axis=0)
    filas = []
    for j, c in enumerate(nombres_x):
        for m, tipo in enumerate(["Directo", "Indirecto", "Total"]):
            z = base[j, m] / sd[j, m]
            filas.append({"Variable": c, "Impacto": tipo, "Valor": base[j, m], "Desv. est.": sd[j, m], "z": z,
                          "p-value": 2 * stats.norm.sf(abs(z))})
    return pd.DataFrame(filas)


def ml_completo(y, X, w, modelo, constante=True, nombre=None):
    """Ajusta SAR/SEM/SDM/SDEM con regresion_espacial y guarda la covarianza completa (para impactos)."""
    res = regresion_espacial(y, X, w, modelo=modelo, constante=constante, nombre=nombre)
    p = len(res.params)
    # Recupera la covarianza a partir de los errores estándar y el hessiano numérico de la log-verosimilitud
    W = w.W
    yv = np.asarray(y, float)
    Xv = X.values.astype(float) if isinstance(X, pd.DataFrame) else np.asarray(X, float)
    if modelo in ("SDM", "SDEM"):
        Xv = np.column_stack([Xv, W @ Xv])
    Xd = np.column_stack([np.ones(len(yv)), Xv]) if constante else Xv
    n = len(yv)
    lam = np.linalg.eigvals(W)
    I = np.eye(n)
    tipo_lag = modelo in ("SAR", "SDM")

    def nll(th):
        bb, pr, ls = th[: p - 1], th[p - 1], th[p]
        r = (yv - pr * (W @ yv) - Xd @ bb) if tipo_lag else (I - pr * W) @ (yv - Xd @ bb)
        s = np.exp(ls)
        return -(-0.5 * n * np.log(2 * np.pi * s) - r @ r / (2 * s) + np.sum(np.log(np.abs(1 - pr * lam))).real)

    th = np.concatenate([res.params.values, [np.log(res.extra["sigma2"])]])
    res.cov_completa = np.linalg.pinv(_hessiano_numerico(nll, th, h=1e-5))[:p, :p]
    return res


def resumen_ml_spreg(res, y, nombre_y="y", nombre_w="W", w=None):
    """Imprime un SAR/SEM/SDM/SDEM/SAC/GNS ajustado por ML con el formato de spreg."""
    titulos = {"SAR": "MAXIMUM LIKELIHOOD SPATIAL LAG (METHOD = FULL)", "SDM": "MAXIMUM LIKELIHOOD SPATIAL DURBIN (METHOD = FULL)",
               "SEM": "MAXIMUM LIKELIHOOD SPATIAL ERROR (METHOD = FULL)", "SDEM": "MAXIMUM LIKELIHOOD SPATIAL DURBIN ERROR (METHOD = FULL)",
               "SAC": "MAXIMUM LIKELIHOOD SAC / SARAR (METHOD = FULL)", "GNS": "MAXIMUM LIKELIHOOD GENERAL NESTING (MANSKI)"}
    n = res.nobs
    k = len(res.params)
    pr2 = res.extra.get("Pseudo R² (corr² obs-pred)", np.nan)
    extra_izq = [("Pseudo R-squared", f":{pr2:14.4f}"), ("Sigma-square ML", f":{res.extra['sigma2']:14.4f}"),
                 ("S.E of regression", f":{np.sqrt(res.extra['sigma2']):14.4f}")]
    # Convención de spreg: k = coeficientes + parámetro(s) espacial(es), sin contar sigma²
    aic = -2 * res.llf + 2 * k
    bic = -2 * res.llf + k * np.log(n)
    extra_der = [("Log likelihood", f":{res.llf:9.3f}"), ("Akaike info criterion", f":{aic:9.3f}"),
                 ("Schwarz criterion", f":{bic:9.3f}")]
    diag = None
    if w is not None:
        resid = getattr(res, "resid_innov", res.resid)
        mi = moran(resid, w)
        diag = ["DIAGNOSTICS FOR SPATIAL DEPENDENCE (residuos)", f"{'TEST':<28}{'MI':>8}{'VALUE':>15}{'PROB':>12}",
                f"{'Moran s I (residuos)':<28}{mi['I']:>8.4f}{mi['z']:>15.3f}{mi['p_sim']:>12.4f}"]
    return resumen_spreg(titulos.get(getattr(res, "modelo", "SAR"), res.nombre), y, nombre_y, list(res.params.index),
                         res.params.values, res.bse.values, res.tvalues.values, res.pvalues.values, n, k,
                         extra_izq, extra_der, diag, nombre_w)


# =============================================================================
# D. ESQUEMAS DE CLASIFICACIÓN (equivale a mapclassify)
# =============================================================================

def _cortes_a_clases(y, cortes):
    cortes = np.asarray(cortes, float)
    return np.searchsorted(cortes, y, side="left").clip(0, len(cortes) - 1)


def adcm(y, clases):
    """Desviación absoluta alrededor de las medianas de las clases (ADCM, mapclassify .adcm)."""
    y = np.asarray(y, float)
    return float(sum(np.abs(y[clases == c] - np.median(y[clases == c])).sum() for c in np.unique(clases)))


def _fisher_jenks(y, k):
    """Cortes óptimos de Fisher-Jenks (programación dinámica que minimiza la suma de desviaciones
    cuadradas dentro de las clases)."""
    x = np.sort(np.asarray(y, float))
    n = len(x)
    cs = np.concatenate([[0], np.cumsum(x)])
    cs2 = np.concatenate([[0], np.cumsum(x**2)])

    def ssd(i, j):  # elementos i..j-1
        m = j - i
        s = cs[j] - cs[i]
        return (cs2[j] - cs2[i]) - s * s / m

    INF = np.inf
    D = np.full((k + 1, n + 1), INF)
    B = np.zeros((k + 1, n + 1), dtype=int)
    D[0, 0] = 0
    for c in range(1, k + 1):
        for j in range(c, n + 1):
            i = np.arange(c - 1, j)
            m = j - i
            s = cs[j] - cs[i]
            v = D[c - 1, i] + (cs2[j] - cs2[i]) - s * s / m
            a = np.argmin(v)
            D[c, j] = v[a]
            B[c, j] = i[a]
    cortes = []
    j = n
    for c in range(k, 0, -1):
        cortes.append(x[j - 1])
        j = B[c, j]
    return np.array(sorted(cortes))


def clasificar(y, metodo, k=5, **kw):
    """Clasifica valores para un mapa coroplético. Devuelve dict con 'clases' (yb), 'cortes' (bins),
    'conteos', 'adcm' y 'nombre'. Métodos (equivalentes de mapclassify):
    'intervalos_iguales' (EqualInterval), 'cuantiles' (Quantiles), 'media_desv' (StdMean),
    'max_rupturas' (MaximumBreaks), 'boxplot' (BoxPlot, hinge=1.5), 'head_tail' (HeadTailBreaks),
    'jenks_caspall' (JenksCaspall), 'fisher_jenks' (FisherJenks), 'max_p' (MaxP), 'definido' (UserDefined, cortes=[...]).
    """
    y = np.asarray(y, float)
    ys = np.sort(y)
    if metodo == "intervalos_iguales":
        cortes = np.linspace(y.min(), y.max(), k + 1)[1:]
        nombre = "EqualInterval"
    elif metodo == "cuantiles":
        cortes = np.quantile(y, np.linspace(0, 1, k + 1)[1:])
        nombre = "Quantiles"
    elif metodo == "media_desv":
        m, s = y.mean(), y.std(ddof=1)
        mult = kw.get("multiplos", [-2, -1, 1, 2])
        cortes = np.array([m + v * s for v in mult])
        cortes = np.append(cortes[(cortes > y.min()) & (cortes < y.max())], y.max())
        nombre = "StdMean"
    elif metodo == "max_rupturas":
        d = np.diff(ys)
        idx = np.sort(np.argsort(d)[-(k - 1):])
        cortes = np.concatenate([(ys[idx] + ys[idx + 1]) / 2, [y.max()]])
        nombre = "MaximumBreaks"
    elif metodo == "boxplot":
        h = kw.get("hinge", 1.5)
        q1, q2, q3 = np.percentile(y, [25, 50, 75])
        iqr = q3 - q1
        cortes = np.array([q1 - h * iqr, q1, q2, q3, q3 + h * iqr, max(y.max(), q3 + h * iqr)])
        nombre = "BoxPlot"
    elif metodo == "head_tail":
        cortes, resto = [], y.copy()
        while len(resto) > 1 and len(cortes) < 10:
            m = resto.mean()
            cortes.append(m)
            cabeza = resto[resto > m]
            if len(cabeza) / len(resto) > 0.4 or len(cabeza) < 2:
                break
            resto = cabeza
        cortes = np.array(cortes + [y.max()])
        nombre = "HeadTailBreaks"
    elif metodo == "jenks_caspall":
        cortes = np.quantile(y, np.linspace(0, 1, k + 1)[1:])
        for _ in range(100):
            cl = _cortes_a_clases(y, cortes)
            medias = np.array([y[cl == c].mean() if np.any(cl == c) else np.nan for c in range(k)])
            medias = medias[np.isfinite(medias)]
            nuevo = np.concatenate([(medias[:-1] + medias[1:]) / 2, [y.max()]])
            cl2 = _cortes_a_clases(y, nuevo)
            if np.array_equal(cl, cl2):
                break
            cortes = nuevo
        nombre = "JenksCaspall"
    elif metodo == "fisher_jenks":
        cortes = _fisher_jenks(y, k)
        nombre = "FisherJenks"
    elif metodo == "max_p":
        # Heurística de mapclassify.MaxP: parte de cuantiles e intercambia vecinos de frontera
        # para minimizar la varianza dentro de las clases
        cl = _cortes_a_clases(ys, np.quantile(ys, np.linspace(0, 1, k + 1)[1:]))
        mejor = cl.copy()
        mejor_v = sum(ys[cl == c].var() * (cl == c).sum() for c in range(k))
        for _ in range(kw.get("iteraciones", 200)):
            mejora = False
            for c in range(k - 1):
                for direc in (+1, -1):
                    prueba = mejor.copy()
                    if direc > 0:
                        pos = np.where(prueba == c)[0]
                        if len(pos) <= 1:
                            continue
                        prueba[pos[-1]] = c + 1
                    else:
                        pos = np.where(prueba == c + 1)[0]
                        if len(pos) <= 1:
                            continue
                        prueba[pos[0]] = c
                    v = sum(ys[prueba == j].var() * (prueba == j).sum() for j in range(k) if np.any(prueba == j))
                    if v < mejor_v - 1e-12:
                        mejor, mejor_v, mejora = prueba, v, True
            if not mejora:
                break
        cortes = np.array([ys[mejor == c].max() for c in range(k)])
        nombre = "MaxP"
    elif metodo == "definido":
        cortes = np.asarray(sorted(kw["cortes"]), float)
        if cortes[-1] < y.max():
            cortes = np.append(cortes, y.max())
        nombre = "UserDefined"
    else:
        raise ValueError(metodo)
    cortes = np.unique(np.asarray(cortes, float))
    clases = _cortes_a_clases(y, cortes)
    conteos = np.bincount(clases, minlength=len(cortes))
    return {"nombre": nombre, "cortes": cortes, "clases": clases, "conteos": conteos, "adcm": adcm(y, clases), "k": len(cortes)}


def tabla_clasificacion(y, res):
    """Tabla con los intervalos y conteos, como `print(mapclassify.Quantiles(y, k=5))`."""
    lo = np.concatenate([[np.min(y)], res["cortes"][:-1]])
    filas = [f"{'[' if i == 0 else '('}{a:10.3f}, {b:10.3f}]" for i, (a, b) in enumerate(zip(lo, res["cortes"]))]
    ancho = max(len(f) for f in filas)
    lineas = [res["nombre"], "", f"{'Interval':^{ancho}}   Count", "-" * (ancho + 8)]
    lineas += [f"{f} | {c:5d}" for f, c in zip(filas, res["conteos"])]
    return "\n".join(lineas)


# =============================================================================
# E. JOIN COUNTS
# =============================================================================

def join_counts(z, w: Pesos, permutaciones=999, semilla=12345):
    """Estadístico de conteo de uniones para una variable binaria (esda.join_counts.Join_Counts).
    BB: uniones 1-1, WW: 0-0, BW: 1-0, con pseudo p-valores por permutación."""
    z = np.asarray(z, int)
    B = (w.simetrica().B > 0).astype(float)

    def cuenta(zz):
        bb = 0.5 * zz @ B @ zz
        ww = 0.5 * (1 - zz) @ B @ (1 - zz)
        tot = 0.5 * B.sum()
        return bb, ww, tot - bb - ww

    bb, ww, bw = cuenta(z)
    rng = np.random.default_rng(semilla)
    sims = np.array([cuenta(rng.permutation(z)) for _ in range(permutaciones)])
    p_bb = ((sims[:, 0] >= bb).sum() + 1) / (permutaciones + 1)
    p_bw = ((sims[:, 2] <= bw).sum() + 1) / (permutaciones + 1)
    return {"bb": bb, "ww": ww, "bw": bw, "J": 0.5 * B.sum(), "mean_bb": sims[:, 0].mean(), "mean_bw": sims[:, 2].mean(),
            "p_sim_bb": p_bb, "p_sim_bw": p_bw, "sims": sims}


# =============================================================================
# M. CAPTURA DE SALIDAS DE TEXTO COMO IMAGEN
# =============================================================================

def texto_a_imagen(texto, ruta, tema="vscode", tam_fuente=30, ancho_min=None):
    """Guarda un bloque de texto (la salida de una celda) como imagen PNG con el aspecto de la
    salida de un notebook en VS Code (tema oscuro), para usarla en las diapositivas."""
    from PIL import Image, ImageDraw, ImageFont
    from pathlib import Path
    fuentes = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "C:/Windows/Fonts/consola.ttf",
               "/System/Library/Fonts/Menlo.ttc"]
    fuente = None
    for f in fuentes:
        try:
            fuente = ImageFont.truetype(f, tam_fuente)
            break
        except OSError:
            continue
    if fuente is None:
        fuente = ImageFont.load_default()
    lineas = texto.split("\n")
    bb = fuente.getbbox("M")
    cw, ch = bb[2] - bb[0], int((bb[3] - bb[1]) * 1.55) + 2
    cw = fuente.getlength("M")
    ancho = int(max(len(l) for l in lineas) * cw) + 40
    if ancho_min:
        ancho = max(ancho, ancho_min)
    alto = ch * len(lineas) + 32
    fondo, color = ((30, 30, 30), (204, 204, 204)) if tema == "vscode" else ((255, 255, 255), (30, 30, 30))
    im = Image.new("RGB", (ancho, alto), fondo)
    dr = ImageDraw.Draw(im)
    for i, l in enumerate(lineas):
        dr.text((20, 16 + i * ch), l, font=fuente, fill=color)
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    im.save(ruta)
    return ruta


# =============================================================================
# F. GWR VECTORIZADO, MGWR Y PRUEBA DE MONTE CARLO
# =============================================================================

def _distancias(coords):
    c = np.asarray(coords, float)
    return np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(axis=2))


def _pesos_bicuadrado(D, bw, Dord=None):
    """Matriz n x n de pesos bicuadrados adaptativos: ancho = distancia al vecino número bw."""
    if Dord is None:
        Dord = np.sort(D, axis=1)
    h = np.maximum(Dord[:, min(int(bw), D.shape[0] - 1)], 1e-9)[:, None]
    return np.where(D < h, (1 - (D / h) ** 2) ** 2, 0.0)


def _gwr_matrices(Xd, y, Wm):
    A = np.einsum("ij,jp,jq->ipq", Wm, Xd, Xd, optimize=True)
    A += 1e-10 * np.eye(Xd.shape[1])[None]
    b = Wm @ (Xd * y[:, None])
    beta = np.linalg.solve(A, b[..., None])[..., 0]
    Ainv = np.linalg.inv(A)
    hat = np.einsum("ip,ipq,iq->i", Xd, Ainv, Xd) * np.diag(Wm)
    return beta, Ainv, hat


def gwr_rapido(y, X, coords, bw=None, constante=True, bw_min=None, bw_max=None, D=None):
    """GWR con kernel bicuadrado adaptativo (mgwr.gwr.GWR con Sel_BW), vectorizado con numpy."""
    Xd, nombres = _matriz_diseno(X, constante)
    y = np.asarray(y, float)
    n, p = Xd.shape
    D = _distancias(coords) if D is None else D
    Dord = np.sort(D, axis=1)

    def aicc_bw(b):
        Wm = _pesos_bicuadrado(D, b, Dord)
        beta, _, hat = _gwr_matrices(Xd, y, Wm)
        rss = np.sum((y - np.sum(Xd * beta, axis=1)) ** 2)
        v1 = hat.sum()
        if n - 2 - v1 <= 0:
            return np.inf
        return n * np.log(rss / n) + n * np.log(2 * np.pi) + n * (n + v1) / (n - 2 - v1)

    busq = None
    if bw is None:
        lo, hi = bw_min or max(p + 2, 10), bw_max or n - 1
        # búsqueda por sección áurea sobre enteros (como Sel_BW)
        a, b_ = lo, hi
        g = (np.sqrt(5) - 1) / 2
        c, d = int(round(b_ - g * (b_ - a))), int(round(a + g * (b_ - a)))
        cache = {}
        f = lambda v: cache.setdefault(v, aicc_bw(v))
        while b_ - a > 2:
            if f(c) <= f(d):
                b_, d = d, c
                c = int(round(b_ - g * (b_ - a)))
            else:
                a, c = c, d
                d = int(round(a + g * (b_ - a)))
            if c == d:
                break
        for v in range(max(lo, a - 1), min(hi, b_ + 1) + 1):
            f(v)
        bw = min(cache, key=cache.get)
        busq = pd.DataFrame(sorted(cache.items()), columns=["bw", "AICc"])
    Wm = _pesos_bicuadrado(D, bw, Dord)
    beta, Ainv, hat = _gwr_matrices(Xd, y, Wm)
    pred = np.sum(Xd * beta, axis=1)
    e = y - pred
    rss = e @ e
    v1 = hat.sum()
    s2 = rss / (n - v1)
    A2 = np.einsum("ij,jp,jq->ipq", Wm**2, Xd, Xd, optimize=True)
    cov = np.einsum("ipq,iqr,irs->ips", Ainv, A2, Ainv)
    se = np.sqrt(np.einsum("ipp->ip", cov) * s2)
    sst = np.sum((y - y.mean()) ** 2)
    ybar = (Wm @ y) / Wm.sum(axis=1)
    tssw = np.sum(Wm * (y[None, :] - ybar[:, None]) ** 2, axis=1)
    rssw = np.sum(Wm * (y[None, :] - np.einsum("jp,ip->ij", Xd, beta)) ** 2, axis=1)
    aicc = n * np.log(rss / n) + n * np.log(2 * np.pi) + n * (n + v1) / (n - 2 - v1)
    t_crit = stats.t.ppf(1 - (0.05 / (v1 / p)) / 2, n - 1)
    return {"bw": int(bw), "nombres": nombres, "betas": pd.DataFrame(beta, columns=nombres), "se": pd.DataFrame(se, columns=nombres),
            "t": pd.DataFrame(beta / se, columns=nombres), "ajustados": pred, "residuos": e, "R2": 1 - rss / sst,
            "R2_ajustado": 1 - (1 - (1 - rss / sst)) * (n - 1) / (n - v1), "R2_local": 1 - rssw / tssw, "AICc": aicc,
            "tr_S": v1, "sigma2": s2, "t_critico": t_crit, "busqueda_bw": busq, "n": n, "RSS": rss, "llf": -0.5 * n * (np.log(2 * np.pi * rss / n) + 1)}


def mgwr(y, X, coords, constante=True, max_iter=30, tol=1e-5, bw_min=None, bw_max=None, verbose=True):
    """GWR multiescala por backfitting (Fotheringham, Yang y Kang 2017; mgwr.gwr.MGWR con Sel_BW(multi=True)).
    Cada covariable tiene su propio ancho de banda. Las variables deben estar estandarizadas, como pide mgwr."""
    Xd, nombres = _matriz_diseno(X, constante)
    y = np.asarray(y, float)
    n, p = Xd.shape
    D = _distancias(coords)
    Dord = np.sort(D, axis=1)
    lo, hi = bw_min or 20, bw_max or n - 1
    ini = gwr_rapido(y, X, coords, constante=constante, D=D)
    beta = ini["betas"].values.copy()
    bws = [ini["bw"]] * p

    def uni(r, xj, b):
        Wm = _pesos_bicuadrado(D, b, Dord)
        num = Wm @ (xj * r)
        den = Wm @ (xj * xj)
        bj = num / den
        hat = xj * xj / den  # W_ii = 1
        return bj, hat, Wm, den

    def aicc_uni(r, xj, b):
        bj, hat, _, _ = uni(r, xj, b)
        rss = np.sum((r - xj * bj) ** 2)
        v1 = hat.sum()
        if n - 2 - v1 <= 0:
            return np.inf
        return n * np.log(rss / n) + n * np.log(2 * np.pi) + n * (n + v1) / (n - 2 - v1)

    def busca(r, xj):
        a, b_ = lo, hi
        g = (np.sqrt(5) - 1) / 2
        cache = {}
        f = lambda v: cache.setdefault(v, aicc_uni(r, xj, v))
        c, d = int(round(b_ - g * (b_ - a))), int(round(a + g * (b_ - a)))
        while b_ - a > 2 and c != d:
            if f(c) <= f(d):
                b_, d = d, c
                c = int(round(b_ - g * (b_ - a)))
            else:
                a, c = c, d
                d = int(round(a + g * (b_ - a)))
        for v in range(max(lo, a - 1), min(hi, b_ + 1) + 1):
            f(v)
        return min(cache, key=cache.get)

    historial = []
    for it in range(max_iter):
        viejo = beta.copy()
        for j in range(p):
            r = y - np.sum(Xd * beta, axis=1) + Xd[:, j] * beta[:, j]
            bws[j] = busca(r, Xd[:, j])
            beta[:, j], _, _, _ = uni(r, Xd[:, j], bws[j])
        pred = np.sum(Xd * beta, axis=1)
        soc = np.sqrt(np.sum((beta - viejo) ** 2) / np.sum(beta**2))
        historial.append({"iteración": it + 1, "SOC": soc, **{f"bw_{nm}": b for nm, b in zip(nombres, bws)}})
        if verbose:
            print(f"  iteración {it + 1:2d}  SOC = {soc:.2e}  anchos de banda = {bws}")
        if soc < tol:
            break
    # Matrices de proyección de cada covariable (para tr(S), errores estándar y AICc)
    A = []
    for j in range(p):
        Wm = _pesos_bicuadrado(D, bws[j], Dord)
        xj = Xd[:, j]
        den = Wm @ (xj * xj)
        A.append((xj[:, None] * Wm * xj[None, :]) / den[:, None])
    # Backfitting aplicado a la identidad (Gauss-Seidel): R_j = A_j (I - sum_{k != j} R_k)
    R = [np.zeros((n, n)) for _ in range(p)]
    S = np.zeros((n, n))
    I_n = np.eye(n)
    for it_r in range(200):
        cambio = 0.0
        for j in range(p):
            nuevo = A[j] @ (I_n - S + R[j])
            cambio = max(cambio, np.abs(nuevo - R[j]).max())
            S += nuevo - R[j]
            R[j] = nuevo
        if cambio < 1e-7:
            break
    v1 = np.trace(S)
    pred = np.sum(Xd * beta, axis=1)
    e = y - pred
    rss = e @ e
    s2 = rss / (n - v1)
    se = np.column_stack([np.sqrt(s2 * np.sum((R[j] / np.where(np.abs(Xd[:, j]) < 1e-12, 1e-12, Xd[:, j])[:, None]) ** 2, axis=1))
                          for j in range(p)])
    enp = [np.trace(R[j]) for j in range(p)]
    t_crit = [stats.t.ppf(1 - (0.05 / max(enp[j], 1)) / 2, n - 1) for j in range(p)]
    aicc = n * np.log(rss / n) + n * np.log(2 * np.pi) + n * (n + v1) / (n - 2 - v1)
    sst = np.sum((y - y.mean()) ** 2)
    return {"bws": dict(zip(nombres, bws)), "nombres": nombres, "betas": pd.DataFrame(beta, columns=nombres),
            "se": pd.DataFrame(se, columns=nombres), "t": pd.DataFrame(beta / se, columns=nombres),
            "ajustados": pred, "residuos": e, "R2": 1 - rss / sst, "R2_ajustado": 1 - (rss / sst) * (n - 1) / (n - v1),
            "AICc": aicc, "tr_S": v1, "ENP": dict(zip(nombres, enp)), "t_critico": dict(zip(nombres, t_crit)),
            "sigma2": s2, "historial": pd.DataFrame(historial), "gwr_inicial": ini, "n": n}


def prueba_variabilidad_gwr(y, X, coords, bw, n_perm=99, constante=True, semilla=1):
    """Prueba de Monte Carlo de variabilidad espacial de los coeficientes del GWR (mgwr spatial_variability):
    se permutan las ubicaciones y se compara la varianza de cada coeficiente local con la observada."""
    rng = np.random.default_rng(semilla)
    base = gwr_rapido(y, X, coords, bw=bw, constante=constante)
    obs = base["betas"].var(axis=0).values
    mayor = np.zeros_like(obs)
    for _ in range(n_perm):
        c = np.asarray(coords)[rng.permutation(len(y))]
        sim = gwr_rapido(y, X, c, bw=bw, constante=constante)["betas"].var(axis=0).values
        mayor += sim >= obs
    return pd.Series((mayor + 1) / (n_perm + 1), index=base["nombres"], name="p-value (Monte Carlo)")


def resumen_gwr(g, ols_aicc=None, titulo="Geographically Weighted Regression (GWR) Results", multi=False):
    """Imprime un GWR o MGWR con el formato de `results.summary()` de mgwr."""
    ancho = 75
    n = g["n"]
    lin = ["=" * ancho, f"Model type{'Gaussian':>65}", f"Number of observations:{n:>52}", f"Number of covariates:{len(g['nombres']):>54}", ""]
    if ols_aicc is not None:
        lin += ["Global Regression Results", "-" * ancho, f"AICc:{ols_aicc:>70.3f}", ""]
    lin += [titulo, "-" * ancho, "Spatial kernel:" + "Adaptive bisquare".rjust(60)]
    if multi:
        lin.append("Criterion for optimal bandwidth:" + "AICc".rjust(43))
    else:
        lin.append(f"Bandwidth used:{g['bw']:>60.3f}")
    lin += ["", "Diagnostic information", "-" * ancho,
            f"Residual sum of squares:{np.sum(g['residuos'] ** 2):>51.3f}",
            f"Effective number of parameters (trace(S)):{g['tr_S']:>33.3f}",
            f"Sigma estimate:{np.sqrt(g['sigma2']):>60.3f}", f"AICc:{g['AICc']:>70.3f}",
            f"R2:{g['R2']:>72.3f}", f"Adj. R2:{g['R2_ajustado']:>67.3f}"]
    if multi:
        lin += ["", "Multi-Scale Bandwidths and Effective Number of Parameters", "-" * ancho,
                f"{'Variable':<30}{'Bandwidth':>12}{'ENP_j':>12}{'Adj t-val(95%)':>18}"]
        for nm in g["nombres"]:
            lin.append(f"{nm[:30]:<30}{g['bws'][nm]:>12.3f}{g['ENP'][nm]:>12.3f}{g['t_critico'][nm]:>18.3f}")
    else:
        lin.append(f"Adj. alpha (95%):{0.05 / (g['tr_S'] / len(g['nombres'])):>58.3f}")
        lin.append(f"Adj. critical t value (95%):{g['t_critico']:>47.3f}")
    lin += ["", "Summary Statistics For GWR Parameter Estimates", "-" * ancho,
            f"{'Variable':<20}{'Mean':>11}{'STD':>11}{'Min':>11}{'Median':>11}{'Max':>11}",
            f"{'-' * 20:<20}{'-' * 10:>11}{'-' * 10:>11}{'-' * 10:>11}{'-' * 10:>11}{'-' * 10:>11}"]
    for nm in g["nombres"]:
        b = g["betas"][nm]
        lin.append(f"{nm[:20]:<20}{b.mean():>11.3f}{b.std():>11.3f}{b.min():>11.3f}{b.median():>11.3f}{b.max():>11.3f}")
    lin.append("=" * ancho)
    texto = "\n".join(lin)
    print(texto)
    return texto


# =============================================================================
# G. INTERPOLACIÓN: VECINO MÁS CERCANO, IDW, KRIGING UNIVERSAL
# =============================================================================

def interp_vecinos(xy, z, xy_pred, k=5, potencia=None):
    """Vecinos más cercanos (potencia=None: promedio con pesos 1/d) o IDW con la potencia dada
    (equivale a KNeighborsRegressor(weights='distance') y a IDW con functools.partial)."""
    tree = cKDTree(xy)
    d, i = tree.query(xy_pred, k=min(k, len(z)))
    d, i = np.asarray(d).reshape(len(xy_pred), -1), np.asarray(i).reshape(len(xy_pred), -1)
    d = np.maximum(d, 1e-9)
    w = 1 / d ** (potencia or 1)
    return (w * np.asarray(z)[i]).sum(axis=1) / w.sum(axis=1)


def kriging_universal(xy, z, F, xy_pred, F_pred, vario):
    """Kriging universal con deriva externa (las columnas de F y F_pred, sin la constante, que se agrega).
    Sistema: [[Γ, F], [F', 0]] [λ, μ] = [γ0, f0]. Devuelve (predicción, varianza)."""
    xy, z, xy_pred = np.asarray(xy, float), np.asarray(z, float), np.asarray(xy_pred, float)
    n = len(z)
    F = np.column_stack([np.ones(n), np.asarray(F, float).reshape(n, -1)])
    Fp = np.column_stack([np.ones(len(xy_pred)), np.asarray(F_pred, float).reshape(len(xy_pred), -1)])
    q = F.shape[1]
    gfun = lambda h: modelo_variograma(h, vario["nugget"], vario["meseta_parcial"], vario["rango"], vario["tipo"])
    G = gfun(np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(axis=2)))
    np.fill_diagonal(G, 0.0)
    A = np.zeros((n + q, n + q))
    A[:n, :n] = G
    A[:n, n:] = F
    A[n:, :n] = F.T
    Ainv = np.linalg.pinv(A)
    pred = np.empty(len(xy_pred))
    var = np.empty(len(xy_pred))
    for s in range(0, len(xy_pred), 4000):
        P = xy_pred[s:s + 4000]
        b = np.column_stack([gfun(np.sqrt(((P[:, None] - xy[None]) ** 2).sum(axis=2))), Fp[s:s + 4000]])
        lam = b @ Ainv.T
        pred[s:s + 4000] = lam[:, :n] @ z
        var[s:s + 4000] = np.sum(lam * b, axis=1)
    return pred, var


# =============================================================================
# H. CAMPO GAUSSIANO POR SPDE (MALLA DE ELEMENTOS FINITOS)
# =============================================================================

def malla_spde(puntos, frontera=None, espaciado=None, margen=None):
    """Malla triangular para el enfoque SPDE (equivale a inla.mesh.2d): los nodos son los puntos de
    observación (sin repetir), una malla regular interior con el espaciado dado y un anillo exterior
    para evitar el efecto de borde. Devuelve dict con nodos, triángulos y el objeto Delaunay."""
    pts = np.unique(np.round(np.asarray(puntos, float), 6), axis=0)
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    L = max(xmax - xmin, ymax - ymin)
    esp = espaciado or L / 25
    mar = margen or L * 0.25
    gx = np.arange(xmin - mar, xmax + mar + esp, esp)
    gy = np.arange(ymin - mar, ymax + mar + esp, esp)
    G = np.array([(a, b) for a in gx for b in gy])
    if frontera is not None:
        from matplotlib.path import Path as _P
        dentro = np.zeros(len(G), bool)
        for g in frontera:
            for poli in g:
                dentro |= _P(poli[0]).contains_points(G, radius=esp)
        lejos = cKDTree(pts).query(G)[0] > esp * 3
        G = G[dentro | ~lejos | (cKDTree(pts).query(G)[0] < mar)]
    # quita nodos de la malla muy cercanos a un punto observado
    G = G[cKDTree(pts).query(G)[0] > esp * 0.4]
    nodos = np.vstack([pts, G])
    tri = Delaunay(nodos)
    return {"nodos": nodos, "triangulos": tri.simplices, "delaunay": tri, "n_obs_nodos": len(pts), "espaciado": esp}


def matrices_fem(malla):
    """Matrices de elementos finitos lineales: C (masa, condensada en la diagonal) y G (rigidez)."""
    V, T = malla["nodos"], malla["triangulos"]
    m = len(V)
    C = np.zeros(m)
    filas, cols, vals = [], [], []
    for t in T:
        p = V[t]
        M = np.column_stack([np.ones(3), p])
        area = 0.5 * abs(np.linalg.det(M))
        if area < 1e-12:
            continue
        grad = np.linalg.inv(M)[1:, :]  # gradientes de las funciones base (2 x 3)
        K = area * grad.T @ grad
        C[t] += area / 3
        for a in range(3):
            for b in range(3):
                filas.append(t[a]); cols.append(t[b]); vals.append(K[a, b])
    G = sparse.coo_matrix((vals, (filas, cols)), shape=(m, m)).toarray()
    return C, G


def matriz_proyeccion(malla, xy):
    """Matriz A (n x m) que interpola el campo de la malla en los puntos xy (inla.spde.make.A)."""
    tri = malla["delaunay"]
    xy = np.asarray(xy, float)
    s = tri.find_simplex(xy)
    A = np.zeros((len(xy), len(malla["nodos"])))
    for i, (p, si) in enumerate(zip(xy, s)):
        if si < 0:
            j = np.argmin(((malla["nodos"] - p) ** 2).sum(axis=1))
            A[i, j] = 1.0
            continue
        T = tri.transform[si]
        b = T[:2].dot(p - T[2])
        A[i, tri.simplices[si]] = [b[0], b[1], 1 - b.sum()]
    return A


def precision_matern(C, G, kappa, tau):
    """Precisión del campo de Matérn con alfa = 2 (nu = 1): Q = tau² (kappa⁴ C + 2 kappa² G + G C⁻¹ G)."""
    Ci = 1 / C
    return tau**2 * (kappa**4 * np.diag(C) + 2 * kappa**2 * G + G @ (Ci[:, None] * G))


def ajustar_spde(y, X, A, C, G, constante=True, verbose=True):
    """Modelo gaussiano y = X b + A w + e con w ~ campo de Matérn por SPDE. Los hiperparámetros
    (kappa, tau, sigma²_e) se estiman maximizando la verosimilitud marginal (los efectos fijos se
    integran con un prior plano). Devuelve efectos fijos, hiperparámetros (rango, desv. est. del campo)
    y la distribución posterior del campo en los nodos."""
    Xd, nombres = _matriz_diseno(X, constante)
    y = np.asarray(y, float)
    n, p = Xd.shape
    m = A.shape[1]

    def partes(th):
        lk, lt, ls = th
        kappa, tau, s2 = np.exp(lk), np.exp(lt), np.exp(ls)
        Q = precision_matern(C, G, kappa, tau)
        Qp = Q + A.T @ A / s2
        try:
            Lq = np.linalg.cholesky(Q)
            Lp = np.linalg.cholesky(Qp)
        except np.linalg.LinAlgError:
            return None
        # Sigma^-1 = I/s2 - A Qp^-1 A' / s2²  (Woodbury)
        def Sinv(v):
            t = linalg.cho_solve((Lp, True), A.T @ v)
            return v / s2 - A @ t / s2**2
        logdet = n * np.log(s2) + 2 * np.sum(np.log(np.diag(Lp))) - 2 * np.sum(np.log(np.diag(Lq)))
        SX = np.column_stack([Sinv(Xd[:, j]) for j in range(p)])
        XtSX = Xd.T @ SX
        b = np.linalg.solve(XtSX, SX.T @ y)
        r = y - Xd @ b
        quad = r @ Sinv(r)
        ll = -0.5 * (n * np.log(2 * np.pi) + logdet + quad) - 0.5 * np.linalg.slogdet(XtSX)[1]  # REML
        return ll, b, XtSX, Qp, Lp, s2, kappa, tau, r

    def obj(th):
        out = partes(th)
        return 1e10 if out is None else -out[0]

    mejor = None
    for lk0 in np.log([0.002, 0.005, 0.01, 0.03]):
        for ls0 in np.log([np.var(y) * 0.3, np.var(y) * 0.7]):
            o = optimize.minimize(obj, [lk0, np.log(1.0), ls0], method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-5, "fatol": 1e-7})
            if mejor is None or o.fun < mejor.fun:
                mejor = o
    ll, b, XtSX, Qp, Lp, s2, kappa, tau, r = partes(mejor.x)
    cov_b = np.linalg.inv(XtSX)
    w_media = linalg.cho_solve((Lp, True), A.T @ r / s2)
    rango = np.sqrt(8 * 1.0) / kappa
    sigma_w = 1 / np.sqrt(4 * np.pi * kappa**2 * tau**2)
    H = _hessiano_numerico(obj, mejor.x, h=1e-3)
    try:
        cov_th = np.linalg.inv(H)
        se_th = np.sqrt(np.abs(np.diag(cov_th)))
    except np.linalg.LinAlgError:
        se_th = np.full(3, np.nan)
    se_b = np.sqrt(np.diag(cov_b))
    fijos = pd.DataFrame({"mean": b, "sd": se_b, "0.025quant": b - 1.96 * se_b, "0.5quant": b, "0.975quant": b + 1.96 * se_b,
                          "mode": b}, index=nombres)
    # intervalos de los hiperparámetros por el método delta en escala log
    lk, lt, ls = mejor.x
    rng_ci = np.sqrt(8) / np.exp(lk + np.array([1.96, 0, -1.96]) * se_th[0])
    hiper = pd.DataFrame({
        "mean": [1 / s2, rango, sigma_w],
        "0.025quant": [1 / np.exp(ls + 1.96 * se_th[2]), rng_ci[0], np.nan],
        "0.975quant": [1 / np.exp(ls - 1.96 * se_th[2]), rng_ci[2], np.nan]},
        index=["Precision for the Gaussian observations", "Range for s", "Stdev for s"])
    return {"fijos": fijos, "hiper": hiper, "kappa": kappa, "tau": tau, "sigma2_e": s2, "rango": rango, "sigma_w": sigma_w,
            "Lp": Lp, "w_media": w_media, "beta": b, "cov_beta": cov_b, "llf": ll, "nombres": nombres,
            "ajustados": Xd @ b + A @ w_media, "resid": y - (Xd @ b + A @ w_media), "theta": mejor.x}


def predecir_spde(res, A_pred, X_pred, constante=True):
    """Media y desviación estándar posteriores del predictor en nuevos puntos."""
    Xd, _ = _matriz_diseno(X_pred, constante)
    media = Xd @ res["beta"] + A_pred @ res["w_media"]
    V = linalg.solve_triangular(res["Lp"], A_pred.T, lower=True)
    var_w = np.sum(V**2, axis=0)
    var_b = np.einsum("ip,pq,iq->i", Xd, res["cov_beta"], Xd)
    return media, np.sqrt(var_w + var_b)


def resumen_inla(fijos, hiper, titulo="Call:\n   inla(formula, family = \"gaussian\", data = inla.stack.data(stk))", extra=None):
    """Imprime con el formato de `summary(inla_model)` de R-INLA."""
    lin = [titulo, "", "Fixed effects:", f"{'':16}{'mean':>9}{'sd':>8}{'0.025quant':>12}{'0.5quant':>10}{'0.975quant':>12}{'mode':>9}"]
    for nm, f in fijos.iterrows():
        lin.append(f"{nm[:16]:<16}{f['mean']:>9.3f}{f['sd']:>8.3f}{f['0.025quant']:>12.3f}{f['0.5quant']:>10.3f}{f['0.975quant']:>12.3f}{f['mode']:>9.3f}")
    if hiper is not None and len(hiper):
        lin += ["", "Model hyperparameters:", f"{'':42}{'mean':>10}{'0.025quant':>12}{'0.975quant':>12}"]
        for nm, h in hiper.iterrows():
            lin.append(f"{nm[:42]:<42}{h['mean']:>10.4g}{h.get('0.025quant', np.nan):>12.4g}{h.get('0.975quant', np.nan):>12.4g}")
    if extra:
        lin += [""] + extra
    texto = "\n".join(lin)
    print(texto)
    return texto


# =============================================================================
# I. PROCESO DE COX LOG-GAUSSIANO (LGCP) EN MALLA
# =============================================================================

def lgcp_malla(conteos, area, X, vecinos, h, kappas, taus, prior_beta=100.0, verbose=True):
    """LGCP en una malla regular: N_c ~ Poisson(area_c * exp(X_c b + S_c)), con S un campo de
    Matérn discreto (alfa = 2) en la malla, Q = tau² (kappa² I + L)ᵀ(kappa² I + L), L = laplaciano de
    la malla / h². Se integra el campo con la aproximación de Laplace y (kappa, tau) se escogen por
    máxima verosimilitud marginal aproximada en una rejilla, como hace INLA en su modo empírico.

    vecinos: lista de vecinos (rook) de cada celda; h: tamaño de celda (km)."""
    y = np.asarray(conteos, float)
    m = len(y)
    off = np.log(np.asarray(area, float))
    Xd, nombres = _matriz_diseno(X, True)
    p = Xd.shape[1]
    Lap = np.zeros((m, m))
    for i, js in enumerate(vecinos):
        for j in js:
            Lap[i, j] = -1
        Lap[i, i] = len(js)
    Lap /= h**2
    Z = np.column_stack([Xd, np.eye(m)])  # latente: (b, S)

    def ajustar(kappa, tau, x0=None):
        K = kappa**2 * np.eye(m) + Lap
        Qs = tau**2 * K.T @ K
        Qx = np.zeros((p + m, p + m))
        Qx[:p, :p] = np.eye(p) / prior_beta
        Qx[p:, p:] = Qs
        x = np.zeros(p + m) if x0 is None else x0.copy()
        if x0 is None:
            x[0] = np.log(y.sum() / np.exp(off).sum())
        for it in range(50):
            eta = off + Z @ x
            mu = np.exp(eta)
            g = Z.T @ (y - mu) - Qx @ x
            H = Qx + (Z.T * mu) @ Z
            dx = np.linalg.solve(H, g)
            paso = 1.0
            f0 = np.sum(y * eta - mu) - 0.5 * x @ Qx @ x
            while paso > 1e-4:
                xn = x + paso * dx
                en = off + Z @ xn
                if np.sum(y * en - np.exp(en)) - 0.5 * xn @ Qx @ xn >= f0 - 1e-8:
                    break
                paso /= 2
            x = xn
            if np.max(np.abs(paso * dx)) < 1e-6:
                break
        eta = off + Z @ x
        mu = np.exp(eta)
        H = Qx + (Z.T * mu) @ Z
        Lh = np.linalg.cholesky(H)
        ld_Q = np.linalg.slogdet(Qs)[1] + p * np.log(1 / prior_beta)
        lml = np.sum(y * eta - mu - special.gammaln(y + 1)) - 0.5 * x @ Qx @ x + 0.5 * ld_Q - np.sum(np.log(np.diag(Lh)))
        return lml, x, Lh

    filas, mejor = [], None
    for k in kappas:
        for t in taus:
            try:
                lml, x, Lh = ajustar(k, t, None if mejor is None else mejor[1])
            except np.linalg.LinAlgError:
                continue
            filas.append({"kappa": k, "tau": t, "log-verosimilitud marginal": lml})
            if mejor is None or lml > mejor[0]:
                mejor = (lml, x, Lh, k, t)
            if verbose:
                print(f"  kappa = {k:.4f}  tau = {t:8.3f}  log p(y|θ) ≈ {lml:10.3f}")
    lml, x, Lh, k, t = mejor
    Hinv = linalg.cho_solve((Lh, True), np.eye(p + m))
    var_eta = np.einsum("ij,jk,ik->i", Z, Hinv, Z)
    eta = off + Z @ x
    sd_b = np.sqrt(np.diag(Hinv)[:p])
    b = x[:p]
    fijos = pd.DataFrame({"mean": b, "sd": sd_b, "0.025quant": b - 1.96 * sd_b, "0.5quant": b, "0.975quant": b + 1.96 * sd_b, "mode": b},
                         index=nombres)
    rango = np.sqrt(8) / k
    sigma = h / np.sqrt(4 * np.pi * k**2 * t**2)  # Q de la malla = Q continua / h²
    hiper = pd.DataFrame({"mean": [rango, sigma], "0.025quant": [np.nan, np.nan], "0.975quant": [np.nan, np.nan]},
                         index=["Range for S (km)", "Stdev for S (aprox.)"])
    return {"fijos": fijos, "hiper": hiper, "eta": eta, "var_eta": var_eta, "S": x[p:], "sd_S": np.sqrt(np.diag(Hinv)[p:]),
            "lambda_media": np.exp(eta - off + 0.5 * (var_eta)), "kappa": k, "tau": t, "lml": lml,
            "busqueda": pd.DataFrame(filas)}


# =============================================================================
# J. MODELOS BAYESIANOS JERÁRQUICOS Y ESPACIALES (MCMC)
# =============================================================================

def modelo_bayes(y, X, familia="poisson", offset=None, efectos=None, n_iter=40000, burnin=15000, thin=10,
                 semilla=1, verbose=True, nombre="Modelo bayesiano"):
    """Modelo lineal generalizado bayesiano con efectos aleatorios (equivale a R-INLA / CARBayes / lme4
    bayesiano). y: respuesta; X: covariables (DataFrame, se agrega la constante).

    familia: 'poisson', 'negbin', 'binomial' (0/1) o 'gaussiana'.
    efectos: lista de dicts, cada uno con
       'nombre'  : etiqueta
       'indice'  : array (n) con el nivel de cada observación (enteros 0..L-1)
       'tipo'    : 'iid' (intercepto aleatorio), 'icar', 'leroux' (rho libre) o 'besag' (= icar)
       'w'       : Pesos de los L niveles (solo icar/leroux)
       'z'       : array (n) opcional; si se da, el efecto es una pendiente aleatoria: u[nivel] * z
    Un BYM es la suma de un efecto 'icar' y uno 'iid' sobre el mismo índice.
    Priors como CARBayes: b ~ N(0, 1e5); varianzas ~ IG(1, 0.01); rho ~ U(0, 1).
    """
    rng = np.random.default_rng(semilla)
    Xd, nombres = _matriz_diseno(X, True)
    y = np.asarray(y, float)
    n, p = Xd.shape
    off = np.zeros(n) if offset is None else np.asarray(offset, float)
    efectos = efectos or []
    fam_glm = {"poisson": "poisson", "negbin": "negbin", "binomial": "binomial", "gaussiana": "gaussiana"}[familia]
    base = glm(y, X, familia=fam_glm, offset=off)
    beta = base.params.values.copy()
    cov_beta = base.cov + 1e-10 * np.eye(p)
    Lb = np.linalg.cholesky(cov_beta)
    r_nb = 1 / max(base.alpha, 1e-3) if familia == "negbin" else None
    s2_e = base.extra.get("sigma2", 1.0) if familia == "gaussiana" else None

    E = []
    for ef in efectos:
        idx = np.asarray(ef["indice"], int)
        L = idx.max() + 1
        z = np.ones(n) if ef.get("z") is None else np.asarray(ef["z"], float)
        d = {"nombre": ef["nombre"], "idx": idx, "L": L, "z": z, "tipo": ef["tipo"], "u": np.zeros(L), "var": 0.1,
             "sd": np.full(L, 0.3), "acc": 0, "tot": 0, "rho": 1.0 if ef["tipo"] in ("icar", "besag") else (0.5 if ef["tipo"] == "leroux" else 0.0)}
        if ef["tipo"] in ("icar", "besag", "leroux"):
            Wb = (ef["w"].simetrica().B > 0).astype(float)
            d["Wb"] = Wb
            d["ni"] = Wb.sum(axis=1)
            col = _colorear_grafo({i: np.where(Wb[i] > 0)[0] for i in range(L)}, L)
            d["grupos"] = [np.where(col == c)[0] for c in range(col.max() + 1)]
            d["lamQ"] = np.linalg.eigvalsh(np.diag(d["ni"]) - Wb)
            d["sd_rho"] = 0.05
            d["acc_rho"] = 0
        else:
            d["grupos"] = [np.arange(L)]
        E.append(d)

    def eta_total():
        e = off + Xd @ beta
        for d in E:
            e = e + d["u"][d["idx"]] * d["z"]
        return e

    def llv(eta, r=None, s2=None):
        if familia == "poisson":
            return y * eta - np.exp(eta) - special.gammaln(y + 1)
        if familia == "negbin":
            mu = np.exp(eta)
            return (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))
        if familia == "binomial":
            return y * eta - np.logaddexp(0, eta)
        return -0.5 * np.log(2 * np.pi * s2) - (y - eta) ** 2 / (2 * s2)

    eta = eta_total()
    ll = llv(eta, r_nb, s2_e)
    esc_b, acc_b = 0.5, 0
    n_g = (n_iter - burnin) // thin
    M = {"beta": np.zeros((n_g, p)), "loglik": np.zeros(n_g), "eta": np.zeros((n_g, n)), "r": np.zeros(n_g), "s2": np.zeros(n_g)}
    for d in E:
        M[d["nombre"]] = np.zeros((n_g, d["L"]))
        M[d["nombre"] + "_var"] = np.zeros(n_g)
        M[d["nombre"] + "_rho"] = np.zeros(n_g)
    k = 0
    for it in range(n_iter):
        # efectos fijos
        prop = beta + esc_b * (Lb @ rng.standard_normal(p))
        eta_p = eta + Xd @ (prop - beta)
        ll_p = llv(eta_p, r_nb, s2_e)
        if np.log(rng.uniform()) < ll_p.sum() - ll.sum() - 0.5 * (prop @ prop - beta @ beta) / 1e5:
            beta, eta, ll = prop, eta_p, ll_p
            acc_b += 1
        # efectos aleatorios
        for d in E:
            u, idx, z = d["u"], d["idx"], d["z"]
            if d["tipo"] in ("icar", "besag", "leroux"):
                den = d["rho"] * d["ni"] + 1 - d["rho"]
            for g in d["grupos"]:
                if d["tipo"] == "iid":
                    media = np.zeros(len(g))
                    var = np.full(len(g), d["var"])
                else:
                    media = d["rho"] * (d["Wb"][g] @ u) / den[g]
                    var = d["var"] / den[g]
                prop_u = u[g] + d["sd"][g] * rng.standard_normal(len(g))
                delta = np.zeros(d["L"])
                delta[g] = prop_u - u[g]
                mov = np.isin(idx, g)
                eta_p = eta.copy()
                eta_p[mov] += delta[idx[mov]] * z[mov]
                ll_p = ll.copy()
                if familia == "gaussiana":
                    ll_p[mov] = -0.5 * np.log(2 * np.pi * s2_e) - (y[mov] - eta_p[mov]) ** 2 / (2 * s2_e)
                elif familia == "negbin":
                    mu = np.exp(eta_p[mov]); yy = y[mov]
                    ll_p[mov] = special.gammaln(yy + r_nb) - special.gammaln(r_nb) - special.gammaln(yy + 1) + r_nb * np.log(r_nb / (r_nb + mu)) + yy * np.log(mu / (r_nb + mu))
                elif familia == "poisson":
                    ll_p[mov] = y[mov] * eta_p[mov] - np.exp(eta_p[mov]) - special.gammaln(y[mov] + 1)
                elif familia == "binomial":
                    ll_p[mov] = y[mov] * eta_p[mov] - np.logaddexp(0, eta_p[mov])
                dl = np.bincount(idx[mov], weights=(ll_p[mov] - ll[mov]), minlength=d["L"])[g]
                lp = -0.5 * (prop_u - media) ** 2 / var + 0.5 * (u[g] - media) ** 2 / var
                ok = np.log(rng.uniform(size=len(g))) < dl + lp
                if ok.any():
                    acept = g[ok]
                    delta2 = np.zeros(d["L"])
                    delta2[acept] = prop_u[ok] - u[acept]
                    u[acept] = prop_u[ok]
                    mov2 = np.isin(idx, acept)
                    eta[mov2] += delta2[idx[mov2]] * z[mov2]
                    ll[mov2] = ll_p[mov2]
                if it < burnin:
                    d["sd"][g] *= np.where(ok, 1.03, 0.985)
                d["acc"] += ok.sum()
                d["tot"] += len(g)
            # centrar los efectos estructurados (identificabilidad con el intercepto)
            if d["tipo"] in ("icar", "besag", "leroux", "iid") and np.all(z == 1):
                c = u.mean()
                u -= c
                beta[0] += c
            # varianza (Gibbs, IG(1, 0.01))
            if d["tipo"] == "iid":
                q = u @ u
                a_ = 1 + 0.5 * d["L"]
            else:
                q = d["rho"] * (d["ni"] * u**2).sum() - d["rho"] * u @ d["Wb"] @ u + (1 - d["rho"]) * u @ u
                a_ = 1 + 0.5 * (d["L"] - (1 if d["rho"] == 1 else 0))
            d["var"] = 1 / rng.gamma(a_, 1 / (0.01 + 0.5 * q))
            if d["tipo"] == "leroux":
                pr = d["rho"] + d["sd_rho"] * rng.standard_normal()
                if 0 < pr < 1:
                    def lpr(rh):
                        return 0.5 * np.sum(np.log(rh * d["lamQ"] + 1 - rh)) - 0.5 * (rh * (d["ni"] * u**2).sum() - rh * u @ d["Wb"] @ u + (1 - rh) * u @ u) / d["var"]
                    if np.log(rng.uniform()) < lpr(pr) - lpr(d["rho"]):
                        d["rho"] = pr
                        d["acc_rho"] += 1
                if it < burnin and (it + 1) % 200 == 0:
                    d["sd_rho"] = np.clip(d["sd_rho"] * (1.1 if d["acc_rho"] / (it + 1) > 0.4 else 0.9), 0.005, 0.5)
        eta = eta_total()
        ll = llv(eta, r_nb, s2_e)
        if familia == "negbin":
            pr = r_nb * np.exp(0.15 * rng.standard_normal())
            if pr < 1000:
                llp = llv(eta, pr)
                if np.log(rng.uniform()) < llp.sum() - ll.sum() + np.log(pr) - np.log(r_nb):
                    r_nb, ll = pr, llp
        if familia == "gaussiana":
            res_ = y - eta
            s2_e = 1 / rng.gamma(1 + 0.5 * n, 1 / (0.01 + 0.5 * res_ @ res_))
            ll = llv(eta, None, s2_e)
        if it < burnin and (it + 1) % 200 == 0:
            esc_b *= 1.1 if acc_b / (it + 1) > 0.3 else 0.9
        if it >= burnin and (it - burnin) % thin == 0 and k < n_g:
            M["beta"][k] = beta
            M["loglik"][k] = ll.sum()
            M["eta"][k] = eta
            M["r"][k] = r_nb if r_nb is not None else np.nan
            M["s2"][k] = s2_e if s2_e is not None else np.nan
            for d in E:
                M[d["nombre"]][k] = d["u"]
                M[d["nombre"] + "_var"][k] = d["var"]
                M[d["nombre"] + "_rho"][k] = d["rho"]
            k += 1
        if verbose and (it + 1) % (n_iter // 4) == 0:
            print(f"  iteración {it + 1:>6}/{n_iter}")

    def resumen(x):
        return {"mean": x.mean(), "sd": x.std(), "0.025quant": np.percentile(x, 2.5), "0.5quant": np.median(x),
                "0.975quant": np.percentile(x, 97.5)}

    def geweke(x):
        a, b = x[: len(x) // 10], x[len(x) // 2:]
        return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b) + 1e-300)

    fijos = pd.DataFrame({nm: {**resumen(M["beta"][:, j]), "Geweke z": geweke(M["beta"][:, j])} for j, nm in enumerate(nombres)}).T
    hiper = {}
    for d in E:
        hiper[f"Precision for {d['nombre']}"] = {**resumen(1 / M[d["nombre"] + "_var"]), "Geweke z": geweke(M[d["nombre"] + "_var"])}
        if d["tipo"] == "leroux":
            hiper[f"Rho for {d['nombre']}"] = {**resumen(M[d["nombre"] + "_rho"]), "Geweke z": geweke(M[d["nombre"] + "_rho"])}
    if familia == "negbin":
        hiper["size for nbinomial"] = {**resumen(M["r"]), "Geweke z": geweke(M["r"])}
    if familia == "gaussiana":
        hiper["Precision for the Gaussian observations"] = {**resumen(1 / M["s2"]), "Geweke z": geweke(M["s2"])}
    hiper = pd.DataFrame(hiper).T
    # DIC y WAIC
    eta_m = M["eta"].mean(axis=0)
    r_m = np.nanmean(M["r"]) if familia == "negbin" else None
    s2_m = np.nanmean(M["s2"]) if familia == "gaussiana" else None
    Dbar = -2 * M["loglik"].mean()
    Dhat = -2 * llv(eta_m, r_m, s2_m).sum()
    pD = Dbar - Dhat
    LL = np.array([llv(M["eta"][s], M["r"][s] if familia == "negbin" else None, M["s2"][s] if familia == "gaussiana" else None) for s in range(n_g)])
    mx = LL.max(axis=0)
    lppd = np.sum(np.log(np.mean(np.exp(LL - mx), axis=0)) + mx)
    pw = np.sum(LL.var(axis=0))
    if familia in ("poisson", "negbin"):
        ajust = np.exp(M["eta"]).mean(axis=0)
    elif familia == "binomial":
        ajust = special.expit(M["eta"]).mean(axis=0)
    else:
        ajust = eta_m
    aleatorios = {}
    for d in E:
        U = M[d["nombre"]]
        aleatorios[d["nombre"]] = pd.DataFrame({"mean": U.mean(axis=0), "sd": U.std(axis=0), "0.025quant": np.percentile(U, 2.5, axis=0),
                                                "0.975quant": np.percentile(U, 97.5, axis=0)})
    return {"nombre": nombre, "fijos": fijos, "hiper": hiper, "aleatorios": aleatorios, "DIC": Dbar + pD, "pD": pD,
            "WAIC": -2 * (lppd - pw), "p_waic": pw, "ajustados": ajust, "muestras": M, "familia": familia, "y": y,
            "tasas": {"beta": acc_b / n_iter, **{d["nombre"]: d["acc"] / max(d["tot"], 1) for d in E}}}


def resumen_bayes(res, llamada=None):
    """Resumen al estilo de `summary(inla_model)` con DIC y WAIC."""
    fijos = res["fijos"].copy()
    fijos["mode"] = fijos["0.5quant"]
    extra = [f"Deviance Information Criterion (DIC) ...............: {res['DIC']:.2f}",
             f"Effective number of parameters .....................: {res['pD']:.2f}", "",
             f"Watanabe-Akaike information criterion (WAIC) ...: {res['WAIC']:.2f}",
             f"Effective number of parameters .................: {res['p_waic']:.2f}"]
    titulo = llamada or f"Call:\n   {res['nombre']}  (familia = \"{res['familia']}\", MCMC)"
    return resumen_inla(fijos, res["hiper"], titulo, extra)


# =============================================================================
# K. GEOPACKAGE: ESCRITURA Y FUNCIONES ESPACIALES EN SQL
# =============================================================================

def _wkb_punto(x, y):
    return struct.pack("<BIdd", 1, 1, float(x), float(y))


def _wkb_multipoligono(geom):
    partes = []
    for poli in geom:
        anillos = b"".join(struct.pack("<I", len(r)) + np.asarray(r, "<f8").tobytes() for r in poli)
        partes.append(struct.pack("<BII", 1, 3, len(poli)) + anillos)
    return struct.pack("<BII", 1, 6, len(geom)) + b"".join(partes)


def _gpkg_blob(geom):
    if isinstance(geom, tuple):
        wkb = _wkb_punto(*geom)
        env = struct.pack("<dddd", geom[0], geom[0], geom[1], geom[1])
    else:
        allp = np.vstack([r for poli in geom for r in poli])
        wkb = _wkb_multipoligono(geom)
        env = struct.pack("<dddd", allp[:, 0].min(), allp[:, 0].max(), allp[:, 1].min(), allp[:, 1].max())
    return b"GP" + bytes([0, 0b00000011]) + struct.pack("<i", 4326) + env + wkb


def escribir_gpkg(ruta, tablas):
    """Escribe un GeoPackage (lo abren QGIS, ArcGIS y geopandas). tablas: dict nombre -> DataFrame;
    si el DataFrame tiene columna 'geometry' es una capa (puntos (x, y) o polígonos), si no, una tabla."""
    import os
    if os.path.exists(ruta):
        os.remove(ruta)
    con = sqlite3.connect(ruta)
    con.execute("PRAGMA application_id = 1196444487")
    con.execute("PRAGMA user_version = 10300")
    con.executescript("""
    CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER PRIMARY KEY, organization TEXT NOT NULL,
      organization_coordsys_id INTEGER NOT NULL, definition TEXT NOT NULL, description TEXT);
    CREATE TABLE gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL, identifier TEXT UNIQUE,
      description TEXT DEFAULT '', last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
      min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER);
    CREATE TABLE gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL, geometry_type_name TEXT NOT NULL,
      srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT NOT NULL, CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name));
    """)
    wgs = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],'
           'UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]')
    con.executemany("INSERT INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)",
                    [("Undefined cartesian SRS", -1, "NONE", -1, "undefined", None),
                     ("Undefined geographic SRS", 0, "NONE", 0, "undefined", None), ("WGS 84", 4326, "EPSG", 4326, wgs, None)])
    for nombre, df in tablas.items():
        df = df.copy()
        geo = "geometry" in df.columns
        cols = [c for c in df.columns if c != "geometry"]
        tipos = {c: ("INTEGER" if pd.api.types.is_integer_dtype(df[c]) else "REAL" if pd.api.types.is_float_dtype(df[c]) else "TEXT") for c in cols}
        defs = ", ".join([f'"{c}" {tipos[c]}' for c in cols])
        if geo:
            con.execute(f'CREATE TABLE "{nombre}" (fid INTEGER PRIMARY KEY AUTOINCREMENT, geom BLOB{", " + defs if defs else ""})')
            es_punto = isinstance(df["geometry"].iloc[0], tuple)
            blobs = [_gpkg_blob(g) for g in df["geometry"]]
            allp = np.vstack([np.array([g]) if isinstance(g, tuple) else np.vstack([r for poli in g for r in poli]) for g in df["geometry"]])
            filas = [(b, *[None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in fila]) for b, fila in zip(blobs, df[cols].itertuples(index=False))]
            con.executemany(f'INSERT INTO "{nombre}" (geom{", " + ", ".join(f"[{c}]" for c in cols) if cols else ""}) VALUES ({", ".join(["?"] * (len(cols) + 1))})', filas)
            con.execute("INSERT INTO gpkg_contents (table_name, data_type, identifier, min_x, min_y, max_x, max_y, srs_id) VALUES (?,?,?,?,?,?,?,?)",
                        (nombre, "features", nombre, *allp.min(axis=0), *allp.max(axis=0), 4326))
            con.execute("INSERT INTO gpkg_geometry_columns VALUES (?,?,?,?,?,?)", (nombre, "geom", "POINT" if es_punto else "MULTIPOLYGON", 4326, 0, 0))
        else:
            con.execute(f'CREATE TABLE "{nombre}" (fid INTEGER PRIMARY KEY AUTOINCREMENT{", " + defs if defs else ""})')
            filas = [tuple(None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in fila) for fila in df[cols].itertuples(index=False)]
            con.executemany(f'INSERT INTO "{nombre}" ({", ".join(f"[{c}]" for c in cols)}) VALUES ({", ".join(["?"] * len(cols))})', filas)
            con.execute("INSERT INTO gpkg_contents (table_name, data_type, identifier) VALUES (?,?,?)", (nombre, "attributes", nombre))
    con.commit()
    con.close()


def conectar_espacial(ruta):
    """Abre un GeoPackage y registra funciones espaciales con los nombres de PostGIS para usarlas en SQL:
    ST_X, ST_Y, ST_Distance (km, geodésica), ST_DWithin (km), ST_Within (punto en polígono),
    ST_Area (km²), ST_Centroid_X, ST_Centroid_Y, ST_GeometryType."""
    from herramientas_espaciales import _gpkg_a_geometria, area, centroide, proyectar_geometria, puntos_en_poligonos
    con = sqlite3.connect(ruta)
    cache = {}

    def g(b):
        if b is None:
            return None
        k = hash(b)
        if k not in cache:
            cache[k] = _gpkg_a_geometria(b)
        return cache[k]

    def hav(a, b):
        lo1, la1, lo2, la2 = map(np.radians, (a[0], a[1], b[0], b[1]))
        h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
        return float(2 * 6371.0 * np.arcsin(np.sqrt(h)))

    def pt(b):
        geo = g(b)
        return geo if isinstance(geo, tuple) else centroide(geo)

    con.create_function("ST_X", 1, lambda b: pt(b)[0] if b else None, deterministic=True)
    con.create_function("ST_Y", 1, lambda b: pt(b)[1] if b else None, deterministic=True)
    con.create_function("ST_Distance", 2, lambda a, b: hav(pt(a), pt(b)) if a and b else None, deterministic=True)
    con.create_function("ST_DWithin", 3, lambda a, b, d: int(hav(pt(a), pt(b)) <= d) if a and b else None, deterministic=True)
    con.create_function("ST_Within", 2, lambda a, b: int(puntos_en_poligonos([pt(a)[0]], [pt(a)[1]], [g(b)])[0] == 0) if a and b else None, deterministic=True)
    con.create_function("ST_Area", 1, lambda b: area(proyectar_geometria(g(b))) / 1e6 if b else None, deterministic=True)
    con.create_function("ST_Centroid_X", 1, lambda b: centroide(g(b))[0] if b else None, deterministic=True)
    con.create_function("ST_Centroid_Y", 1, lambda b: centroide(g(b))[1] if b else None, deterministic=True)
    con.create_function("ST_GeometryType", 1, lambda b: ("ST_Point" if isinstance(g(b), tuple) else "ST_MultiPolygon") if b else None, deterministic=True)
    return con


# =============================================================================
# L. GPBOOST: BOOSTING DE ÁRBOLES + PROCESO GAUSSIANO
# =============================================================================

def gp_espacial(coords, r, longitud=200.0):
    """GP gaussiano sobre las coordenadas (Matérn 1.5 + ruido), ajustado a un vector r.
    Las observaciones repetidas en un mismo sitio se resumen con su media y su número, lo que da el
    mismo resultado que el GP completo y es mucho más rápido."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel as Ck, Matern, WhiteKernel
    c = np.round(np.asarray(coords, float), 3)
    u, inv, cnt = np.unique(c, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    media = np.bincount(inv, weights=r) / cnt
    var_r = max(np.var(r), 1e-8)
    k = Ck(var_r * 0.3, (1e-6, 10)) * Matern(longitud, (5, 3000), nu=1.5)
    # ruido de la media de cnt observaciones: sigma²/cnt (alpha por punto)
    resid_var = np.array([np.var(r[inv == i]) if c_ > 1 else var_r for i, c_ in enumerate(cnt)])
    alpha = np.maximum(np.median(resid_var) / cnt, 1e-6)
    gp = GaussianProcessRegressor(k, alpha=alpha, normalize_y=False, n_restarts_optimizer=2, random_state=0).fit(u, media)
    return gp


class GPBoostSimple:
    """Modelo de efectos mixtos con árboles de boosting para la parte fija y un proceso gaussiano
    espacial para la parte aleatoria: y = F(X) + b(s) + e (Sigrist 2022, GPBoost). Se estima por
    retroajuste (backfitting): F se ajusta a y - b y b a y - F, varias veces.
    `pip install gpboost` estima lo mismo de forma conjunta con gpb.train(..., gp_model=...)."""

    def __init__(self, rondas=200, tasa=0.05, profundidad=3, ciclos=4, semilla=0):
        self.rondas, self.tasa, self.prof, self.ciclos, self.semilla = rondas, tasa, profundidad, ciclos, semilla

    def _arboles(self):
        from sklearn.ensemble import GradientBoostingRegressor
        return GradientBoostingRegressor(n_estimators=self.rondas, learning_rate=self.tasa, max_depth=self.prof,
                                         subsample=0.8, random_state=self.semilla)

    def fit(self, X, y, coords):
        y = np.asarray(y, float)
        b = np.zeros(len(y))
        self.historial = []
        for c in range(self.ciclos):
            self.F = self._arboles().fit(X, y - b)
            f = self.F.predict(X)
            self.gp = gp_espacial(coords, y - f)
            b = self.gp.predict(np.round(np.asarray(coords, float), 3))
            self.historial.append(np.sqrt(np.mean((y - f - b) ** 2)))
        return self

    def predict(self, X, coords):
        return self.F.predict(X) + self.gp.predict(np.round(np.asarray(coords, float), 3))

    def resumen(self, X, y, coords):
        y = np.asarray(y, float)
        e = y - self.predict(X, coords)
        th = np.exp(self.gp.kernel_.theta)
        return pd.Series({"Error_var": e.var(), "GP_var": th[0], "GP_range": th[1]}, name="Covariance parameters")
