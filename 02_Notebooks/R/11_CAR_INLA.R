# =============================================================================
# 11 · Modelos CAR con R-INLA (capítulo «CAR» del libro, 11_CAR)
#
# Respuesta: número de meses de bajo rendimiento de cada municipio con plantas (49),
# con offset log(meses observados). Grafo: 4 vecinos más cercanos, simétrico.
#   1. GLM Poisson (sin efecto espacial)
#   2. f(id, model = "iid")            heterogeneidad no estructurada
#   3. f(id, model = "besag")          ICAR
#   4. f(id, model = "bym2")           BYM (ICAR + iid, parametrización de Riebler)
#   5. f(id, model = "besagproper2")   Leroux (rho libre)
#   + CARBayes::S.CARleroux
# =============================================================================
source(if (file.exists("comun.R")) "comun.R" else file.path("R", "comun.R"))
library(INLA)

ma <- leer_municipios()
g  <- grafo_knn(ma, k = 4)
ma$id   <- seq_len(nrow(ma))
ma$E    <- ma$n_meses
est <- function(x) as.numeric(scale(x))
ma$Nubosidad      <- est(ma$nubosidad)
ma$Precipitacion  <- est(ma$precip_anual)
ma$Estacionalidad <- est(ma$estacionalidad_precip)
ma$Radiacion      <- est(ma$rad_ideam)
cat(nrow(ma), "municipios |", sum(ma$n_bajo), "meses de bajo rendimiento en", sum(ma$E), "plantas-mes\n")
print(summary(g$nb))

f0 <- n_bajo ~ Nubosidad + Precipitacion + Estacionalidad + Radiacion
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))   # P(sigma > 1) = 0.01

# ---- 1. GLM Poisson -----------------------------------------------------------
m_glm <- glm(f0, family = poisson, offset = log(E), data = st_drop_geometry(ma))
guardar_salida(summary(m_glm), "11_glm_poisson")
rp <- residuals(m_glm, type = "pearson")
guardar_salida(moran.mc(rp, g$lw, nsim = 999), "11_moran_residuos_glm")

# ---- 2-5. Modelos de INLA -----------------------------------------------------
ajustar <- function(f) inla(f, family = "poisson", E = E, data = st_drop_geometry(ma),
                            control.compute = OPC, control.predictor = list(compute = TRUE))
modelos <- list(
  "Poisson (INLA)" = ajustar(f0),
  "iid"     = ajustar(update(f0, . ~ . + f(id, model = "iid", hyper = pc))),
  "ICAR"    = ajustar(update(f0, . ~ . + f(id, model = "besag", graph = g$archivo, scale.model = TRUE, hyper = pc))),
  "BYM2"    = ajustar(update(f0, . ~ . + f(id, model = "bym2", graph = g$archivo, scale.model = TRUE,
                                          hyper = list(prec = list(prior = "pc.prec", param = c(1, 0.01)),
                                                       phi  = list(prior = "pc", param = c(0.5, 2/3)))))),
  "Leroux"  = ajustar(update(f0, . ~ . + f(id, model = "besagproper2", graph = g$archivo)))
)
for (n in names(modelos)) {
  cat("\n=====================", n, "=====================\n")
  guardar_salida(summary(modelos[[n]]), paste0("11_inla_", gsub("[^A-Za-z0-9]", "", n)))
}

# ---- Comparación --------------------------------------------------------------
comp <- comparar_inla(modelos)
comp$`Moran residuos` <- sapply(modelos, function(m) {
  mu <- m$summary.fitted.values$mean * ma$E
  moran.test((ma$n_bajo - mu) / sqrt(mu), g$lw)$estimate[1]
})
comp$`p Moran` <- sapply(modelos, function(m) {
  mu <- m$summary.fitted.values$mean * ma$E
  moran.mc((ma$n_bajo - mu) / sqrt(mu), g$lw, nsim = 999)$p.value
})
comp <- rbind(data.frame(Modelo = "GLM Poisson (AIC)", DIC = AIC(m_glm), pD = length(coef(m_glm)), WAIC = NA,
                         `log-verosimilitud marginal` = NA, `Moran residuos` = moran.test(rp, g$lw)$estimate[1],
                         `p Moran` = moran.mc(rp, g$lw, nsim = 999)$p.value, check.names = FALSE), comp)
guardar_salida(print(comp, digits = 4, row.names = FALSE), "11_comparacion_CAR")

# Razones de tasas (IRR) por 1 SD
irr <- sapply(modelos, function(m) exp(m$summary.fixed[-1, "mean"]))
rownames(irr) <- rownames(modelos[[1]]$summary.fixed)[-1]
guardar_salida(print(round(irr, 3)), "11_IRR")

# Fracción espacial del BYM2 (phi) y rho del Leroux
guardar_salida(print(rbind(BYM2_phi = modelos$BYM2$summary.hyperpar["Phi for id", ],
                           Leroux_rho = modelos$Leroux$summary.hyperpar[grep("Lambda|lambda|Rho", rownames(modelos$Leroux$summary.hyperpar))[1], ])),
               "11_phi_rho")

# ---- CARBayes ----------------------------------------------------------------
if (requireNamespace("CARBayes", quietly = TRUE)) {
  W <- nb2mat(g$nb, style = "B")
  set.seed(1)
  cb <- CARBayes::S.CARleroux(f0, family = "poisson", data = transform(st_drop_geometry(ma), off = log(E)),
                              W = W, burnin = 20000, n.sample = 60000, thin = 10, verbose = FALSE)
  guardar_salida(print(cb), "11_CARBayes_Leroux")
}

# ---- Mapas -------------------------------------------------------------------
dep <- st_read(file.path(PROC, "departamentos.gpkg"), quiet = TRUE)
bym <- modelos$BYM2
ma$SMR  <- ma$n_bajo / (ma$E * sum(ma$n_bajo) / sum(ma$E))
ma$RR   <- bym$summary.fitted.values$mean / (sum(ma$n_bajo) / sum(ma$E))
ma$u    <- bym$summary.random$id$mean[seq_len(nrow(ma))]
lp <- bym$summary.linear.predictor                    # P(RR > 1) con la aproximación normal del predictor lineal
ma$p_rr <- 1 - pnorm(log(sum(ma$n_bajo) / sum(ma$E)), lp$mean, lp$sd)
mapa <- function(var, tit, pal = "RdYlBu", lim = NULL, dir = -1) {
  ggplot() + geom_sf(data = dep, fill = "grey96", colour = "grey60", linewidth = 0.2) +
    geom_sf(data = ma, aes(fill = .data[[var]]), colour = "grey20", linewidth = 0.15) +
    scale_fill_distiller(palette = pal, direction = dir, limits = lim) +
    coord_sf(xlim = c(-78, -70.2), ylim = c(1.8, 12.3)) + labs(title = tit, fill = NULL) + theme_void(base_size = 11)
}
p <- patchwork::wrap_plots(mapa("SMR", "Observado / esperado (SMR)"), mapa("RR", "Riesgo relativo BYM2"),
                           mapa("u", "Efecto aleatorio BYM2"), mapa("p_rr", "P(RR > 1)", "RdYlGn", c(0, 1)), nrow = 1)
ggsave(file.path(FIG_R, "11_mapas_bym2.png"), p, width = 18, height = 6, dpi = 200)

saveRDS(list(comp = comp, irr = irr), file.path(SAL_R, "11_resultados.rds"))
cat("\nSalidas en", SAL_R, "y", FIG_R, "\n")
