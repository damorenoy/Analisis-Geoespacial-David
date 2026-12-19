# =============================================================================
# 12 · Modelos jerárquicos y CAR + jerárquicos con R-INLA
# (capítulos «Heterogeneidad espacial: modelos jerárquicos» y «Dependencia y heterogeneidad espacial»)
#
# Parte B — plantas-mes (1 929): bajo_rend ~ anomalías estandarizadas de nubosidad, precipitación y Ra
#   B1 logit sin efectos aleatorios
#   B2 intercepto aleatorio por planta              f(planta, model = "iid")
#   B3 intercepto aleatorio por departamento        f(depto, model = "iid")
#   B4 planta + pendiente aleatoria de la nubosidad por departamento   f(depto2, Anom_nubosidad, model = "iid")
#   (y las versiones frecuentistas con lme4::glmer para comparar)
# Parte C — CAR + jerárquico
#   C1 municipios: ICAR + intercepto por departamento
#   C2 municipios: Leroux + intercepto por departamento
#   C3 plantas-mes: planta (iid) + ICAR del municipio + pendiente de nubosidad por departamento
# =============================================================================
source(if (file.exists("comun.R")) "comun.R" else file.path("R", "comun.R"))
library(INLA)

pm <- read.csv(file.path(DATOS, "plantas_mes.csv"), encoding = "UTF-8")
est <- function(x) as.numeric(scale(x))
pm$Anom_nubosidad <- est(pm$nub_anom)
pm$Anom_precip    <- est(pm$pre_anom)
pm$Anom_Ra        <- est(pm$Ra_anom)
pm$planta <- as.integer(factor(pm$codigo_xm))
pm$depto  <- as.integer(factor(pm$departamento))
pm$depto2 <- pm$depto
cat(nrow(pm), "plantas-mes |", sum(pm$bajo_rend), "de bajo rendimiento |", max(pm$planta), "plantas |", max(pm$depto), "departamentos\n")

pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
fb <- bajo_rend ~ Anom_nubosidad + Anom_precip + Anom_Ra
ajustar_b <- function(f) inla(f, family = "binomial", Ntrials = 1, data = pm,
                              control.compute = OPC, control.predictor = list(compute = TRUE, link = 1))

# ---- Parte B -------------------------------------------------------------------
mb <- list(
  "Logit"                     = ajustar_b(fb),
  "Intercepto planta"         = ajustar_b(update(fb, . ~ . + f(planta, model = "iid", hyper = pc))),
  "Intercepto departamento"   = ajustar_b(update(fb, . ~ . + f(depto, model = "iid", hyper = pc))),
  "Planta + pendiente depto." = ajustar_b(update(fb, . ~ . + f(planta, model = "iid", hyper = pc) +
                                                   f(depto2, Anom_nubosidad, model = "iid", hyper = pc)))
)
for (n in names(mb)) {
  cat("\n=====================", n, "=====================\n")
  guardar_salida(summary(mb[[n]]), paste0("12_B_", gsub("[^A-Za-z0-9]", "", n)))
}

# Correlación intraclase en la escala latente: sigma2 / (sigma2 + pi^2/3)
icc <- function(m, ef) {
  prec <- m$marginals.hyperpar[[paste("Precision for", ef)]]
  s2 <- inla.emarginal(function(x) 1 / x, prec)
  c(sigma2 = s2, ICC = s2 / (s2 + pi^2 / 3))
}
guardar_salida(print(rbind(planta = icc(mb[["Intercepto planta"]], "planta"),
                           departamento = icc(mb[["Intercepto departamento"]], "depto"))), "12_B_ICC")

# Pendiente total de la nubosidad por departamento (efecto fijo + aleatorio)
m4 <- mb[["Planta + pendiente depto."]]
pend <- m4$summary.random$depto2
pend$departamento <- levels(factor(pm$departamento))[pend$ID]
pend$pendiente_total <- m4$summary.fixed["Anom_nubosidad", "mean"] + pend$mean
pend$OR_por_SD <- exp(pend$pendiente_total)
guardar_salida(print(pend[order(pend$pendiente_total), c("departamento", "mean", "sd", "0.025quant", "0.975quant", "pendiente_total", "OR_por_SD")],
                     digits = 3, row.names = FALSE), "12_B_pendientes")

# Comparación con lme4 (máxima verosimilitud, aproximación de Laplace)
if (requireNamespace("lme4", quietly = TRUE)) {
  g1 <- lme4::glmer(bajo_rend ~ Anom_nubosidad + Anom_precip + Anom_Ra + (1 | codigo_xm), data = pm, family = binomial)
  g2 <- lme4::glmer(bajo_rend ~ Anom_nubosidad + Anom_precip + Anom_Ra + (1 | codigo_xm) + (0 + Anom_nubosidad | departamento),
                    data = pm, family = binomial)
  guardar_salida(summary(g1), "12_B_glmer_intercepto")
  guardar_salida(summary(g2), "12_B_glmer_pendiente")
  guardar_salida(anova(g1, g2), "12_B_glmer_anova")
}

# ---- Parte C: CAR + jerárquico ---------------------------------------------------
ma <- leer_municipios()
g  <- grafo_knn(ma, k = 4)
ma$id <- seq_len(nrow(ma)); ma$E <- ma$n_meses
ma$depto <- as.integer(factor(ma$departamento))
for (v in c("nubosidad", "precip_anual", "estacionalidad_precip", "rad_ideam")) ma[[paste0("z_", v)]] <- est(ma[[v]])
fa <- n_bajo ~ z_nubosidad + z_precip_anual + z_estacionalidad_precip + z_rad_ideam
ajustar_a <- function(f) inla(f, family = "poisson", E = E, data = st_drop_geometry(ma),
                              control.compute = OPC, control.predictor = list(compute = TRUE))
mc <- list(
  "ICAR + departamento"   = ajustar_a(update(fa, . ~ . + f(id, model = "besag", graph = g$archivo, scale.model = TRUE, hyper = pc) +
                                               f(depto, model = "iid", hyper = pc))),
  "Leroux + departamento" = ajustar_a(update(fa, . ~ . + f(id, model = "besagproper2", graph = g$archivo) +
                                               f(depto, model = "iid", hyper = pc)))
)
# plantas-mes con ICAR del municipio de cada planta
pm$id_mun_g <- match(pm$id_mun, ma$id_mun)
mc[["Logit planta + ICAR mun. + pendiente depto."]] <- ajustar_b(update(fb, . ~ . +
  f(planta, model = "iid", hyper = pc) +
  f(id_mun_g, model = "besag", graph = g$archivo, scale.model = TRUE, hyper = pc) +
  f(depto2, Anom_nubosidad, model = "iid", hyper = pc)))
for (n in names(mc)) {
  cat("\n=====================", n, "=====================\n")
  guardar_salida(summary(mc[[n]]), paste0("12_C_", gsub("[^A-Za-z0-9]", "", n)))
}

comp <- rbind(cbind(Grupo = "B plantas-mes", comparar_inla(mb)),
              cbind(Grupo = "C municipios", comparar_inla(mc[1:2])),
              cbind(Grupo = "C plantas-mes", comparar_inla(mc[3])))
guardar_salida(print(comp, digits = 5, row.names = FALSE), "12_comparacion")

# ---- Figura: pendientes por departamento y oruga de los interceptos por planta ----
ri <- mb[["Intercepto planta"]]$summary.random$planta
ri <- ri[order(ri$mean), ]; ri$orden <- seq_len(nrow(ri))
p1 <- ggplot(pend, aes(x = pendiente_total, y = reorder(departamento, pendiente_total))) +
  geom_vline(xintercept = m4$summary.fixed["Anom_nubosidad", "mean"], colour = "firebrick", linetype = 2) +
  geom_errorbarh(aes(xmin = pendiente_total - mean + `0.025quant`, xmax = pendiente_total - mean + `0.975quant`), height = 0.2) +
  geom_point(colour = "steelblue", size = 2) + labs(x = "Pendiente de la anomalía de nubosidad (log-odds por SD)", y = NULL,
                                                    title = "Pendientes aleatorias por departamento") + theme_minimal()
p2 <- ggplot(ri, aes(orden, mean)) + geom_hline(yintercept = 0) +
  geom_errorbar(aes(ymin = `0.025quant`, ymax = `0.975quant`), colour = "grey60") + geom_point(colour = "seagreen") +
  labs(x = "Plantas (ordenadas)", y = "Intercepto aleatorio (log-odds)", title = "Interceptos aleatorios por planta") + theme_minimal()
ggsave(file.path(FIG_R, "12_jerarquicos.png"), patchwork::wrap_plots(p1, p2), width = 15, height = 5.5, dpi = 200)
cat("\nSalidas en", SAL_R, "y", FIG_R, "\n")
