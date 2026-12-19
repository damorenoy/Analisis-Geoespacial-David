# =============================================================================
# 15 · Proceso gaussiano con el enfoque SPDE de R-INLA (capítulo «GP INLA SPDE», 16_GP)
#
# FP medio de cada planta = b0 + b1·nubosidad (por 10 puntos %) + b2·radiación + w(s) + e
# w(s): campo de Matérn (alfa = 2) sobre una malla triangular (fmesher), priors PC.
# Pasos del libro: fm_mesh_2d → inla.spde2.pcmatern → inla.spde.make.A → inla.stack → inla()
# =============================================================================
source(if (file.exists("comun.R")) "comun.R" else file.path("R", "comun.R"))
library(INLA); library(fmesher)

pl <- read.csv(file.path(DATOS, "plantas.csv"), encoding = "UTF-8")
pl_sf <- st_transform(st_as_sf(pl, coords = c("lon", "lat"), crs = 4326), CRS_COL)
xy <- st_coordinates(pl_sf) / 1000                       # km
pl$Nubosidad_10pct <- pl$nub_anual / 10
pl$Radiacion <- pl$rad_ideam
cat(nrow(pl), "plantas | FP medio", round(mean(pl$fp_medio), 4), "±", round(sd(pl$fp_medio), 4), "\n")

# ---- 1. Malla ------------------------------------------------------------------
col <- st_union(st_transform(st_read(file.path(PROC, "departamentos.gpkg"), quiet = TRUE), CRS_COL))
frontera <- fm_nonconvex_hull(xy, convex = -0.08)
malla <- fm_mesh_2d(loc = xy, boundary = frontera, max.edge = c(60, 250), offset = c(80, 300), cutoff = 5)
cat("Nodos de la malla:", malla$n, "\n")
png(file.path(FIG_R, "15_malla_spde.png"), width = 1400, height = 1700, res = 200)
plot(malla, main = paste("Malla SPDE:", malla$n, "nodos")); points(xy, col = "red", pch = 19, cex = 0.6)
plot(st_geometry(col) / 1000, add = TRUE, border = "grey40")
dev.off()

# ---- 2. SPDE con priors PC: P(rango < 20 km) = 0.5, P(sigma > 0.05) = 0.05 -----------------
spde <- inla.spde2.pcmatern(malla, alpha = 2, prior.range = c(20, 0.5), prior.sigma = c(0.05, 0.05))
A    <- inla.spde.make.A(malla, loc = xy)
idx  <- inla.spde.make.index("s", n.spde = spde$n.spde)
stk  <- inla.stack(data = list(y = pl$fp_medio), A = list(A, 1),
                   effects = list(s = idx$s, data.frame(b0 = 1, Nubosidad_10pct = pl$Nubosidad_10pct, Radiacion = pl$Radiacion)),
                   tag = "est")
f_spde <- y ~ 0 + b0 + Nubosidad_10pct + Radiacion + f(s, model = spde)
m_spde <- inla(f_spde, family = "gaussian", data = inla.stack.data(stk),
               control.predictor = list(A = inla.stack.A(stk), compute = TRUE), control.compute = OPC)
guardar_salida(summary(m_spde), "15_spde_summary")

m_ols <- inla(y ~ 1 + Nubosidad_10pct + Radiacion, family = "gaussian",
              data = data.frame(y = pl$fp_medio, Nubosidad_10pct = pl$Nubosidad_10pct, Radiacion = pl$Radiacion),
              control.compute = OPC)
guardar_salida(print(comparar_inla(list("Sin campo (lineal)" = m_ols, "SPDE" = m_spde)), digits = 5, row.names = FALSE), "15_comparacion")

# Parámetros del campo en escala natural
guardar_salida(print(m_spde$summary.hyperpar), "15_hiperparametros")

# ---- 3. Predicción en la malla de 0,05° (celdas a menos de 150 km de una planta) ------------
mg <- read.csv(file.path(DATOS, "malla_005_covariables.csv"))
mg_sf <- st_transform(st_as_sf(mg, coords = c("lon", "lat"), crs = 4326), CRS_COL)
P <- st_coordinates(mg_sf) / 1000
d <- apply(P, 1, function(p) min(sqrt(colSums((t(xy) - p)^2))))
mg <- mg[d <= 150, ]; P <- P[d <= 150, ]
Ap <- inla.spde.make.A(malla, loc = P)
stk_p <- inla.stack(data = list(y = NA), A = list(Ap, 1),
                    effects = list(s = idx$s, data.frame(b0 = 1, Nubosidad_10pct = mg$nubosidad / 10, Radiacion = mg$rad_ideam)),
                    tag = "pred")
stk_t <- inla.stack(stk, stk_p)
m_pred <- inla(f_spde, family = "gaussian", data = inla.stack.data(stk_t),
               control.predictor = list(A = inla.stack.A(stk_t), compute = TRUE),
               control.mode = list(theta = m_spde$mode$theta, restart = FALSE))
ip <- inla.stack.index(stk_t, "pred")$data
mg$media <- m_pred$summary.fitted.values$mean[ip]
mg$sd    <- m_pred$summary.fitted.values$sd[ip]
mg$p_024 <- 1 - pnorm(0.24, mg$media, mg$sd)
proj <- fm_evaluator(malla, loc = P)
mg$w_media <- fm_evaluate(proj, m_spde$summary.random$s$mean)
mg$w_sd    <- fm_evaluate(proj, m_spde$summary.random$s$sd)
write.csv(mg, file.path(DATOS, "spde_inla_prediccion.csv"), row.names = FALSE)

dep <- st_read(file.path(PROC, "departamentos.gpkg"), quiet = TRUE)
panel <- function(v, tit, pal = "viridis", lim = NULL) {
  ggplot() + geom_raster(data = mg, aes(lon, lat, fill = .data[[v]])) +
    geom_sf(data = dep, fill = NA, colour = "grey30", linewidth = 0.2) +
    geom_point(data = pl, aes(lon, lat), size = 0.5) +
    scale_fill_viridis_c(option = pal, limits = lim) + coord_sf(xlim = c(-78, -70.2), ylim = c(1.8, 12.3)) +
    labs(title = tit, fill = NULL, x = NULL, y = NULL) + theme_minimal(base_size = 10)
}
p <- patchwork::wrap_plots(panel("w_media", "Campo w(s): media posterior", "magma"), panel("w_sd", "Campo w(s): desv. est.", "mako"),
                           panel("media", "FP medio esperado"), panel("sd", "Desv. est. del predictor", "mako"),
                           panel("p_024", "P(FP esperado > 0,24)", "rocket", c(0, 1)), nrow = 2)
ggsave(file.path(FIG_R, "15_mapas_spde.png"), p, width = 16, height = 11, dpi = 200)
cat("\nSalidas en", SAL_R, "y", FIG_R, "\n")
