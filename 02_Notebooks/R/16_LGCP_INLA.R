# =============================================================================
# 16 · Proceso de Cox log-gaussiano (LGCP) con R-INLA (capítulo «LGCP», 17_LGCP)
#
# ¿Dónde se instalan las plantas solares? Conteo de plantas en celdas de 0,25° (≈ 28 km)
#   n_c ~ Poisson(area_c · λ_c),  log λ_c = b0 + b1·nubosidad + b2·radiación + S(s_c)
#   1. Proceso de Poisson inhomogéneo (sin S)
#   2. LGCP con S = campo SPDE de Matérn en los centros de las celdas (aproximación en malla)
# =============================================================================
source(if (file.exists("comun.R")) "comun.R" else file.path("R", "comun.R"))
library(INLA); library(fmesher)

cel <- read.csv(file.path(DATOS, "lgcp_malla_025.csv"))
cel$Nubosidad <- as.numeric(scale(cel$nubosidad))
cel$Radiacion <- as.numeric(scale(cel$rad_ideam))
c_sf <- st_transform(st_as_sf(cel, coords = c("lon", "lat"), crs = 4326), CRS_COL)
xy <- st_coordinates(c_sf) / 1000
cat(nrow(cel), "celdas |", sum(cel$n_plantas), "plantas |", sum(cel$n_plantas > 0), "celdas con plantas\n")

# ---- 1. Poisson inhomogéneo ----------------------------------------------------
ipp <- inla(n_plantas ~ Nubosidad + Radiacion, family = "poisson", E = area_km2, data = cel,
            control.compute = OPC, control.predictor = list(compute = TRUE))
guardar_salida(summary(ipp), "16_ipp_summary")
mu <- ipp$summary.fitted.values$mean * cel$area_km2
cat("Pearson chi2 / gl =", round(sum((cel$n_plantas - mu)^2 / mu) / (nrow(cel) - 3), 2), "\n")

# ---- 2. LGCP con campo SPDE ----------------------------------------------------------
malla <- fm_mesh_2d(loc = xy, max.edge = c(80, 300), offset = c(50, 300), cutoff = 30)
spde  <- inla.spde2.pcmatern(malla, alpha = 2, prior.range = c(300, 0.5), prior.sigma = c(1, 0.01))
A     <- inla.spde.make.A(malla, loc = xy)
idx   <- inla.spde.make.index("S", n.spde = spde$n.spde)
stk   <- inla.stack(data = list(y = cel$n_plantas, e = cel$area_km2), A = list(A, 1),
                    effects = list(S = idx$S, data.frame(b0 = 1, Nubosidad = cel$Nubosidad, Radiacion = cel$Radiacion)))
lgcp <- inla(y ~ 0 + b0 + Nubosidad + Radiacion + f(S, model = spde), family = "poisson",
             data = inla.stack.data(stk), E = inla.stack.data(stk)$e,
             control.predictor = list(A = inla.stack.A(stk), compute = TRUE), control.compute = OPC)
guardar_salida(summary(lgcp), "16_lgcp_summary")
guardar_salida(print(comparar_inla(list("Poisson inhomogéneo" = ipp, "LGCP (SPDE)" = lgcp)), digits = 5, row.names = FALSE), "16_comparacion")

ii <- inla.stack.index(stk, "")$data
if (is.null(ii) || !length(ii)) ii <- seq_len(nrow(cel))
cel$lambda_ipp  <- ipp$summary.fitted.values$mean * 1e4
cel$lambda_lgcp <- lgcp$summary.fitted.values$`0.5quant`[seq_len(nrow(cel))] * 1e4
cel$S <- fm_evaluate(fm_evaluator(malla, loc = xy), lgcp$summary.random$S$mean)

# Observadas y esperadas por departamento
dep <- st_read(file.path(PROC, "departamentos.gpkg"), quiet = TRUE)
cel$departamento <- dep$shapeName[st_nearest_feature(st_as_sf(cel, coords = c("lon", "lat"), crs = 4326), dep)]
tab <- cel |> group_by(departamento) |>
  summarise(Observadas = sum(n_plantas), `Esperadas IPP` = sum(lambda_ipp * area_km2 / 1e4),
            `Esperadas LGCP` = sum(lambda_lgcp * area_km2 / 1e4)) |> filter(Observadas > 0) |> arrange(desc(Observadas))
guardar_salida(print(as.data.frame(tab), digits = 3, row.names = FALSE), "16_observado_esperado")

panel <- function(v, tit, log = TRUE) {
  ggplot() + geom_tile(data = cel, aes(lon, lat, fill = .data[[v]]), width = 0.25, height = 0.25) +
    geom_sf(data = dep, fill = NA, colour = "grey40", linewidth = 0.2) +
    scale_fill_viridis_c(option = "magma", direction = -1, trans = if (log) "log10" else "identity") +
    coord_sf(xlim = c(-79.2, -66.7), ylim = c(-4.4, 13.6)) + labs(title = tit, fill = NULL, x = NULL, y = NULL) + theme_minimal(base_size = 10)
}
p <- patchwork::wrap_plots(panel("lambda_ipp", "Poisson inhomogéneo: plantas / 10 000 km²"),
                           panel("lambda_lgcp", "LGCP: plantas / 10 000 km²"), panel("S", "Campo latente S(s)", FALSE), nrow = 1)
ggsave(file.path(FIG_R, "16_intensidad_lgcp.png"), p, width = 18, height = 7, dpi = 200)
cat("\nSalidas en", SAL_R, "y", FIG_R, "\n")
