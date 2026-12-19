# =============================================================================
# Funciones y datos comunes de los scripts de R (CAR, jerárquicos, SPDE, LGCP con R-INLA)
# Se ejecutan desde la carpeta analisis_espacial/R, desde analisis_espacial o desde la raíz del proyecto.
# =============================================================================
suppressPackageStartupMessages({
  library(sf); library(spdep); library(Matrix); library(ggplot2); library(dplyr)
})
.buscar_raiz <- function() {
  for (r in c(".", "..", "../..", "../../..")) if (file.exists(file.path(r, "datos/procesados/municipios.gpkg"))) return(normalizePath(r))
  stop("No encuentro datos/procesados/municipios.gpkg: abre la carpeta 'Version 2 Colombia' o ejecuta desde analisis_espacial/R")
}
RAIZ   <- .buscar_raiz()
PROC   <- file.path(RAIZ, "datos", "procesados")
SALIDA <- file.path(RAIZ, "resultados", "analisis_espacial")
DATOS  <- file.path(SALIDA, "datos")
SAL_R  <- file.path(SALIDA, "R_salidas")
FIG_R  <- file.path(SALIDA, "figuras", "R_inla")
dir.create(SAL_R, showWarnings = FALSE, recursive = TRUE)
dir.create(FIG_R, showWarnings = FALSE, recursive = TRUE)
CRS_COL <- 9377   # MAGNA-SIRGAS Origen Nacional

# Guarda lo que imprime una expresión (p. ej. summary(modelo)) en un .txt y lo muestra en la consola
guardar_salida <- function(expr, nombre) {
  txt <- capture.output(expr)
  writeLines(txt, file.path(SAL_R, paste0(nombre, ".txt")), useBytes = TRUE)
  cat(txt, sep = "\n")
  invisible(txt)
}

# Municipios con plantas, con sus variables (cuaderno 00 de Python)
leer_municipios <- function(solo_con_plantas = TRUE) {
  mun <- st_read(file.path(PROC, "municipios.gpkg"), quiet = TRUE)
  var <- read.csv(file.path(DATOS, "municipios_variables.csv"), encoding = "UTF-8")
  mun$id_mun <- seq_len(nrow(mun)) - 1
  mun <- left_join(mun, var[, setdiff(names(var), c("fid", "shapeName", "shapeISO", "shapeID", "shapeGroup", "shapeType"))], by = "id_mun")
  if (solo_con_plantas) mun <- mun[mun$tiene_plantas %in% c(TRUE, "True"), ]
  mun
}

# Grafo de 4 vecinos más cercanos simétrico (el mismo del cuaderno 05 de Python), en formato de INLA
grafo_knn <- function(sfobj, k = 4) {
  cen <- st_coordinates(st_centroid(st_transform(st_geometry(sfobj), CRS_COL)))
  nb  <- make.sym.nb(knn2nb(knearneigh(cen, k = k)))
  list(nb = nb, lw = nb2listw(nb, style = "W"), coords = cen,
       archivo = { f <- tempfile(fileext = ".graph"); nb2INLA(f, nb); f })
}

# Tabla de comparación de modelos de INLA
comparar_inla <- function(modelos) {
  data.frame(Modelo = names(modelos),
             DIC  = sapply(modelos, function(m) m$dic$dic),
             pD   = sapply(modelos, function(m) m$dic$p.eff),
             WAIC = sapply(modelos, function(m) m$waic$waic),
             `log-verosimilitud marginal` = sapply(modelos, function(m) m$mlik[1]),
             check.names = FALSE, row.names = NULL)
}
OPC <- list(dic = TRUE, waic = TRUE, cpo = TRUE, config = TRUE)
