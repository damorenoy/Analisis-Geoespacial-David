# =============================================================================
# 00 · Instalación de los paquetes de R (una sola vez)
# R-INLA no está en CRAN: se instala desde su propio repositorio.
# =============================================================================
paquetes <- c("sf", "spdep", "Matrix", "sp", "fmesher", "lme4", "spatialreg", "CARBayes",
              "ggplot2", "patchwork", "viridis", "dplyr", "readr")
faltan <- setdiff(paquetes, rownames(installed.packages()))
if (length(faltan)) install.packages(faltan, repos = "https://cloud.r-project.org")
if (!requireNamespace("INLA", quietly = TRUE)) {
  install.packages("INLA", repos = c(getOption("repos"), INLA = "https://inla.r-inla-download.org/R/stable"),
                   dependencies = TRUE)
}
library(INLA)
print(inla.version())
