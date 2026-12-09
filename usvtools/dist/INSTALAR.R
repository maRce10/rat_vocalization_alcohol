# Instalación de usvtools (ejecutar una sola vez en cada computadora)
# En R o RStudio: abra este archivo y presione "Source", o ejecute  source("INSTALAR.R")  desde esta carpeta.
# Requiere conexión a internet (descarga cerca de 1 GB: Python y PyTorch).
aqui <- if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) dirname(rstudioapi::getSourceEditorContext()$path) else getwd()
setwd(aqui)
options(repos = c(CRAN = "https://cloud.r-project.org"))
for (p in c("reticulate", "shiny")) if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
pkg <- list.files(aqui, pattern = "^usvtools_.*\\.tar\\.gz$", full.names = TRUE)
install.packages(pkg[length(pkg)], repos = NULL, type = "source")
usvtools::usv_install()                                   # Python + PyTorch
usvtools::usv_install_models(file.path(aqui, "modelos_usv"))
usvtools::usv_create_shortcut()                           # acceso directo "Analizar VUS" en el escritorio
usvtools::usv_check()
message("\nInstalación terminada. Para usar el programa haga doble clic en 'Analizar VUS' en el escritorio.")
