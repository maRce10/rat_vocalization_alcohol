# Python back end (deep learning models run in Python through reticulate)

.env_name <- "usvtools"

#' Folder where the model files are stored
#' @export
usv_models_dir <- function() {
  d <- getOption("usvtools.models", Sys.getenv("USVTOOLS_MODELS"))
  if (!nzchar(d)) d <- file.path(tools::R_user_dir("usvtools", "data"), "models")
  normalizePath(d, winslash = "/", mustWork = FALSE)
}

.use_python <- function() {
  py <- getOption("usvtools.python", Sys.getenv("USVTOOLS_PYTHON"))
  if (nzchar(py)) reticulate::use_python(py, required = TRUE)
  else reticulate::use_virtualenv(.env_name, required = TRUE)
}

.usv_py <- local({
  mod <- NULL
  function() {
    if (is.null(mod)) {
      .use_python()
      mod <<- reticulate::import_from_path("usvdetect", system.file("python", package = "usvtools"), convert = TRUE)
    }
    mod
  }
})

#' Install the Python back end (run once per computer)
#'
#' Creates a Python virtual environment called "usvtools" with PyTorch (CPU version, or the CUDA
#' version if \code{gpu = TRUE}) and the other packages required. Installs Python first if needed.
#' Requires internet access (about 1 GB download).
#' @param gpu logical; install the NVIDIA GPU (CUDA) version of PyTorch.
#' @export
usv_install <- function(gpu = FALSE) {
  if (!reticulate::virtualenv_exists(.env_name)) {
    py <- tryCatch(reticulate::virtualenv_starter("3.9"), error = function(e) NULL)
    if (is.null(py)) {
      message("Instalando Python 3.11...")
      py <- reticulate::install_python(version = "3.11")
    }
    reticulate::virtualenv_create(.env_name, python = py)
  }
  idx <- if (gpu) "https://download.pytorch.org/whl/cu121" else "https://download.pytorch.org/whl/cpu"
  message("Instalando PyTorch (puede tardar varios minutos)...")
  reticulate::virtualenv_install(.env_name, c("torch", "torchvision"), pip_options = c("--index-url", idx))
  reticulate::virtualenv_install(.env_name, c("numpy", "scipy", "pandas", "soundfile"))
  message("Listo. Ahora instale los modelos con usv_install_models().")
  invisible(TRUE)
}

#' Install the model files
#'
#' Copies the model files (*_det.pt, *_sub.pt, *_call.pt) from a folder or a .zip file to
#' \code{usv_models_dir()}.
#' @param path folder or .zip file with the model files.
#' @export
usv_install_models <- function(path) {
  if (grepl("\\.zip$", path, ignore.case = TRUE)) {
    tmp <- file.path(tempdir(), "usv_models"); utils::unzip(path, exdir = tmp); path <- tmp
  }
  f <- list.files(path, pattern = "(_(det|sub|call)\\.pt|detector_liviano.*\\.(pt|json))$", full.names = TRUE, recursive = TRUE)
  if (!length(f)) stop("No se encontraron archivos de modelos (*_det.pt, *_sub.pt, *_call.pt) en ", path)
  d <- usv_models_dir(); dir.create(d, recursive = TRUE, showWarnings = FALSE)
  file.copy(f, d, overwrite = TRUE)
  message(length(f), " archivos de modelos copiados a ", d)
  invisible(d)
}

#' Check that the back end and the models are installed
#' @export
usv_check <- function() {
  ok <- TRUE
  py <- tryCatch(.usv_py(), error = function(e) { message("Python: ", conditionMessage(e)); NULL })
  if (is.null(py)) { message("x Python / PyTorch no disponible: ejecute usv_install()"); ok <- FALSE }
  else {
    message("v Python y PyTorch disponibles (", if (py$torch$cuda$is_available()) "GPU" else "CPU", ")")
    n <- length(py$find_model_sets(usv_models_dir()))
    if (n == 0) { message("x No hay modelos en ", usv_models_dir(), ": ejecute usv_install_models()"); ok <- FALSE }
    else message("v ", n, " conjuntos de modelos en ", usv_models_dir())
  }
  invisible(ok)
}
