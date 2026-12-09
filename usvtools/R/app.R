#' Point-and-click interface
#'
#' Opens the interface in the web browser: choose recordings (files or a whole folder), the output folder
#' and the type of results, then press "Analizar".
#' @param files optional recordings already selected when the interface opens.
#' @param out_dir optional output folder already selected.
#' @param launch.browser open the browser automatically.
#' @param port port of the local web server (NULL = random).
#' @export
usv_app <- function(files = NULL, out_dir = NULL, launch.browser = TRUE, port = NULL) {
  shiny::shinyOptions(usv_files = files, usv_out = out_dir)
  shiny::runApp(system.file("app", package = "usvtools"), launch.browser = launch.browser, port = port)
}

#' Create a desktop shortcut that opens the interface (Windows)
#' @export
usv_create_shortcut <- function() {
  desk <- file.path(Sys.getenv("USERPROFILE", path.expand("~")), "Desktop")
  if (!dir.exists(desk)) desk <- file.path(path.expand("~"), "Desktop")
  rs <- normalizePath(file.path(R.home("bin"), if (.Platform$OS.type == "windows") "Rscript.exe" else "Rscript"), mustWork = FALSE)
  if (.Platform$OS.type == "windows") {
    f <- file.path(desk, "Analizar VUS.bat")
    writeLines(c("@echo off", "title Analizar VUS (no cierre esta ventana mientras usa el programa)",
                 sprintf('"%s" -e "usvtools::usv_app()"', rs)), f)
  } else {
    f <- file.path(desk, "analizar_vus.sh")
    writeLines(c("#!/bin/sh", sprintf('"%s" -e "usvtools::usv_app()"', rs)), f); Sys.chmod(f, "755")
  }
  message("Acceso directo creado: ", f)
  invisible(f)
}

# native file / folder dialogs (the app runs on the same computer)
.choose_files <- function() {
  if (.Platform$OS.type == "windows")
    return(utils::choose.files(caption = "Seleccione las grabaciones", multi = TRUE,
                               filters = rbind(c("Audio (*.wav, *.flac, *.aiff)", "*.wav;*.flac;*.aif;*.aiff;*.WAV;*.FLAC;*.AIF;*.AIFF"), c("Todos", "*.*"))))
  tcltk::tk_choose.files(caption = "Seleccione las grabaciones", multi = TRUE,
                         filters = matrix(c("Audio", ".wav .flac .aif .aiff .WAV .FLAC .AIF .AIFF"), 1))
}
.choose_dir <- function(caption) {
  if (.Platform$OS.type == "windows") return(utils::choose.dir(caption = caption))
  d <- tcltk::tk_choose.dir(caption = caption); if (is.na(d) || !nzchar(d)) NA_character_ else d
}
