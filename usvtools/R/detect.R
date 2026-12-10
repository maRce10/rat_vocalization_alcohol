.usv_list <- function(files, recursive = FALSE) {
  if (length(files) == 1 && dir.exists(files)) {
    files <- list.files(files, pattern = "\\.(wav|flac|aif|aiff|w64|rf64)$", ignore.case = TRUE, full.names = TRUE, recursive = recursive)
    files <- files[!grepl("/convertidas_250kHz/", files, fixed = TRUE)]   # copies made by usv_homogenize() are found from their originals
  }
  files <- normalizePath(files, winslash = "/", mustWork = TRUE)
  if (!length(files)) stop("No hay grabaciones (wav, flac o aiff)")
  files
}

#' Check the sampling rate of the recordings
#'
#' The models were trained with recordings at 250 kHz and only analyze recordings at that sampling rate. This lists
#' each recording with its status: \code{listo} (250 kHz; recordings with several channels are analyzed with the
#' first channel), \code{convertido} (a 250-kHz copy made by \code{usv_homogenize()} exists and is analyzed instead),
#' \code{convertir} (must be homogenized with \code{usv_homogenize()}) or \code{no_se_puede} (below 150 kHz or
#' unreadable; \code{motivo} says why).
#' @param files paths of the recordings, or a folder.
#' @param recursive logical; when \code{files} is a folder, include its subfolders.
#' @return a data frame with one row per recording (original, frecuencia_Hz, canales, estado, analizar, motivo).
#' @export
usv_check_format <- function(files, recursive = FALSE) {
  .usv_py()$check_files(files = as.list(.usv_list(files, recursive)), channel = 1L)
}

#' Homogenize recordings to 250 kHz
#'
#' Writes a 250-kHz copy (first channel, 16-bit FLAC) of every recording that is not at 250 kHz, in a subfolder
#' \code{convertidas_250kHz} next to each original, with a \code{conversion.csv}. The originals are not modified and
#' recordings already at 250 kHz are not copied. \code{usv_detect()} then analyzes the copies automatically.
#' @inheritParams usv_check_format
#' @param progress optional function(i, n, message) called to report progress.
#' @return invisibly, the result of \code{usv_check_format()} after converting.
#' @export
usv_homogenize <- function(files, recursive = FALSE, progress = NULL) {
  if (is.null(progress)) progress <- function(i, n, msg) message(msg)
  invisible(.usv_py()$homogenize(files = as.list(.usv_list(files, recursive)), channel = 1L, progress = progress))
}

#' Detect, count and classify rat USVs in recordings
#'
#' Applies the models to each recording (wav, flac or aiff at 250 kHz) and writes the results in \code{out_dir}:
#' one Raven selection table per recording and analysis (one row per USV; only the header if there are none),
#' \code{all_calls.csv} and, if \code{summary = TRUE}, the per-recording summary. 22-kHz outputs carry the suffix 22kHz
#' (\code{<name>.22kHz.Table.1.selections.txt}, \code{all_calls_22kHz.csv}, \code{call_counts_22kHz.csv}).
#' Only recordings at 250 kHz are analyzed: if any recording is at another sampling rate, nothing is analyzed and
#' you are asked to run \code{usv_homogenize()} first (copies already made by it are used automatically).
#' In recordings with several channels the first channel is analyzed.
#'
#' @param files paths of the recordings, or a folder.
#' @param out_dir output folder.
#' @param analysis one of \code{"classify50"} (detect 50-kHz USVs and classify them into subtypes; summary
#'   \code{subtype_counts.csv} and \code{subtype_proportions.csv}), \code{"count50"} (count 50-kHz USVs with the fast light
#'   detector; \code{call_counts.csv}), \code{"count22"} (count 22-kHz USVs; \code{call_counts_22kHz.csv}),
#'   \code{"count50_22"} (count both) or \code{"classify50_count22"} (classify 50-kHz USVs and count 22-kHz USVs). When both
#'   call types are analyzed, \code{resumen_50_y_22kHz.csv} gives the 50- and 22-kHz USVs per recording and per minute.
#' @param bedding logical; whether the recordings have bedding. The 22-kHz counter performs poorly with bedding (validated
#'   only without bedding: F1 = 0.85; 0.27 with bedding): with a 22-kHz analysis and \code{bedding = TRUE} a warning is
#'   given and also written to \code{ADVERTENCIA_22kHz.txt}.
#' @param summary logical; also write the per-recording summary (calls per minute and, when classifying, per subtype).
#' @param mode classification model: "accurate" (ensemble of all models, best performance) or "fast" (one model, about
#'   4 times faster). Not used for counting.
#' @param recursive logical; when \code{files} is a folder, include its subfolders.
#' @param max_minutes analyze only the first minutes of each recording (NULL = whole recording).
#' @param progress optional function(i, n, message) called to report progress.
#' @return invisibly, a list with the result of each analysis step (\code{stages}), the number of recordings analyzed,
#'   any errors, the bedding warning (if any) and the path of the main summary (\code{counts}).
#' @export
usv_detect <- function(files, out_dir, analysis = c("classify50", "count50", "count22", "count50_22", "classify50_count22"),
                       bedding = FALSE, summary = TRUE, mode = c("accurate", "fast"), recursive = FALSE, max_minutes = NULL,
                       progress = NULL) {
  analysis <- match.arg(analysis); mode <- match.arg(mode)
  chk <- usv_check_format(files, recursive)
  bad <- chk[chk$estado == "no_se_puede", ]; conv <- chk[chk$estado == "convertir", ]
  if (nrow(bad)) stop(sprintf("%d grabaciones no se pueden analizar (quítelas):\n%s", nrow(bad),
                              paste0("  ", basename(bad$original), ": ", bad$motivo, collapse = "\n")), call. = FALSE)
  if (nrow(conv)) stop(sprintf(paste0("%d de %d grabaciones no están a 250 kHz (%s). Los modelos solo analizan grabaciones a 250 kHz: ",
                                      "homogeneícelas primero con usv_homogenize() (guarda copias a 250 kHz en subcarpetas ",
                                      "convertidas_250kHz; los originales no se modifican)."),
                               nrow(conv), nrow(chk), paste(utils::head(basename(conv$original), 5), collapse = ", ")), call. = FALSE)
  if (isTRUE(bedding) && grepl("22", analysis))
    warning("precaución: el contador de VUS de 22 kHz tiene un desempeño pobre en grabaciones con burucha (solo se validó sin ",
            "burucha: F1 = 0.85; con burucha 0.27). Esos conteos no son confiables: revise las detecciones en Raven.", call. = FALSE)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  if (is.null(progress)) progress <- function(i, n, msg) message(msg)
  chk <- chk[order(chk$original == chk$analizar), ]        # an original and its 250-kHz copy both given -> analyzed once,
  keep <- !duplicated(chk$analizar)                       # named after the original
  # outputs are named after the originals
  res <- .usv_py()$analyze(files = as.list(chk$analizar[keep]), originals = as.list(chk$original[keep]),
                           out_dir = normalizePath(out_dir, winslash = "/"), model_dir = usv_models_dir(),
                           analysis = analysis, bedding = isTRUE(bedding), summary = summary,
                           n_models = if (mode == "fast") 1L else NULL,
                           max_seconds = if (!is.null(max_minutes) && max_minutes > 0) max_minutes * 60 else NULL,
                           channel = 1L, progress = progress)
  invisible(res)
}

#' Convert recordings to the format used by the models
#'
#' Writes copies of all the recordings as 250 kHz, mono, 16-bit FLAC files in one folder, \code{out_dir} (e.g. to check them in
#' Raven; to prepare recordings for the analysis use \code{usv_homogenize()}), plus \code{conversion.csv} with the original format of each file. The originals are not modified.
#' @param files paths of the recordings, or a folder.
#' @param out_dir output folder (must be different from the folder of the originals).
#' @param channel channel used in multichannel recordings (number or \code{"mean"}).
#' @param recursive logical; when \code{files} is a folder, include its subfolders.
#' @return invisibly, a data frame with one row per recording.
#' @export
usv_convert <- function(files, out_dir, channel = 1, recursive = FALSE) {
  files <- .usv_list(files, recursive)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  res <- .usv_py()$convert(files = as.list(files), out_dir = normalizePath(out_dir, winslash = "/"),
                           channel = if (identical(channel, "mean")) "mean" else as.integer(channel))
  invisible(res)
}
