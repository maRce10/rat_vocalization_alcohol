#' Detect and classify 50-kHz USVs in recordings
#'
#' Applies the detection and classification models to each recording (wav, flac or aiff; ideally 250 kHz) and writes,
#' in \code{out_dir}, one Raven selection table per recording (\code{<name>.Table.1.selections.txt},
#' one row per USV with its subtype) and \code{all_calls.csv} (all recordings together).
#' If \code{summary = TRUE} it also writes \code{subtype_counts.csv} and \code{subtype_proportions.csv}
#' (number and proportion of USVs of each subtype per recording).
#'
#' @param files paths of the recordings, or a folder (all wav / flac files inside it are analyzed).
#' @param out_dir output folder.
#' @param summary logical; also write the per-recording summary (calls per subtype, calls per minute).
#' @param classify logical; FALSE = detection only (fast light detector of whole calls, no subtypes;
#'   the summary is then call_counts.csv).
#' @param mode "accurate" (ensemble of all models, best performance) or "fast" (one model, about 4 times faster).
#' @param recursive logical; when \code{files} is a folder, include its subfolders.
#' @param max_minutes analyze only the first minutes of each recording (NULL = whole recording).
#' @param resample logical; recordings at other sampling rates (>= 150 kHz) are resampled to 250 kHz before
#'   the analysis (listed in \code{ajustes_de_formato.csv}). If FALSE, they are skipped with an error. Below 230 kHz
#'   part of the 30-115 kHz band used by the models is missing and some high-pitched calls can be lost.
#' @param channel channel used in multichannel recordings: a number (1 = first) or \code{"mean"} (average of all
#'   channels). Mono recordings are always read as they are.
#' @param progress optional function(i, n, message) called to report progress.
#' @return invisibly, a list with the output paths, the number of recordings analyzed and any errors.
#' @export
usv_detect <- function(files, out_dir, summary = TRUE, classify = TRUE, mode = c("accurate", "fast"), recursive = FALSE,
                       max_minutes = NULL, resample = TRUE, channel = 1, progress = NULL) {
  mode <- match.arg(mode)
  if (length(files) == 1 && dir.exists(files))
    files <- list.files(files, pattern = "\\.(wav|flac|aif|aiff|w64|rf64)$", ignore.case = TRUE, full.names = TRUE, recursive = recursive)
  files <- normalizePath(files, winslash = "/", mustWork = TRUE)
  if (!length(files)) stop("No hay grabaciones (wav, flac o aiff) para analizar")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  if (is.null(progress)) progress <- function(i, n, msg) message(msg)
  py <- .usv_py()
  res <- py$run(files = as.list(files), out_dir = normalizePath(out_dir, winslash = "/"), model_dir = usv_models_dir(),
                summary = summary, combined = TRUE, classify = classify, n_models = if (mode == "fast") 1L else NULL,
                max_seconds = if (!is.null(max_minutes) && max_minutes > 0) max_minutes * 60 else NULL,
                resample = resample, channel = if (identical(channel, "mean")) "mean" else as.integer(channel),
                progress = progress)
  invisible(res)
}

#' Convert recordings to the format used by the models
#'
#' Writes copies of the recordings as 250 kHz, mono, 16-bit FLAC files in \code{out_dir} (e.g. to check them in
#' Raven), plus \code{conversion.csv} with the original format of each file. The originals are not modified.
#' @param files paths of the recordings, or a folder.
#' @param out_dir output folder (must be different from the folder of the originals).
#' @param channel channel used in multichannel recordings (number or \code{"mean"}).
#' @param recursive logical; when \code{files} is a folder, include its subfolders.
#' @return invisibly, a data frame with one row per recording.
#' @export
usv_convert <- function(files, out_dir, channel = 1, recursive = FALSE) {
  if (length(files) == 1 && dir.exists(files))
    files <- list.files(files, pattern = "\\.(wav|flac|aif|aiff|w64|rf64)$", ignore.case = TRUE, full.names = TRUE, recursive = recursive)
  files <- normalizePath(files, winslash = "/", mustWork = TRUE)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  res <- .usv_py()$convert(files = as.list(files), out_dir = normalizePath(out_dir, winslash = "/"),
                           channel = if (identical(channel, "mean")) "mean" else as.integer(channel))
  invisible(res)
}
