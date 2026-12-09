# usvtools: interface to detect and classify 50-kHz USVs
library(shiny)
choose_files <- usvtools:::.choose_files
choose_dir <- usvtools:::.choose_dir

ui <- fluidPage(
  tags$head(tags$style(HTML("
    body { font-size: 15px; } .step { background: #f6f8fa; border-radius: 8px; padding: 12px 16px; margin-bottom: 14px; }
    .step h4 { margin-top: 0; } .muted { color: #666; font-size: 13px; } #go { font-size: 18px; padding: 8px 30px; }
    pre { max-height: 220px; overflow-y: auto; }"))),
  titlePanel("Detección y clasificación de vocalizaciones ultrasónicas de 50 kHz"),
  fluidRow(
    column(5,
      div(class = "step", h4("1. Grabaciones"),
          actionButton("pick_files", "Escoger archivos...", icon = icon("file-audio")),
          actionButton("pick_folder", "Escoger una carpeta...", icon = icon("folder-open")),
          checkboxInput("recursive", "Incluir subcarpetas", FALSE),
          actionButton("clear", "Quitar todo", class = "btn-sm"),
          p(class = "muted", "Grabaciones wav, flac o aiff, idealmente a 250 kHz."),
          checkboxInput("resample", "Ajustar automáticamente las grabaciones que no estén a 250 kHz (remuestrear; mínimo 150 kHz)", TRUE),
          selectInput("channel", "Canal a usar en grabaciones de varios canales", c("1" = "1", "2" = "2", "3" = "3", "4" = "4", "promedio de los canales" = "mean"), "1", width = "320px")),
      div(class = "step", h4("2. Carpeta donde guardar los resultados"),
          actionButton("pick_out", "Escoger carpeta...", icon = icon("folder")),
          verbatimTextOutput("out_dir", placeholder = TRUE)),
      div(class = "step", h4("3. Opciones"),
          radioButtons("task", "Análisis",
                       c("Detectar y clasificar en subtipos" = "classify",
                         "Solo detectar (contar VUS sin subtipos; mucho más rápido)" = "detect")),
          radioButtons("what", "Resultados",
                       c("Solo las anotaciones (tablas de selección de Raven)" = "ann",
                         "Anotaciones y resumen por grabación (VUS por subtipo y por minuto)" = "sum"), selected = "sum"),
          conditionalPanel("input.task == 'classify'", radioButtons("mode", "Modelo de clasificación",
                       c("Preciso (4 modelos; recomendado)" = "accurate", "Rápido (1 modelo; unas 4 veces más rápido)" = "fast"))),
          numericInput("max_min", "Analizar solo los primeros ... minutos de cada grabación (0 = toda la grabación)", 0, min = 0, step = 1)),
      actionButton("go", "Analizar", class = "btn-primary", icon = icon("play"))
    ),
    column(7,
      h4(textOutput("n_files")),
      div(style = "overflow-x: auto;", tableOutput("files_tbl")),
      uiOutput("status"),
      div(style = "overflow-x: auto;", tableOutput("summary_tbl"))
    )
  )
)

server <- function(input, output, session) {
  f0 <- getShinyOption("usv_files"); o0 <- getShinyOption("usv_out")
  rv <- reactiveValues(files = if (length(f0)) normalizePath(f0, winslash = "/") else character(0),
                       out = if (length(o0)) o0 else NA_character_, summary = NULL, msg = NULL)
  session$onSessionEnded(function() stopApp())
  add <- function(f) {
    f <- f[!is.na(f) & grepl("\\.(wav|flac|aif|aiff|w64|rf64)$", f, ignore.case = TRUE)]
    rv$files <- unique(c(rv$files, normalizePath(f, winslash = "/")))
  }
  observeEvent(input$pick_files, add(choose_files()))
  observeEvent(input$pick_folder, {
    d <- choose_dir("Seleccione la carpeta con las grabaciones")
    if (!is.na(d)) add(list.files(d, pattern = "\\.(wav|flac|aif|aiff|w64|rf64)$", ignore.case = TRUE, full.names = TRUE, recursive = input$recursive))
  })
  observeEvent(input$clear, { rv$files <- character(0); rv$summary <- NULL; rv$msg <- NULL })
  observeEvent(input$pick_out, { d <- choose_dir("Seleccione la carpeta de resultados"); if (!is.na(d)) rv$out <- d })
  output$out_dir <- renderText(if (is.na(rv$out)) "(sin escoger)" else rv$out)
  output$n_files <- renderText(sprintf("Grabaciones escogidas: %d", length(rv$files)))
  output$files_tbl <- renderTable({
    if (!length(rv$files)) return(NULL)
    n <- length(rv$files); k <- utils::head(seq_len(n), 15)
    d <- data.frame(Archivo = basename(rv$files[k]), Carpeta = dirname(rv$files[k]),
                    `Tamaño (MB)` = round(file.size(rv$files[k]) / 1e6), check.names = FALSE)
    if (n > 15) d <- rbind(d, data.frame(Archivo = sprintf("... y %d más", n - 15), Carpeta = "", `Tamaño (MB)` = NA, check.names = FALSE))
    d
  }, striped = TRUE, na = "")

  observeEvent(input$go, {
    if (!length(rv$files)) { showNotification("Escoja primero las grabaciones", type = "error"); return() }
    if (is.na(rv$out)) { showNotification("Escoja la carpeta donde guardar los resultados", type = "error"); return() }
    rv$summary <- NULL; rv$msg <- NULL
    t0 <- Sys.time()
    res <- withProgress(message = "Preparando...", value = 0, {
      tryCatch(usvtools::usv_detect(rv$files, rv$out, summary = input$what == "sum", classify = input$task == "classify", mode = input$mode,
                                    max_minutes = if (isTRUE(input$max_min > 0)) input$max_min else NULL,
                                    resample = isTRUE(input$resample), channel = input$channel,
                                    progress = function(i, n, msg) setProgress(value = i / max(n, 1), message = msg)),
               error = function(e) e)
    })
    if (inherits(res, "error")) {
      rv$msg <- div(class = "alert alert-danger", strong("Error: "), conditionMessage(res)); return()
    }
    mins <- round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1)
    err <- res$errors
    rv$msg <- div(class = "alert alert-success",
                  strong(sprintf("Listo: %d de %d grabaciones analizadas en %s min.", res$n_ok, res$n_files, mins)),
                  br(), "Resultados en: ", code(rv$out),
                  if (length(err)) div(class = "text-danger", sprintf("%d grabaciones con error (ver errors.csv): %s", length(err),
                                       paste(vapply(err, function(e) e$archivo, ""), collapse = ", "))),
                  br(), actionButton("open_out", "Abrir la carpeta de resultados", icon = icon("folder-open")))
    if (!is.null(res$counts)) rv$summary <- utils::read.csv(res$counts, check.names = FALSE)
  })
  observeEvent(input$open_out, {
    if (.Platform$OS.type == "windows") shell.exec(rv$out) else utils::browseURL(rv$out)
  })
  output$status <- renderUI(rv$msg)
  output$summary_tbl <- renderTable(rv$summary, digits = 0, striped = TRUE)
}

shinyApp(ui, server)
