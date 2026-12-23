# Set-up shared by the R notebooks: folders, comparison with the Python package, style of charts.
# Run a notebook from its own folder, as Jupyter and Visual Studio Code do.

suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
})
options(width = 120, scipen = 6)
options(repr.plot.width = 9, repr.plot.height = 4.2, repr.plot.res = 144)

# ------------------------------------------------------------------------------------ folders

# The repository: the closest folder above this one that contains scripts/ and notebooks/.
find_root <- function(folder = normalizePath(getwd())) {
  if (all(dir.exists(file.path(folder, c("scripts", "notebooks"))))) return(folder)
  if (dirname(folder) == folder) stop("run the notebook inside the repository")
  find_root(dirname(folder))
}

ROOT <- find_root()
CACHE <- file.path(ROOT, "data", "raw", "r")  # ignored by Git
dir.create(CACHE, recursive = TRUE, showWarnings = FALSE)

# Path of a file, downloaded the first time that it is asked for.
cached_download <- function(url, name) {
  path <- file.path(CACHE, name)
  if (!file.exists(path)) download.file(url, path, quiet = TRUE, mode = "wb")
  path
}

# ------------------------------------------------------------------------------------ comparison

# The JSON document printed by a Python script of this folder, or NULL if the script cannot run.
# The interpreter is the one in the PYTHON environment variable, or .venv in the repository, or
# python3 on the PATH.
python_json <- function(script) {
  venv <- file.path(ROOT, ".venv", c("bin/python", "Scripts/python.exe"))
  candidates <- c(Sys.getenv("PYTHON"), venv, Sys.which(c("python3", "python")))
  candidates <- candidates[nzchar(candidates) & file.exists(candidates)]
  if (length(candidates) == 0) {
    message("Python not found: comparison skipped")
    return(NULL)
  }
  output <- tempfile(fileext = ".json")  # a file, so that long numbers are never split
  on.exit(unlink(output))
  status <- suppressWarnings(system2(candidates[1], script, stdout = output, stderr = FALSE))
  if (status != 0 || !isTRUE(file.size(output) > 0)) {
    message("Python comparison skipped: ", script, " ended with status ", status)
    return(NULL)
  }
  fromJSON(output)
}

# Results of the two implementations side by side.
compare <- function(r, python, label = names(r)) {
  data.frame(
    quantity = label,
    R = signif(r, 10),
    Python = signif(python, 10),
    `abs. difference` = signif(abs(r - python), 3),
    check.names = FALSE,
    row.names = NULL
  )
}

# ------------------------------------------------------------------------------------ charts

# Style of the Python charts (charts/style.py, light mode): five hues in a fixed order, neutral inks
# for text and axes, horizontal grid lines only; title, subtitle and colour key above the plot, from
# its left edge.
COLORS <- c("#0a5f96", "#b25722", "#00826f", "#a2790d", "#7f4b8c")
INK <- c(
  title = "#162738", text = "#445566", grid = "#e3e8ec", axis = "#778594", context = "#b4bcc4"
)

text_style <- element_text(colour = INK[["text"]])
title_style <- element_text(face = "bold", size = 13, colour = INK[["title"]])
theme_set(
  theme_minimal(base_size = 11) +
    theme(
      text = text_style,
      axis.text = text_style,
      axis.title.x = element_text(hjust = 0),
      axis.line.x = element_line(colour = INK[["axis"]], linewidth = 0.4),
      panel.grid.minor = element_blank(),
      panel.grid.major.x = element_blank(),
      panel.grid.major.y = element_line(colour = INK[["grid"]], linewidth = 0.4),
      plot.title.position = "plot",
      plot.title = title_style,
      legend.position = "top",
      legend.justification = "left",
      legend.title = element_blank(),
      legend.text = element_text(margin = margin(r = 14)),
      legend.margin = margin(0, 0, 0, 0),
      plot.margin = margin(6, 12, 6, 6)
    )
)

# Numbers with the typographic minus sign, as in the Python charts.
minus <- function(text) sub("-", "\u2212", text, fixed = TRUE)
signed <- function(v, digits = 1) minus(sprintf(paste0("%+.", digits, "f"), v))
percent <- function(v) minus(paste0(v, "%"))
