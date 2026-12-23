# R packages used by the notebooks in this folder (R 4.2 or later).
# Run once from the repository root:  Rscript notebooks/r_crosschecks/install_packages.R
packages <- c("IRkernel", "ggplot2", "jsonlite", "tseries", "urca")
missing <- setdiff(packages, rownames(installed.packages()))
if (length(missing) > 0) install.packages(missing, repos = "https://cloud.r-project.org")

# Register the R kernel for Jupyter and Visual Studio Code. This needs Jupyter on the PATH: activate
# the .venv of the project first.
IRkernel::installspec(name = "ir", displayname = "R")
