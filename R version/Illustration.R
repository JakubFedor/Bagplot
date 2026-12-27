# R equivalent of "Python version/Ilustration.ipynb" (one section per notebook cell).
# Run with the working directory set to the "R version" folder.

required_packages <- c("plotly", "movMF")
for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg)
  }
}
library(plotly)
library(movMF)
setwd("C:/Users/jokab/OneDrive/Počítač/Bagplot/R version")
source("fun.r")
source("bagplot.r")
source("outlierscount.r")

# Cell 2: latitude/longitude (degrees) -> (x, y, z) on a sphere of the given radius
lat_lon_to_xyz <- function(latitude, longitude, radius = 1) {
  lat_rad <- latitude * pi / 180
  lon_rad <- longitude * pi / 180
  x <- radius * cos(lat_rad) * cos(lon_rad)
  y <- radius * cos(lat_rad) * sin(lon_rad)
  z <- radius * sin(lat_rad)
  c(x, y, z)
}

# Cell 4: fun.arcMF(fun.kappaarc(2))
arcMF(kappaarc(2))

# Cell 5: scipy.stats.vonmises_fisher.rvs(mu=(0,0,1), kappa=2, size=1000, random_state=1)
# movMF::rmovMF() takes theta = kappa * mu (the random numbers differ from scipy's).
set.seed(1)
dataset <- rmovMF(1000, theta = 2 * c(0, 0, 1))

# Cell 6: bagplot(dataset, savefig=False, interactive=False, borderdist="mean")
bagplot(dataset, savefig = FALSE, interactive = FALSE, borderdist = "mean")


# Cells 7-8: static figures (need reticulate + kaleido and the 'png' package, see bagplot.r)
# reticulate::use_python("C:/Users/jokab/OneDrive/Počítač/Bagplot/Python version")
bagplot(dataset, savefig = TRUE, interactive = FALSE, borderdist = "mean", figname = "meannogeo.pdf")
bagplot(dataset, savefig = TRUE, interactive = FALSE, borderdist = "max", figname = "maxnogeo.pdf")

# Cell 9: read world city data (the csv lives next to the Python notebook)
cities_file <- if (file.exists("worldcities.csv")) "worldcities.csv" else file.path("..", "Python version", "worldcities.csv")
cities <- read.csv(cities_file)

# Cell 10: cities with at least one million inhabitants, converted to xyz coordinates
overmil <- cities[!is.na(cities$population) & cities$population >= 1000000, ]
overmilcoords <- t(mapply(lat_lon_to_xyz, overmil$lat, overmil$lng))

# Cells 11-12: geographic bagplots with country outlines
bagplot(overmilcoords, savefig = FALSE, interactive = FALSE, geo = TRUE, borderdist = "mean", figname = "meangeo.pdf")
bagplot(overmilcoords, savefig = FALSE, interactive = FALSE, geo = TRUE, borderdist = "max", figname = "maxgeo.pdf")
