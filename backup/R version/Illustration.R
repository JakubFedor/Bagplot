required_packages <- c("plotly", "Directional", "sphericalDepth")
for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg)
  }
}
library(plotly)
library(sphericalDepth)
library(movMF)
setwd('C:/Users/jokab/OneDrive/Počítač/Bagplot/R version')
source("fun.R")
source("bagplot.R")
source("outlierscount.R")

# -------------------------------------------------------------------
# Notebook-equivalent steps
# -------------------------------------------------------------------
# Step 1: from the Python notebook - import scipy, bagplot, pandas, math
# In R we use the functions above directly; no pandas needed.

# Step 2: latitude/longitude to xyz
lat_lon_to_xyz <- function(latitude, longitude, radius = 1) {
  lat_rad <- deg2rad(latitude)
  lon_rad <- deg2rad(longitude)
  x <- radius * cos(lat_rad) * cos(lon_rad)
  y <- radius * cos(lat_rad) * sin(lon_rad)
  z <- radius * sin(lat_rad)
  c(x, y, z)
}


# Step 5: generate a sample from a von Mises-Fisher distribution
# Equivalent to scipy.stats.vonmises_fisher.rvs(mu=(0,0,1), kappa=2, size=1000, random_state=1)
# Directional::rvmf uses mean direction mu and concentration kappa.
set.seed(1)
dataset <-rmovMF(50, theta = c(1, 0, 0), 1)

# Step 6: bagplot(dataset, savefig=FALSE, interactive=FALSE, borderdist="mean")
fig_mean <- bagplot(dataset, savefig = FALSE, interactive = TRUE, borderdist = "mean")
fig_mean

u <- seq(0, 2 * pi, length.out = 80)
v <- seq(0, pi, length.out = 40)

x1 <- outer(cos(u), sin(v))
y1 <- outer(sin(u), sin(v))
z1 <- outer(rep(1, length(u)), cos(v))

fig<-plot_ly(
  x = ~x1,
  y = ~y1,
  z = ~z1,
  type = "surface",
  colorscale = list(c(0, 1), c("skyblue", "steelblue"))
) |>
  layout(
    scene = list(
      xaxis = list(title = "X"),
      yaxis = list(title = "Y"),
      zaxis = list(title = "Z"),
      aspectmode = "data"
    )
  )
fig<-plotly_empty()
for (k in seq_len(nrow(dataset))) {
  s <- generate_sphere_data(dataset[k, ], 0.005, 15, 15)
  fig <- add_trace(
    p = fig,
    type = "surface",
    x = s$x, y = s$y, z = s$z,
    i = s$i, j = s$j, k = s$k,
    color = "#000000",
    opacity = 1,
    showlegend = FALSE
  )
}


s <- generate_sphere_data(c(1, 0, 0), 0.05, 500, 500)

fig <- plot_ly(
  type = "surface",
  x = s$x, y = s$y, z = s$z,
  i = s$i, j = s$j, k = s$k,
  color = "black"
)


fig
# Step 7: bagplot(dataset, savefig=TRUE, interactive=FALSE, borderdist="mean", figname="meannogeo.pdf")
# Uncomment if you have plotly::orca installed and want to save static output.
# bagplot(dataset, savefig = TRUE, interactive = FALSE, borderdist = "mean", figname = "meannogeo.pdf")

# Step 8: bagplot(dataset, savefig=TRUE, interactive=FALSE, borderdist="max", figname="maxnogeo.pdf")
# bagplot(dataset, savefig = TRUE, interactive = FALSE, borderdist = "max", figname = "maxnogeo.pdf")

# Step 9: read world city data
cities <- read.csv(file.path(".", "worldcities.csv"))

# Step 10: subset large cities and convert to xyz coordinates
overmil <- subset(cities, population >= 1000000)
overmil_coords <- lapply(seq_len(nrow(overmil)), function(i) {
  lat_lon_to_xyz(overmil$lat[i], overmil$lng[i])
})
overmil_coords <- do.call(rbind, overmil_coords)

# Step 11: bagplot(overmilcoords, savefig=TRUE, interactive=FALSE, geo=TRUE, borderdist="mean", figname="meangeo.pdf")
# geo = TRUE requires country outline overlay. The core geometry is supported, but the world-boundary
# overlay is intentionally omitted here to keep the script plotly-only and dependency-light.
# bagplot(overmil_coords, savefig = TRUE, interactive = FALSE, geo = TRUE, borderdist = "mean", figname = "meangeo.pdf")

# Step 12: bagplot(overmilcoords, savefig=TRUE, interactive=FALSE, geo=TRUE, borderdist="max", figname="maxgeo.pdf")
# bagplot(overmil_coords, savefig = TRUE, interactive = FALSE, geo = TRUE, borderdist = "max", figname = "maxgeo.pdf")

# -------------------------------------------------------------------
# End of notebook equivalent
# -------------------------------------------------------------------
