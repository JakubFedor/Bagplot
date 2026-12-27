# Install and load required packages
if (!requireNamespace("devtools", quietly = TRUE)) {
  install.packages("devtools", repos = "http://cran.us.r-project.org")
}
devtools::install_github("DyckerhoffRainer/sphericalDepth")
library(sphericalDepth)
library(plotly)  # For plotting, assuming plotly for R is installed
library(rgl)     # Alternative 3D plotting
library(sf)      # For geographic data
library(rnaturalearth)  # For continent outlines

# Source the fun.r file (assuming it's in the same directory)
source("fun.r")

# Function to plot continent outlines on the sphere
plot_continent_outlines_on_sphere <- function(fig, c = NULL, r = NULL) {
  # Get world countries data
  world <- ne_countries(scale = "medium", returnclass = "sf")

  # Iterate through each country
  for (i in 1:nrow(world)) {
    geom <- st_geometry(world[i, ])

    # Handle polygons
    if (inherits(geom[[1]], "POLYGON") || inherits(geom[[1]], "MULTIPOLYGON")) {
      coords <- st_coordinates(geom)
      lons <- coords[, 1]
      lats <- coords[, 2]

      # Convert to Cartesian
      lat_rad <- lats * pi / 180
      lon_rad <- lons * pi / 180
      x <- cos(lat_rad) * cos(lon_rad)
      y <- cos(lat_rad) * sin(lon_rad)
      z <- sin(lat_rad)

      # Add to plotly figure (assuming fig is a plotly object)
      if (is.null(c) || is.null(r)) {
        fig <- fig %>% add_trace(
          type = "scatter3d",
          x = x, y = y, z = z,
          mode = "lines",
          line = list(color = "black", width = 1),
          showlegend = FALSE
        )
      } else {
        # For subplots, this would need adjustment
        fig <- fig %>% add_trace(
          type = "scatter3d",
          x = x, y = y, z = z,
          mode = "lines",
          line = list(color = "black", width = 1),
          showlegend = FALSE,
          xaxis = paste0("x", if(!is.null(c)) c else "", if(!is.null(r)) r else ""),
          yaxis = paste0("y", if(!is.null(c)) c else "", if(!is.null(r)) r else "")
        )
      }
    }
  }
  return(fig)
}

# Main bagplot function
bagplot <- function(data,
                    weights = NULL,
                    dist = "arc",
                    a = 0.99,
                    borderdist = "mean",
                    res = 500,
                    savefig = FALSE,
                    figname = "bagplot.pdf",
                    interactive = TRUE,
                    bagcol = "#3c7cdd",
                    loopcol = "#a8c5f0",
                    font = "Latin Modern Roman",
                    geo = FALSE) {

  data <- as.matrix(data)
  if (ncol(data) != 3L) stop("data must be a matrix or data frame with 3 columns (x, y, z).")

  data_x <- data[, 1]
  data_y <- data[, 2]
  data_z <- data[, 3]

  if (is.null(weights)) {
    weights <- rep(1, nrow(data))
  }
  weights <- as.numeric(weights)

  # Requires the sphericalDepth package, matching the original Python call
  if (!requireNamespace("sphericalDepth", quietly = TRUE)) {
    stop("Package 'sphericalDepth' is required.")
  }

  datadepth <- sphericalDepth::ahD(data, weights)
  borderdepth <- stats::median(datadepth)

  datadict <- list()
  for (key in unique(datadepth)) {
    datadict[[as.character(key)]] <- data[datadepth == key, , drop = FALSE]
  }

  max_depth_key <- as.character(max(datadepth))
  if (nrow(datadict[[max_depth_key]]) == 1L) {
    mid <- as.numeric(datadict[[max_depth_key]][1, ])
  } else {
    midmean <- colMeans(datadict[[max_depth_key]])
    mid <- midmean / sqrt(sum(midmean^2))
  }

  # Sphere grid
  phi <- seq(0, pi, length.out = res)
  theta <- seq(0, 2 * pi, length.out = res)

  phi_grid <- outer(phi, rep(1, length(theta)))   # res x res
  theta_grid <- outer(rep(1, length(phi)), theta) # res x res

  x_sphere <- sin(phi_grid) * cos(theta_grid)
  y_sphere <- sin(phi_grid) * sin(theta_grid)
  z_sphere <- cos(phi_grid)

  rotation_matrix <- ortho_matrix(mid)

  x_sphere_rotated <- rotation_matrix[1, 1] * x_sphere +
    rotation_matrix[1, 2] * y_sphere +
    rotation_matrix[1, 3] * z_sphere

  y_sphere_rotated <- rotation_matrix[2, 1] * x_sphere +
    rotation_matrix[2, 2] * y_sphere +
    rotation_matrix[2, 3] * z_sphere

  z_sphere_rotated <- rotation_matrix[3, 1] * x_sphere +
    rotation_matrix[3, 2] * y_sphere +
    rotation_matrix[3, 3] * z_sphere

  custom_colorscale <- list(
    list(0, "lightgrey"),
    list(0.5, loopcol),
    list(1, bagcol)
  )

  # Color the sphere based on bag membership
  surface_colors_data <- matrix(0, nrow = nrow(x_sphere), ncol = ncol(x_sphere))
  for (i in seq_len(nrow(x_sphere))) {
    x_vec <- x_sphere_rotated[i, ]
    y_vec <- y_sphere_rotated[i, ]
    z_vec <- z_sphere_rotated[i, ]
    coords <- cbind(x_vec, y_vec, z_vec)

    # This line mirrors the Python: ahD(data, weights, coords)
    dvals <- as.numeric(sphericalDepth::ahD(data, weights, coords))
    surface_colors_data[i, ] <- ifelse(dvals > borderdepth, 1, 0)
  }

  # Borders of the bag
  borders <- list()
  for (i in seq_len(nrow(x_sphere_rotated))) {
    idx <- which(surface_colors_data[, i] == 0)
    if (length(idx) > 0) {
      borders[[length(borders) + 1L]] <- c(idx[1] - 1L, i)
    }
  }

  middist <- matrix(NA_real_, nrow = nrow(x_sphere_rotated), ncol = ncol(x_sphere_rotated))
  for (i in seq_len(nrow(middist))) {
    for (j in seq_len(ncol(middist))) {
      p <- c(x_sphere_rotated[i, j], y_sphere_rotated[i, j], z_sphere_rotated[i, j])
      if (dist == "arc") {
        middist[i, j] <- arcdist(p, mid)
      } else if (dist == "cos") {
        middist[i, j] <- cosdist(p, mid)
      } else if (dist == "chord") {
        middist[i, j] <- chorddist(p, mid)
      } else {
        stop("Wrong format of dist")
      }
    }
  }

  if (borderdist == "max") {
    borderd <- max(vapply(borders, function(b) middist[b[1], b[2]], numeric(1)))
  } else if (borderdist == "mean") {
    borderd <- mean(vapply(borders, function(b) middist[b[1], b[2]], numeric(1)))
  } else {
    stop("borderdist must be 'max' or 'mean'")
  }

  if (dist == "arc") {
    factor <- arcMF(kappaarc(borderd), a)
  } else if (dist == "cos") {
    factor <- cosMF(kappacos(borderd), a)
  } else if (dist == "chord") {
    factor <- chordMF(kappachord(borderd), a)
  } else {
    stop("Wrong format of dist")
  }

  # Add loop region shading
  for (j in seq_len(ncol(surface_colors_data))) {
    border_j <- middist[borders[[j]][1], borders[[j]][2]]
    loopd <- factor * border_j
    for (i in seq_len(nrow(surface_colors_data))) {
      if (middist[i, j] > border_j && middist[i, j] <= loopd) {
        surface_colors_data[i, j] <- 0.5
      }
    }
  }

  if (geo) {
    warning("geo = TRUE is not implemented here without extra geographic data packages; plotting proceeds without country outlines.")
  }

  # Build Plotly figure
  fig <- plot_ly(
    type = "surface",
    x = x_sphere_rotated,
    y = y_sphere_rotated,
    z = z_sphere_rotated,
    surfacecolor = surface_colors_data,
    colorscale = custom_colorscale,
    cmin = 0,
    cmax = 1,
    showscale = FALSE,
    opacity = 1
  )

  for (k in seq_len(nrow(data))) {
    s <- generate_sphere_data(data[k, ], 0.005, 15, 15)
    fig <- fig %>% add_trace(
      type = "mesh3d",
      x = s$x, y = s$y, z = s$z,
      i = s$i, j = s$j, k = s$k,
      color = "black",
      opacity = 1,
      showlegend = FALSE
    )
  }

  mid_sphere <- generate_sphere_data(mid, 0.05, 15, 15)
  fig <- fig %>% add_trace(
    type = "mesh3d",
    x = mid_sphere$x, y = mid_sphere$y, z = mid_sphere$z,
    i = mid_sphere$i, j = mid_sphere$j, k = mid_sphere$k,
    color = "black",
    opacity = 1,
    showlegend = FALSE
  )

  fig <- fig %>% layout(
    title = "Bagplot",
    scene = list(
      xaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE, title = ""),
      yaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE, title = ""),
      zaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE, title = ""),
      bgcolor = "rgba(0,0,0,0)",
      aspectmode = "data",
      camera = list(
        center = list(x = 0, y = 0, z = 0),
        up = list(x = 0, y = 0, z = 1)
      )
    ),
    margin = list(l = 0, r = 0, b = 0, t = 50),
    font = list(family = font, size = 25)
  )

  if (interactive) {
    fig
  } else {
    # 6-view subplot variant, keeping same idea as Python
    fig_multi <- plot_ly()
    views <- list(
      list(eye = list(x = 0, y = 0, z = 1.25)),
      list(eye = list(x = 0, y = 0, z = -1.25)),
      list(eye = list(x = 0, y = 1.25, z = 0)),
      list(eye = list(x = 0, y = -1.25, z = 0)),
      list(eye = list(x = 1.25, y = 0, z = 0)),
      list(eye = list(x = -1.25, y = 0, z = 0))
    )

    for (v in seq_along(views)) {
      scene_fig <- plot_ly(
        type = "surface",
        x = x_sphere_rotated,
        y = y_sphere_rotated,
        z = z_sphere_rotated,
        surfacecolor = surface_colors_data,
        colorscale = custom_colorscale,
        cmin = 0,
        cmax = 1,
        showscale = FALSE,
        opacity = 1
      )

      for (k in seq_len(nrow(data))) {
        s <- generate_sphere_data(data[k, ], 0.005, 15, 15)
        scene_fig <- scene_fig %>% add_trace(
          type = "mesh3d",
          x = s$x, y = s$y, z = s$z,
          i = s$i, j = s$j, k = s$k,
          color = "black",
          opacity = 1,
          showlegend = FALSE
        )
      }

      mid_sphere <- generate_sphere_data(mid, 0.05, 15, 15)
      scene_fig <- scene_fig %>% add_trace(
        type = "mesh3d",
        x = mid_sphere$x, y = mid_sphere$y, z = mid_sphere$z,
        i = mid_sphere$i, j = mid_sphere$j, k = mid_sphere$k,
        color = "black",
        opacity = 1,
        showlegend = FALSE
      )

      scene_fig <- scene_fig %>% layout(
        scene = list(
          xaxis = list(visible = FALSE),
          yaxis = list(visible = FALSE),
          zaxis = list(visible = FALSE),
          bgcolor = "rgba(0,0,0,0)",
          aspectmode = "cube",
          camera = views[[v]]
        )
      )

      fig_multi <- fig_multi %>% subplot(scene_fig, nrows = 2, margin = 0.05)
    }

    fig_multi %>% layout(
      title = "Bagplot from different views",
      showlegend = FALSE,
      font = list(family = font, size = 25)
    )
  }
}
# Note: The ortho_matrix function needs to be defined in fun.r
