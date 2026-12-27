# R translation of "Python version/bagplot.py".
# Same arguments, same computation (see bag_geometry() in fun.r) and the same four
# plotting branches as the Python version:
#   interactive = TRUE                      -> one interactive sphere (savefig is ignored)
#   interactive = FALSE, savefig = FALSE    -> 2 x 3 grid of views in one figure
#   interactive = FALSE, savefig = TRUE     -> six PNG views combined into `figname`
#   geo = TRUE                              -> country outlines added, views centred on continents

library(plotly)
source("fun.r")

# Country outlines are downloaded from the same GeoJSON file as in the Python version.
# They are parsed once per session and cached (the Python version re-downloads them for
# every subplot).
.outline_cache <- new.env(parent = emptyenv())

country_outlines_xyz <- function() {
  if (!is.null(.outline_cache$xyz)) {
    return(.outline_cache$xyz)
  }
  if (!requireNamespace("sf", quietly = TRUE)) {
    stop("geo = TRUE needs the 'sf' package to read the country outlines: install.packages('sf')")
  }
  # 1. Acquire GeoJSON data for country boundaries (which implicitly define continent outlines)
  url <- "https://raw.githubusercontent.com/datasets/geo-countries/main/data/countries.geojson"
  tmp <- tempfile(fileext = ".geojson")
  utils::download.file(url, tmp, mode = "wb", quiet = TRUE)
  world <- sf::st_read(tmp, quiet = TRUE)
  unlink(tmp)

  # 2. Iterate through each country's geometry to extract the exterior boundary coordinates
  parts <- list()
  for (geometry in sf::st_geometry(world)) {
    if (inherits(geometry, "POLYGON")) {
      exteriors <- list(geometry[[1]])
    } else if (inherits(geometry, "MULTIPOLYGON")) {
      exteriors <- lapply(unclass(geometry), function(poly) poly[[1]])
    } else {
      next # skip other geometry types
    }
    for (exterior_coords in exteriors) {
      lons <- exterior_coords[, 1]
      lats <- exterior_coords[, 2]
      # 3. Convert geographic (lat, lon) to Cartesian (x, y, z) for a unit sphere
      lat_rad <- lats * pi / 180
      lon_rad <- lons * pi / 180
      parts[[length(parts) + 1L]] <- cbind(cos(lat_rad) * cos(lon_rad),
                                           cos(lat_rad) * sin(lon_rad),
                                           sin(lat_rad))
      # NA row separates the individual outlines inside one plotly line trace
      parts[[length(parts) + 1L]] <- matrix(NA_real_, nrow = 1, ncol = 3)
    }
  }
  xyz <- do.call(rbind, parts)
  .outline_cache$xyz <- xyz
  xyz
}

# Plots country outlines on an existing plotly 3D figure representing a unit sphere.
# `scene` is the scene the outlines belong to ("scene", "scene2", ...) - the equivalent
# of the row/col arguments of the Python version when drawing into a grid of subplots.
plot_continent_outlines_on_sphere <- function(fig, scene = NULL) {
  xyz <- country_outlines_xyz()
  # 4. Add the outlines as one 3D line trace (NA gaps split the individual countries)
  args <- list(
    p = fig, type = "scatter3d", mode = "lines",
    x = xyz[, 1], y = xyz[, 2], z = xyz[, 3],
    line = list(color = "black", width = 1),
    hoverinfo = "skip", showlegend = FALSE
  )
  if (!is.null(scene)) args$scene <- scene
  do.call(add_trace, args)
}

# One mesh3d trace containing a small sphere around every row of `centers`
# (same vertices/faces as generate_sphere_data(), merged into one trace instead of
# one trace per point, which the Python version does).
spheres_mesh <- function(centers, radius, segments_theta = 15L, segments_phi = 15L) {
  centers <- as.matrix(centers)
  parts <- lapply(seq_len(nrow(centers)), function(k) generate_sphere_data(centers[k, ], radius, segments_theta, segments_phi))
  # Shift each sphere's 0-based vertex indices so all spheres share a single flat vertex array
  n_vertices <- length(parts[[1]]$x)
  offsets <- (seq_along(parts) - 1L) * n_vertices
  list(
    x = unlist(lapply(parts, `[[`, "x")),
    y = unlist(lapply(parts, `[[`, "y")),
    z = unlist(lapply(parts, `[[`, "z")),
    i = unlist(Map(function(s, o) s$i + o, parts, offsets)),
    j = unlist(Map(function(s, o) s$j + o, parts, offsets)),
    k = unlist(Map(function(s, o) s$k + o, parts, offsets))
  )
}

# The function that plots the bagplot.
#
#   data        matrix / data frame with one point (x, y, z) on the unit sphere per row
#   weights     weights for each data point (default: all 1)
#   dist        "arc", "cos" or "chord": distance used for the estimate of kappa and the loop factor
#   a           probability mass that should lie in the loop (given the reference distribution)
#   borderdist  "max" or "mean": maximal or mean distance from the centre to the border of the bag
#   res         resolution of the sphere grid (res x res)
#   savefig     save the figure (only with interactive = FALSE)
#   figname     file the combined static figure is written to (.pdf, .png or .jpg)
#   interactive TRUE: one interactive sphere; FALSE: six views (above, below, front, back, right, left)
#   bagcol, loopcol, font  colours of bag and loop, font family
#   geo         treat the data as geographic: draw country outlines and centre the views on continents
#
# Returns the plotly figure (printing it shows the plot), or - when a file is saved - the
# file name, invisibly.
bagplot <- function(data, weights = NULL, dist = "arc", a = 0.99, borderdist = "mean", res = 500,
                    savefig = FALSE, figname = "bagplot.pdf", interactive = TRUE,
                    bagcol = "#3c7cdd", loopcol = "#a8c5f0", font = "Latin Modern Roman", geo = FALSE) {

  g <- bag_geometry(data, weights, dist = dist, a = a, borderdist = borderdist, res = res)
  data <- g$data
  mid <- g$mid
  x_sphere_rotated <- g$x_sphere_rotated
  y_sphere_rotated <- g$y_sphere_rotated
  z_sphere_rotated <- g$z_sphere_rotated
  surface_colors_data <- g$surface_colors_data
  middist <- g$middist
  borders <- g$borders
  factor <- g$factor

  # Colorscale mapping surface_colors_data values: 0 = outside loop, 0.5 = loop, 1 = bag
  custom_colorscale <- list(
    list(0, "lightgrey"),
    list(0.5, loopcol),
    list(1, bagcol)
  )

  # changing the grid used to color the sphere (now in addition to bag we can also color the loop)
  for (j in seq_len(ncol(surface_colors_data))) {
    borderd <- middist[borders[j, 1], borders[j, 2]]
    loopd <- factor * borderd
    in_loop <- middist[, j] > borderd & middist[, j] <= loopd
    surface_colors_data[in_loop, j] <- 0.5
  }

  # the plotting itself depending on the choice of interactive, savefig and geo
  if (!geo) {
    titles <- c("View from above", "View from below", "View from the front", "View from the back",
                "View from the right", "View from the left")
    image_names <- c("bagabove.png", "bagbelow.png", "bagfront.png", "bagback.png", "bagright.png", "bagleft.png")
    eyes <- list(c(0, 0, 1.25), c(0, 0, -1.25), c(0, 1.25, 0), c(0, -1.25, 0), c(1.25, 0, 0), c(-1.25, 0, 0))
  } else {
    # centers for each continent used to find the viewpoints
    contcenters_xyz <- list(
      c(0.5197807100754235, 0.24588422745439137, 0.8181497174250234),
      c(0.033674887449759994, 0.7224104283095965, 0.6906440291675526),
      c(0.9597773801926751, 0.277025506104953, 0.045653580777193926),
      c(-0.12742624951896128, -0.6617151315913206, 0.7388475049403719),
      c(0.5372527575923208, -0.7994243397696936, -0.2688497711422428),
      c(-0.6304174044492995, 0.6447776767078117, -0.432244888676182)
    )
    titles <- c("Europe", "Asia", "Africa", "North America", "South America", "Australia")
    image_names <- c("bageurope.png", "bagasia.png", "bagafrica.png", "bagnamerica.png", "bagsamerica.png", "bagaustralia.png")
    eyes <- lapply(contcenters_xyz, function(ctr) 1.25 * ctr)
  }
  cameras <- lapply(eyes, function(e) list(eye = list(x = e[1], y = e[2], z = e[3])))

  # adds the colored sphere, the datapoints, the center (and the country outlines) to `fig`;
  # `scene` anchors the traces to one cell of the subplot grid
  add_bagplot_traces <- function(fig, scene = NULL) {
    anchor <- if (is.null(scene)) list() else list(scene = scene)
    # plots the colored sphere
    fig <- do.call(add_trace, c(list(
      p = fig, type = "surface",
      x = x_sphere_rotated, y = y_sphere_rotated, z = z_sphere_rotated,
      surfacecolor = surface_colors_data,
      colorscale = custom_colorscale,
      cmin = 0, cmax = 1,
      opacity = 1,
      showscale = FALSE,
      name = "Sphere Regions"
    ), anchor))
    # plots the datapoints
    pts <- spheres_mesh(data, 0.005, 15, 15)
    fig <- do.call(add_trace, c(list(
      p = fig, type = "mesh3d",
      x = pts$x, y = pts$y, z = pts$z, i = pts$i, j = pts$j, k = pts$k,
      facecolor = rep("black", length(pts$i)),
      opacity = 1,
      hoverinfo = "skip",
      showlegend = FALSE
    ), anchor))
    # plots the center
    ctr <- generate_sphere_data(mid, 0.05, 15, 15)
    fig <- do.call(add_trace, c(list(
      p = fig, type = "mesh3d",
      x = ctr$x, y = ctr$y, z = ctr$z, i = ctr$i, j = ctr$j, k = ctr$k,
      facecolor = rep("black", length(ctr$i)),
      opacity = 1,
      hoverinfo = "skip",
      showlegend = FALSE
    ), anchor))
    # plots the countries outlines
    if (geo) {
      fig <- plot_continent_outlines_on_sphere(fig, scene = scene)
    }
    fig
  }

  hidden_axis <- list(visible = FALSE)

  if (interactive) {
    if (savefig) {
      message("Saving figure is not adviced with interactive mode. Proceeding without saving.")
    }
    fig <- add_bagplot_traces(plot_ly())
    fig <- layout(
      fig,
      title = "Bagplot",
      scene = list(
        xaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE, title = ""),
        yaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE, title = ""),
        zaxis = list(showgrid = FALSE, zeroline = FALSE, showticklabels = FALSE, title = ""),
        bgcolor = "rgba(0,0,0,0)",
        aspectmode = "data",
        camera = list(
          center = list(x = 0, y = 0, z = 0), # Look at origin
          up = list(x = 0, y = 0, z = 1)
        )
      ),
      margin = list(l = 0, r = 0, b = 0, t = 50),
      font = list(family = font, size = 25)
    )
    return(fig)
  }

  if (!savefig) {
    # 2 x 3 grid of 3D scenes in one figure (plotly's make_subplots in the Python version)
    scene_names <- c("scene", paste0("scene", 2:6))
    fig <- plot_ly(width = 1000, height = 800)
    for (v in 1:6) {
      fig <- add_bagplot_traces(fig, scene = scene_names[v])
    }
    gap_x <- 0.02
    gap_y <- 0.08
    scene_layouts <- list()
    annotations <- list()
    for (v in 1:6) {
      row <- (v - 1) %/% 3 # 0 = top row, 1 = bottom row
      col <- (v - 1) %% 3
      x_domain <- c(col / 3 + gap_x / 2, (col + 1) / 3 - gap_x / 2)
      y_domain <- c(1 - (row + 1) / 2 + gap_y / 2, 1 - row / 2 - gap_y / 2)
      scene_layouts[[scene_names[v]]] <- list(
        domain = list(x = x_domain, y = y_domain),
        camera = cameras[[v]],
        xaxis = hidden_axis, yaxis = hidden_axis, zaxis = hidden_axis,
        aspectmode = "cube",
        bgcolor = "rgba(0,0,0,0)"
      )
      annotations[[v]] <- list(
        text = titles[v], showarrow = FALSE, xref = "paper", yref = "paper",
        x = mean(x_domain), y = y_domain[2], xanchor = "center", yanchor = "bottom",
        font = list(family = font, size = 16)
      )
    }
    fig <- do.call(layout, c(
      list(
        p = fig,
        title = list(text = "Bagplot from different views"),
        margin = list(l = 50, r = 50, b = 50, t = 100),
        showlegend = FALSE,
        plot_bgcolor = "white",
        paper_bgcolor = "white",
        font = list(family = font, size = 25),
        annotations = annotations
      ),
      scene_layouts
    ))
    return(fig)
  }

  # savefig: one PNG per view, combined into `figname` (plotly::save_image needs the
  # Python package kaleido through reticulate: reticulate::py_install("kaleido"))
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("savefig = TRUE needs 'reticulate' and the Python module 'kaleido': ",
         "install.packages('reticulate'); reticulate::py_install('kaleido')")
  }
  for (v in 1:6) {
    fig <- add_bagplot_traces(plot_ly())
    fig <- layout(
      fig,
      title = list(text = titles[v], x = 0.5),
      scene = list(
        xaxis = hidden_axis, yaxis = hidden_axis, zaxis = hidden_axis,
        bgcolor = "rgba(0,0,0,0)",
        aspectmode = "cube",
        camera = cameras[[v]]
      ),
      margin = list(l = 0, r = 0, b = 0, t = 50),
      font = list(family = font, size = 25)
    )
    save_image(fig, image_names[v])
  }
  # combines the images into one file
  combine_images(image_names, figname, 2, 3)
  invisible(figname)
}
