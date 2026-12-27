# R translation of "Python version/fun.py".
# Every function keeps the name, arguments and logic of its Python counterpart
# (the only renamed one is t -> t_func, because t() is the transpose in R).

# Importing packages and making sure that the correct R packages are installed as well.
if (!requireNamespace("devtools", quietly = TRUE)) {
  install.packages("devtools", repos = "http://cran.us.r-project.org")
}
if (!requireNamespace("sphericalDepth", quietly = TRUE)) {
  devtools::install_github("DyckerhoffRainer/sphericalDepth")
}
library(sphericalDepth)

# Defining function t, this will be used later to estimate the parameter kappa.
# Returns the cosine threshold for a spherical cap containing probability mass `a`
# under a von Mises-Fisher distribution with concentration parameter `k`.
t_func <- function(k, a = 0.99) {
  k <- as.numeric(k)[1]
  # Limiting case k -> 0 corresponds to the uniform distribution on the unit sphere
  if (k == 0) {
    return(1 - 2 * a)
  }
  (log((1 - a) * exp(2 * k) + a) - k) / k
}

# Definitions of distance metrics.
# The dot product of two unit vectors is clamped to [-1, 1]: rounding can push it a
# hair above 1 (e.g. the centre against itself), where acos()/sqrt() would give NaN.
unit_dot <- function(x, y) {
  min(1, max(-1, sum(x * y)))
}
arcdist <- function(x, y) {
  acos(unit_dot(x, y))
}
cosdist <- function(x, y) {
  1 - unit_dot(x, y)
}
chorddist <- function(x, y) {
  sqrt(2 * (1 - unit_dot(x, y)))
}

# Definition of the equations to be solved to estimate kappa.
arceq <- function(k, d) {
  acos(t_func(k, a = 0.5)) - d
}
coseq <- function(k, d) {
  1 - t_func(k, a = 0.5) - d
}
chordeq <- function(k, d) {
  sqrt(2 * (1 - t_func(k, a = 0.5))) - d
}

# Defining functions for the estimation of kappa.
# Python uses scipy.optimize.fsolve(eq, 1, args=(d,)). The equations are strictly
# monotone in k, so the root is unique and a bracketed search gives the same value;
# the tolerance is tightened to match fsolve's (default uniroot tol is only ~1e-4).
solve_kappa <- function(eq, d) {
  uniroot(eq, c(-350, 350), d = d, tol = 1e-10, maxiter = 10000)$root
}
kappaarc <- function(d) {
  solve_kappa(arceq, d)
}
kappacos <- function(d) {
  solve_kappa(coseq, d)
}
kappachord <- function(d) {
  solve_kappa(chordeq, d)
}

# Defining functions that calculate the multiplying factor, given the estimate of kappa.
arcMF <- function(k, a = 0.99) {
  acos(t_func(k, a)) / acos(t_func(k, 1 / 2))
}
cosMF <- function(k, a = 0.99) {
  (1 - t_func(k, a)) / (1 - t_func(k, 1 / 2))
}
chordMF <- function(k, a = 0.99) {
  sqrt(2 * (1 - t_func(k, a))) / sqrt(2 * (1 - t_func(k, 1 / 2)))
}

# Estimate of the centre of the bagplot (shared by bagplot() and outliers_count(),
# where the Python version repeats this block): the deepest point, or - if several
# points share the maximal depth - their normalised mean.
bag_center <- function(data, datadepth) {
  deepest <- data[datadepth == max(datadepth), , drop = FALSE]
  if (nrow(deepest) == 1L) {
    return(as.numeric(deepest[1, ]))
  }
  midmean <- colMeans(deepest)
  midmean / sqrt(sum(midmean^2))
}

# Everything bagplot() and outliers_count() compute before plotting / counting.
# The Python version repeats this block in both functions; the logic is identical:
#  1. depth of the data points, border depth = median depth, centre = bag_center()
#  2. res x res spherical grid (phi down the rows, theta along the columns), rotated
#     so that the first grid row (phi = 0) is the centre of the bagplot
#  3. surface_colors_data: 1 where the grid point is inside the bag, 0 otherwise
#  4. borders: for every column (theta) the last row that is still inside the bag
#  5. middist: distance of every grid point from the centre
#  6. borderd: max or mean distance centre -> bag border, kappa estimate and the
#     multiplying factor of the loop
bag_geometry <- function(data, weights = NULL, dist = "arc", a = 0.99, borderdist = "mean", res = 500) {
  data <- as.matrix(data)
  storage.mode(data) <- "double"
  if (ncol(data) != 3L) stop("data must have 3 columns (x, y, z).")
  if (!dist %in% c("arc", "cos", "chord")) stop("Wrong format of dist")
  if (!borderdist %in% c("max", "mean")) stop("borderdist must be 'max' or 'mean'")
  if (is.null(weights)) {
    weights <- rep(1, nrow(data))
  }
  weights <- as.numeric(weights)
  distfun <- switch(dist, arc = arcdist, cos = cosdist, chord = chorddist)

  # calculate the depth of the datapoints and the depth of the border of the bag
  datadepth <- as.numeric(ahD(data, weights))
  borderdepth <- median(datadepth)
  mid <- bag_center(data, datadepth)

  # generating the grid for plotting the sphere
  # (numpy: phi, theta = np.mgrid[0:pi:res*1j, 0:2*pi:res*1j])
  phi <- seq(0, pi, length.out = res)
  theta <- seq(0, 2 * pi, length.out = res)
  phi_grid <- matrix(phi, nrow = res, ncol = res)
  theta_grid <- matrix(theta, nrow = res, ncol = res, byrow = TRUE)
  x_sphere <- sin(phi_grid) * cos(theta_grid)
  y_sphere <- sin(phi_grid) * sin(theta_grid)
  z_sphere <- cos(phi_grid)

  # rotation matrix that ensures that the first point in the grid is the estimate of the median
  rotation_matrix <- ortho_matrix(mid)
  x_sphere_rotated <- rotation_matrix[1, 1] * x_sphere + rotation_matrix[1, 2] * y_sphere + rotation_matrix[1, 3] * z_sphere
  y_sphere_rotated <- rotation_matrix[2, 1] * x_sphere + rotation_matrix[2, 2] * y_sphere + rotation_matrix[2, 3] * z_sphere
  z_sphere_rotated <- rotation_matrix[3, 1] * x_sphere + rotation_matrix[3, 2] * y_sphere + rotation_matrix[3, 3] * z_sphere

  # generating the grid used to color the sphere (row by row, like the Python loop)
  surface_colors_data <- matrix(0, nrow = res, ncol = res)
  for (i in seq_len(res)) {
    coords <- cbind(x_sphere_rotated[i, ], y_sphere_rotated[i, ], z_sphere_rotated[i, ])
    surface_colors_data[i, ] <- ifelse(as.numeric(ahD(data, weights, coords)) > borderdepth, 1, 0)
  }

  # finding the borders of the bag: per column, the row just before the first row outside the bag
  borders <- matrix(NA_integer_, nrow = res, ncol = 2)
  for (i in seq_len(res)) {
    first_out <- which(surface_colors_data[, i] == 0)[1]
    if (is.na(first_out)) {
      stop("The bag covers a whole meridian of the grid; increase res or check the data.")
    }
    border_row <- first_out - 1L
    if (border_row == 0L) border_row <- res # numpy index -1 wraps to the last row
    borders[i, ] <- c(border_row, i)
  }

  # distance of every grid point from the centre of the bagplot
  middist <- matrix(NA_real_, nrow = res, ncol = res)
  for (i in seq_len(res)) {
    for (j in seq_len(res)) {
      middist[i, j] <- distfun(c(x_sphere_rotated[i, j], y_sphere_rotated[i, j], z_sphere_rotated[i, j]), mid)
    }
  }

  # maximal / mean distance from the center of the bagplot to the border of the bag
  border_distances <- middist[borders]
  borderd <- if (borderdist == "max") max(border_distances) else mean(border_distances)

  factor <- switch(dist,
    arc = arcMF(kappaarc(borderd), a),
    cos = cosMF(kappacos(borderd), a),
    chord = chordMF(kappachord(borderd), a)
  )

  list(
    data = data, weights = weights, datadepth = datadepth, borderdepth = borderdepth, mid = mid,
    x_sphere_rotated = x_sphere_rotated, y_sphere_rotated = y_sphere_rotated, z_sphere_rotated = z_sphere_rotated,
    surface_colors_data = surface_colors_data, borders = borders, middist = middist,
    borderd = borderd, factor = factor, distfun = distfun
  )
}

# Defining the function that calculates the multiplying factor given the set of points.
# points should be a numeric matrix with one point per row, dist should be one of
# "arc", "cos" or "chord", a is the probability mass that you would like to lie in
# the loop (given the reference distribution).
# NOTE: the Python MF() references an undefined variable `mid`; here the centre is
# estimated the same way as in bagplot().
MF <- function(points, a = 0.99, dist = "arc") {
  points <- as.matrix(points)
  pointdepths <- ahD(points, rep(1, nrow(points))) / nrow(points)
  med <- median(pointdepths)
  bagpoints <- points[pointdepths >= med, , drop = FALSE]
  mid <- bag_center(points, pointdepths)
  if (dist == "arc") {
    maxd <- max(apply(bagpoints, 1, function(p) arcdist(p, mid)))
    return(arcMF(kappaarc(maxd), a))
  } else if (dist == "chord") {
    maxd <- max(apply(bagpoints, 1, function(p) chorddist(p, mid)))
    return(chordMF(kappachord(maxd), a))
  } else if (dist == "cos") {
    maxd <- max(apply(bagpoints, 1, function(p) cosdist(p, mid)))
    return(cosMF(kappacos(maxd), a))
  } else {
    stop("Wrong format of dist")
  }
}

# Function used when plotting the data points for a better visibility (we create small
# spheres instead of standard 3d scatter plots that use 2d objects).
# Returns a list with x, y, z (flattened vertex coordinates, row-major like numpy's
# flatten()) and i, j, k (0-based triangle vertex indices, as plotly's mesh3d expects).
generate_sphere_data <- function(center, radius, segments_theta = 20L, segments_phi = 20L) {
  cx <- center[1]
  cy <- center[2]
  cz <- center[3]

  # theta: longitude (0 to 2*pi), endpoint excluded to avoid duplicate vertices
  # phi: latitude (0 to pi)
  theta <- seq(0, 2 * pi, length.out = segments_theta + 1L)[-(segments_theta + 1L)]
  phi <- seq(0, pi, length.out = segments_phi)

  # Convert spherical to Cartesian coordinates for a unit sphere
  x_unit <- outer(cos(theta), sin(phi))
  y_unit <- outer(sin(theta), sin(phi))
  z_unit <- outer(rep(1, length(theta)), cos(phi))

  # Scale and translate to the desired radius and center
  x <- cx + radius * x_unit
  y <- cy + radius * y_unit
  z <- cz + radius * z_unit

  # Flatten row-major (numpy order): vertex (r, c) sits at position r * cols + c
  x_flat <- as.vector(t(x))
  y_flat <- as.vector(t(y))
  z_flat <- as.vector(t(z))

  rows <- nrow(x) # segments_theta
  cols <- ncol(x) # segments_phi

  # Generate faces (triangles) from the grid; each quad gives two triangles
  r <- rep(0:(rows - 1L), each = cols - 1L)
  cc <- rep(0:(cols - 2L), times = rows)
  v0 <- r * cols + cc
  v1 <- r * cols + (cc + 1L)
  v2 <- ((r + 1L) %% rows) * cols + (cc + 1L) # modulo wraps theta around
  v3 <- ((r + 1L) %% rows) * cols + cc

  # Interleave first (v0,v1,v2) and second (v0,v2,v3) triangle of every quad
  i_faces <- as.vector(rbind(v0, v0))
  j_faces <- as.vector(rbind(v1, v2))
  k_faces <- as.vector(rbind(v2, v3))

  list(x = x_flat, y = y_flat, z = z_flat, i = i_faces, j = j_faces, k = k_faces)
}

# Cross product of two 3-vectors (numpy.cross).
cross3 <- function(a, b) {
  c(a[2] * b[3] - a[3] * b[2],
    a[3] * b[1] - a[1] * b[3],
    a[1] * b[2] - a[2] * b[1])
}

# Find an orthogonal matrix that we use to transform the grid in order to guarantee
# that the first grid point (the "north pole" (0, 0, 1)) is mapped onto v1.
# Returns the 3x3 matrix with columns u2, u3, v1 (numpy: np.transpose([u2, u3, v1])).
ortho_matrix <- function(v1) {
  v1 <- as.numeric(v1)

  # Find a temporary vector not collinear with v1: the standard basis vector with the
  # smallest absolute dot product with v1.
  standard_bases <- diag(3)
  dot_products <- abs(as.vector(standard_bases %*% v1))
  temp_vector_index <- which.min(dot_products)
  temp_vector <- standard_bases[temp_vector_index, ]

  # Second orthogonal vector (u2)
  v2_prime <- cross3(v1, temp_vector)
  norm_v2_prime <- sqrt(sum(v2_prime^2))
  if (norm_v2_prime == 0) {
    stop("Could not find a non-zero cross product for u2. This is highly unexpected.")
  }
  u2 <- v2_prime / norm_v2_prime

  # Third orthogonal vector (u3)
  u3 <- cross3(v1, u2)

  cbind(u2, u3, v1, deparse.level = 0)
}

# Function used to combine images, used in the plotting of the images when
# savefig = TRUE and interactive = FALSE. Images are placed left-to-right, then
# top-to-bottom, on a white background and written to output_filename
# (.pdf, .png or .jpg/.jpeg, chosen from the extension).
combine_images <- function(image_filenames, output_filename, rows, cols, delete_source_images = TRUE) {
  if (length(image_filenames) == 0) {
    message("No image filenames provided. Nothing to combine.")
    return(invisible(NULL))
  }
  if (!requireNamespace("png", quietly = TRUE)) {
    stop("Package 'png' is required to combine the saved images: install.packages('png')")
  }

  images <- list()
  loaded_image_paths <- character(0) # only successfully loaded files get deleted
  for (filename in image_filenames) {
    if (!file.exists(filename)) {
      warning(sprintf("Image file not found: %s. Skipping.", filename))
      next
    }
    img <- tryCatch(png::readPNG(filename), error = function(e) {
      warning(sprintf("Could not open image %s: %s. Skipping.", filename, conditionMessage(e)))
      NULL
    })
    if (is.null(img)) next
    images[[length(images) + 1L]] <- img
    loaded_image_paths <- c(loaded_image_paths, filename)
  }
  if (length(images) == 0) {
    message("No valid images could be loaded. Cannot combine.")
    return(invisible(NULL))
  }

  # Dimensions from the first image (all images are assumed to be the same size)
  img_height <- dim(images[[1]])[1]
  img_width <- dim(images[[1]])[2]
  total_width <- img_width * cols
  total_height <- img_height * rows

  ext <- tolower(tools::file_ext(output_filename))
  if (ext == "pdf") {
    grDevices::pdf(output_filename, width = total_width / 100, height = total_height / 100)
  } else if (ext == "png") {
    grDevices::png(output_filename, width = total_width, height = total_height)
  } else if (ext %in% c("jpg", "jpeg")) {
    grDevices::jpeg(output_filename, width = total_width, height = total_height, quality = 95)
  } else {
    stop(sprintf("Unsupported output format '%s' (use .pdf, .png or .jpg).", ext))
  }
  graphics::par(mar = c(0, 0, 0, 0), xaxs = "i", yaxs = "i")
  graphics::plot.new()
  graphics::plot.window(xlim = c(0, total_width), ylim = c(0, total_height))
  graphics::rect(0, 0, total_width, total_height, col = "white", border = NA)

  for (idx in seq_along(images)) {
    if (idx > rows * cols) {
      warning(sprintf("More images provided (%d) than grid cells (%d). Extra images will be ignored.",
                      length(images), rows * cols))
      break
    }
    row_idx <- (idx - 1L) %/% cols
    col_idx <- (idx - 1L) %% cols
    x_offset <- col_idx * img_width
    # Convert top-down grid row index to R's bottom-up plot y-coordinate
    y_top <- total_height - row_idx * img_height
    graphics::rasterImage(images[[idx]], x_offset, y_top - img_height, x_offset + img_width, y_top)
  }
  grDevices::dev.off()
  message(sprintf("Image saved as '%s'", output_filename))

  if (delete_source_images) {
    for (img_path in loaded_image_paths) {
      if (!file.remove(img_path)) {
        warning(sprintf("Error deleting file %s", img_path))
      }
    }
  }
  invisible(output_filename)
}
