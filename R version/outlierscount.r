# R translation of "Python version/outlierscount.py".
source("fun.r")

# Generates a grid of points for a semicircle on a unit sphere.
# The semicircle lies on the plane defined by point1, point2 and the origin, starts at
# point2 and ends at its antipodal point (-point2); the direction of rotation is chosen
# so that the semicircle passes through point1.
# Returns a matrix with one point (x, y, z) per row; a 0-row matrix if point1, point2 and
# the origin are collinear (no unique plane).
points_on_semicircle <- function(point1, point2, num_points) {
  p1 <- as.numeric(point1)
  p2 <- as.numeric(point2)

  # 1. Normalize the input points (ensure they are on the unit sphere)
  p1 <- p1 / sqrt(sum(p1^2))
  p2 <- p2 / sqrt(sum(p2^2))

  # 2. Normal vector of the plane containing the semicircle
  normal_vector <- cross3(p1, p2)
  if (sqrt(sum(normal_vector^2)) < 1e-9) {
    warning("Input points (point1, point2) are collinear with the origin. Cannot form a unique plane.")
    return(matrix(numeric(0), nrow = 0, ncol = 3))
  }
  normal_vector <- normal_vector / sqrt(sum(normal_vector^2))

  # 3. Rotate p2 around normal_vector (Rodrigues' rotation formula)
  rotate <- function(angle) {
    p2 * cos(angle) +
      cross3(normal_vector, p2) * sin(angle) +
      normal_vector * sum(normal_vector * p2) * (1 - cos(angle))
  }
  angles <- seq(0, pi, length.out = num_points)
  test1 <- rotate(angles[2])
  test2 <- rotate(angles[num_points - 1])

  s11 <- sign(sum(test1 * point1))
  s12 <- sign(sum(test1 * point2))
  s21 <- sign(sum(test2 * point1))
  s22 <- sign(sum(test2 * point2))
  if (s21 == s22 && s11 == s12 && s11 == s21 && s12 == s22) {
    semicircle_points <- lapply(angles, rotate)
  } else {
    semicircle_points <- lapply(-angles, rotate)
  }
  do.call(rbind, semicircle_points)
}

# Counts the points outside the loop. Arguments as in bagplot().
outliers_count <- function(data, weights = NULL, dist = "arc", a = 0.99, borderdist = "mean", res = 500) {
  g <- bag_geometry(data, weights, dist = dist, a = a, borderdist = borderdist, res = res)
  data <- g$data
  weights <- g$weights
  mid <- g$mid
  borderdepth <- g$borderdepth
  factor <- g$factor
  distfun <- g$distfun

  # Only points with depth below the median (outside the bag) can be outliers
  nonbagpoints <- data[g$datadepth < borderdepth, , drop = FALSE]

  num_outliers <- 0
  for (k in seq_len(nrow(nonbagpoints))) {
    point <- nonbagpoints[k, ]
    # semicircle from the centre through the point to the antipode of the centre
    grid <- points_on_semicircle(point, mid, res)
    if (nrow(grid) == 0) {
      warning("Skipping a point that is collinear with the centre and the origin.")
      next
    }
    bagornot <- ifelse(as.numeric(ahD(data, weights, grid)) >= borderdepth, 1, 0)
    first_out <- which(bagornot == 0)[1]
    if (is.na(first_out)) {
      stop("The bag covers the whole semicircle through a point outside the bag; increase res or check the data.")
    }
    borderindex <- first_out - 1L
    if (borderindex == 0L) borderindex <- nrow(grid) # numpy index -1 wraps to the last point

    # distance centre -> border of the bag along this semicircle, loop border and point distance.
    # (In the Python version only the "arc" branch does this correctly; the "cos" branch
    # crashes and the "chord" branch uses the global border distance instead.)
    borderd <- distfun(grid[borderindex, ], mid)
    loopd <- factor * borderd
    pointdist <- distfun(point, mid)

    if (pointdist > loopd) {
      num_outliers <- num_outliers + 1
    }
  }
  num_outliers
}
