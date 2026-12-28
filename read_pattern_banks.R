# Step 7 — Import matching pattern databases exported from Python.
# Every row is a complete template, flattened row by row.

read_pattern_banks <- function(directory, template_size) {
  original <- as.matrix(read.table(file.path(directory, "patdb_T.dat"),
                                   header = FALSE, colClasses = "numeric"))
  cnn <- as.matrix(read.table(file.path(directory, "patdb_CNN.dat"),
                              header = FALSE, colClasses = "numeric"))
  coordinates <- read.csv(file.path(directory, "pattern_coordinates.csv"))
  stopifnot(identical(dim(original), dim(cnn)),
            ncol(original) == template_size^2,
            nrow(original) == nrow(coordinates),
            all(coordinates$pattern_id == seq_len(nrow(original))),
            !anyDuplicated(coordinates$source_index_0),
            all(is.finite(original)), all(is.finite(cnn)))

  list(patdb_T = original, patdb_CNN = cnn, coordinates = coordinates)
}

# Recover a single 2D template with the same orientation as Python.
pattern_matrix <- function(bank, index, template_size) {
  matrix(bank[index, ], nrow = template_size, ncol = template_size, byrow = TRUE)
}

# Reuse the SAME externally chosen R indices for both databases.
select_matching_patterns <- function(banks, indices) {
  stopifnot(length(indices) > 0, all(is.finite(indices)),
            all(indices == floor(indices)), all(indices >= 1),
            all(indices <= nrow(banks$patdb_T)), !anyDuplicated(indices))
  list(patdb_T = banks$patdb_T[indices, , drop = FALSE],
       patdb_CNN = banks$patdb_CNN[indices, , drop = FALSE],
       coordinates = banks$coordinates[indices, , drop = FALSE])
}

# Example:
# banks <- read_pattern_banks("output/categorical/simulation_banks", 19)
# first_template <- pattern_matrix(banks$patdb_T, 1, 19)
# Keep all TRAIN patterns here; apply patpercent = 0.35 using the
# original SIMDISPAT selection procedure and share its indices.
