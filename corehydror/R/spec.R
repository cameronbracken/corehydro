# Internal: the model/data spec serializer.
#
# Specs cross into C++ as JSON strings and are parsed by core/include/corehydro/models/
# json_lite.hpp. The grammar is small (objects, arrays, numbers, strings, booleans), so this
# emits it directly rather than depending on jsonlite: the package then has no runtime
# dependency at all, and double formatting stays under our control. That matters because the
# Python package serializes the identical spec with json.dumps() and both must reach the C++
# parser as the same value -- 17 significant digits round-trips an IEEE double exactly, which is
# what `%.17g` gives here and what repr() gives on the Python side.
#
# Emission rules:
#   NULL                     -> the key is dropped entirely (absent means "use the default")
#   a corehydro_dist         -> {"family": ..., "parameters": [...]}
#   an unnamed list / vector -> a JSON array
#   a named list             -> a JSON object
# A length-1 vector still emits as a scalar unless wrapped in I(), because every scalar key in
# the spec grammar (family, dataset, threshold, ...) would otherwise become a one-element array.

# Marks a value that must emit as a JSON array even when it has length 1.
spec_array <- function(x) {
  structure(x, class = c("corehydro_spec_array", class(x)))
}

spec_number <- function(x) {
  if (!is.finite(x)) {
    stop("spec values must be finite; got ", format(x), call. = FALSE)
  }
  # %.17g round-trips an IEEE double; trim the exponent form R and C++ both accept.
  sprintf("%.17g", as.double(x))
}

spec_string <- function(x) {
  if (length(x) != 1L || is.na(x)) {
    stop("spec string values must not be NA", call. = FALSE)
  }
  x <- as.character(x)
  x <- gsub("\\", "\\\\", x, fixed = TRUE)
  x <- gsub("\"", "\\\"", x, fixed = TRUE)
  x <- gsub("\b", "\\b", x, fixed = TRUE)
  x <- gsub("\f", "\\f", x, fixed = TRUE)
  x <- gsub("\n", "\\n", x, fixed = TRUE)
  x <- gsub("\t", "\\t", x, fixed = TRUE)
  x <- gsub("\r", "\\r", x, fixed = TRUE)
  # Escape any remaining ASCII control characters (0x00..0x1F) per RFC 8259.
  if (grepl("[\\x01-\\x1f]", x, perl = TRUE)) {
    codes <- utf8ToInt(x)
    parts <- vapply(codes, function(cp) {
      if (cp >= 0L && cp < 32L) sprintf("\\u%04x", cp) else intToUtf8(cp)
    }, character(1))
    x <- paste0(parts, collapse = "")
  }
  paste0("\"", x, "\"")
}

to_spec_json <- function(x) {
  if (is.null(x)) {
    return("null")
  }
  if (inherits(x, "corehydro_dist")) {
    # A composite carries its own nested spec; a flat family serializes from family + params.
    if (!is.null(x$spec)) return(x$spec)
    return(to_spec_json(list(family = x$family, parameters = spec_array(x$params))))
  }

  forced_array <- inherits(x, "corehydro_spec_array")

  if (is.list(x)) {
    nms <- names(x)
    if (!is.null(nms) && all(nzchar(nms)) && !forced_array) {
      keep <- !vapply(x, is.null, logical(1))
      x <- x[keep]
      if (length(x) == 0L) {
        return("{}")
      }
      parts <- vapply(
        seq_along(x),
        function(i) paste0(spec_string(names(x)[i]), ":", to_spec_json(x[[i]])),
        character(1)
      )
      return(paste0("{", paste(parts, collapse = ","), "}"))
    }
    parts <- vapply(x, to_spec_json, character(1))
    return(paste0("[", paste(parts, collapse = ","), "]"))
  }

  if (is.logical(x)) {
    out <- ifelse(is.na(x), "null", ifelse(x, "true", "false"))
  } else if (is.character(x)) {
    out <- vapply(x, spec_string, character(1), USE.NAMES = FALSE)
  } else if (is.numeric(x)) {
    out <- vapply(x, spec_number, character(1), USE.NAMES = FALSE)
  } else {
    stop("cannot serialize an object of class ", class(x)[1], " into a spec", call. = FALSE)
  }

  if (length(out) == 1L && !forced_array) {
    return(out)
  }
  paste0("[", paste(out, collapse = ","), "]")
}

# A matrix as the array OF ROWS every matrix on the spec surfaces takes (the C++ side reads a
# covariance the same way whether it came from R, Python or a fixture). Written out explicitly
# because R stores a matrix column-major and `is.numeric()` is TRUE for one, so handing a matrix
# straight to to_spec_json() emits a flat, transposed array instead -- silently, and symmetrically
# enough for a covariance to look right until it is not.
spec_matrix <- function(x, what) {
  if (is.numeric(x) && is.null(dim(x)) && length(x) == 1L) x <- matrix(x, 1L, 1L)
  if (!is.matrix(x) || !is.numeric(x) || nrow(x) == 0L || ncol(x) == 0L) {
    stop(sprintf("`%s` must be a numeric matrix", what), call. = FALSE)
  }
  spec_array(lapply(seq_len(nrow(x)), function(i) spec_array(as.double(x[i, ]))))
}
