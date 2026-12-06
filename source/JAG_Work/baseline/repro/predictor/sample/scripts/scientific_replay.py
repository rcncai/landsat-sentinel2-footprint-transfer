"""Compare scientific numbers across runtimes while keeping source hashes exact."""

import csv
from hashlib import file_digest
from io import StringIO
import json
from math import isclose, isfinite
import re


ABSOLUTE_TOLERANCE = 1e-9
RELATIVE_TOLERANCE = 1e-10
NUMERIC_TEXT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
FLOAT_TEXT = re.compile(r"[.eE]")


def verify_source(path, expected_sha256):
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if expected_sha256 != actual:
        raise ValueError(f"Source SHA-256 mismatch for {path.name}")
    return actual


def near(left, right, location, tolerance):
    absolute, relative = tolerance
    if not (isfinite(left) and isfinite(right) and isclose(left, right, abs_tol=absolute, rel_tol=relative)):
        raise AssertionError(f"Numerical change at {location}: {left!r} versus {right!r}")


def equivalent_json(left, right, location, tolerance):
    if type(left) is not type(right):
        raise AssertionError(f"Changed JSON value type at {location}")
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError(f"Changed JSON keys at {location}")
        for key in left:
            equivalent_json(left[key], right[key], f"{location}.{key}", tolerance)
    elif isinstance(left, list):
        if len(left) != len(right):
            raise AssertionError(f"Changed length at {location}")
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            equivalent_json(a, b, f"{location}[{index}]", tolerance)
    elif isinstance(left, float):
        near(left, right, location, tolerance)
    elif left != right:
        raise AssertionError(f"Changed exact JSON value at {location}: {left!r} versus {right!r}")


def check_csv(expected, observed, tolerance, numeric_columns):
    rows = []
    for content in (expected, observed):
        reader = csv.reader(StringIO(content.decode("utf-8-sig"), newline=""))
        rows.append(list(reader))
    left, right = rows
    if len(left) != len(right) or not left or left[0] != right[0]:
        raise AssertionError("Changed CSV schema or number of rows")
    fields = left[0]
    for row, (a, b) in enumerate(zip(left[1:], right[1:], strict=True), 2):
        if len(a) != len(b) or len(a) != len(fields):
            raise AssertionError(f"Changed CSV row width at row {row}")
        for name, x, y in zip(fields, a, b, strict=True):
            if x == y:
                continue
            numeric = (name in numeric_columns if numeric_columns is not None
                       else bool(FLOAT_TEXT.search(x) or FLOAT_TEXT.search(y)))
            where = f"CSV row {row} field {name}"
            if numeric and NUMERIC_TEXT.fullmatch(x) and NUMERIC_TEXT.fullmatch(y):
                near(float(x), float(y), where, tolerance)
            else:
                raise AssertionError(f"Changed exact value at {where}: {x!r} versus {y!r}")


def compare_scientific_result(suffix, expected, observed, *, numeric_columns=None,
                              absolute=ABSOLUTE_TOLERANCE, relative=RELATIVE_TOLERANCE):
    """Check schema, categorical fields and scientific values for a generated result."""
    tolerance = absolute, relative
    if suffix == ".json":
        equivalent_json(json.loads(expected), json.loads(observed), "$", tolerance)
    elif suffix == ".csv":
        check_csv(expected, observed, tolerance, numeric_columns)
    elif expected != observed:
        raise AssertionError(f"Exact comparison failed for output type {suffix}")
