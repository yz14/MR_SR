"""Tabular diagnostics: fixed columns, blanks for unavailable values, no path fields."""

import csv


def append_rows(path, rows):
    if not rows:
        return
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not stream.tell():
            writer.writeheader()
        writer.writerows(rows)


def label(value):
    """Treat externally supplied dataset and modality labels as text in spreadsheets."""
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value
