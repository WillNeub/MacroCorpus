# archive/ holds the old fit-to-data generators. Their test files reuse module names
# (test_bvar, bvar, dfm, ...) that clash with the live generators, so a root-level
# `pytest` skips them. Run them from inside their own folder instead (see archive/README.md).
collect_ignore = ["archive"]
