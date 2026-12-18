# combustache (vendored)

- Upstream: https://github.com/sakhezech/combustache
- Version: 3.0.1, from the PyPI wheel `combustache-3.0.1-py3-none-any.whl`
- License: MIT, see `LICENSE`

Its imports were already relative, so none needed rewriting for the
`statsig_ai._vendor.combustache` path.

Changes from upstream:

- Dropped `__main__.py`, the command-line interface. The package docstring in
  `__init__.py` still mentions the CLI.
- Added this README.
- `Ctx.deep_get` in `ctx.py` reads only mapping keys and list, tuple and string
  indexes. Upstream also calls a callable value before looking a name up in
  it, and falls back to `getattr` for any other name.

To update, replace the `.py` files and `LICENSE` with the new release's, keep
`__main__.py` out, apply the `Ctx.deep_get` change again, and update the
version above.
