# Presence of this file at the repo root puts the root on sys.path for pytest,
# so tests can `import cxn.loader_common` etc.

# The repo root __init__.py uses relative imports that only work when ComfyUI
# loads this package as a plugin.  Tell pytest to ignore it so test collection
# does not blow up outside of ComfyUI.
collect_ignore = ["__init__.py"]
