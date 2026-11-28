import importlib, sys
missing = []
for pair in sys.argv[1:]:
    module, package = pair.split(":")
    try:
        importlib.import_module(module)
    except Exception:
        missing.append(package)
if sys.version_info < (3, 11):
    try:
        import tomli  # the harness reads its config with tomllib (3.11+) or tomli
    except Exception:
        missing.append("tomli")
print(" ".join(missing))
