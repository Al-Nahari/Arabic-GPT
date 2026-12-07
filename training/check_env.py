import sys, os, json, time
print("python", sys.version, flush=True)
mods = ["torch", "datasets", "tokenizers", "pyarrow", "safetensors", "tabulate", "pandas", "numpy", "matplotlib", "huggingface_hub"]
for m in mods:
    try:
        mod = __import__(m)
        print(m, getattr(mod, "__version__", "?"), flush=True)
    except Exception as e:
        print(m, "ERROR", repr(e), flush=True)
print("cwd", os.getcwd(), flush=True)
