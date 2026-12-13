from importlib import import_module
from concurrent.futures import ProcessPoolExecutor
base = import_module("16_compare_methods")
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(base.evaluate, base.PRODUCTS))
