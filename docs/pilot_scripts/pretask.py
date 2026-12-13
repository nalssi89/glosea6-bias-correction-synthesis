import tarfile, io, sys
import pandas as pd
p = "/Users/mac_mini_seoul/Projects/objective_climate_prediction/Pre_Task/GLOSEA6_KMA_20220301-20260831_v1.tar.gz"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 28)
D = {}
with tarfile.open(p, "r:gz") as tf:
    for ti in tf:
        if ti.isdir(): continue
        n = ti.name.split("/", 1)[1]
        if n.endswith((".csv", ".csv.gz")):
            raw = tf.extractfile(ti).read()
            D[n] = pd.read_csv(io.BytesIO(raw), compression="gzip" if n.endswith(".gz") else None, dtype=str, low_memory=False)
import pickle; pickle.dump(D, open(sys.argv[1] + "/pretask.pkl", "wb"))
print(D["DATA_DICTIONARY.csv"].to_string(index=False))
for n in ["data/model/hcst_mapping/1mon_t15m.csv.gz", "data/model/fcst_raw/1mon_t15m.csv.gz", "data/model/hcst_legacy_probability/1mon_t15m.csv.gz", "data/model/hcst_mapping/3mon_prcp.csv.gz", "data/model/fcst_raw/3mon_prcp.csv.gz"]:
    df = D[n]; print("\n=====", n, df.shape); print(list(df.columns)); print(df.head(3).to_string(index=False))
