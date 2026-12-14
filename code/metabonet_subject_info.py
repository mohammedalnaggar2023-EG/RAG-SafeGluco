"""Per-person therapy and age from the MetaboNet metadata (README step 11b).

python metabonet_subject_info.py --parquet ../data/metabonet/test.parquet --out ../results/metabonet/subject_info.csv
"""
import argparse

import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--parquet", default="../data/metabonet/test.parquet")
ap.add_argument("--out", default="../results/metabonet/subject_info.csv")
a = ap.parse_args()
cols = ["id", "source_file", "age", "insulin_delivery_algorithm", "insulin_delivery_modality", "insulin_delivery_device",
        "treatment_group", "gender"]
d = pq.read_table(a.parquet, columns=cols, read_dictionary=[c for c in cols if c != "age"]).to_pandas()
d["sid"] = d.source_file.astype(str) + ":" + d["id"].astype(str)


def mode(s):
    s = s.dropna()
    return s.astype(str).mode().iloc[0] if len(s) else ""


info = d.groupby("sid", observed=True).agg(age=("age", "median"), alg=("insulin_delivery_algorithm", mode),
                                            mod=("insulin_delivery_modality", mode), dev=("insulin_delivery_device", mode),
                                            grp=("treatment_group", mode), sex=("gender", mode)).reset_index()
info.to_csv(a.out, index=False)
print(len(info), "people")
