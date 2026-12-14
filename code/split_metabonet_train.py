"""Make smaller copies of MetaboNet train.parquet (parts of about 300 MB) for machines with little memory.

Keeps only the columns the paper uses and writes parts of at most ~300 MB
into a new folder next to the input file. The input file is not changed.

Usage (Windows, in the Downloads folder):
    py -m pip install pyarrow
    py split_metabonet_train.py "train (1).parquet"
"""
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

COLS = ["id", "source_file", "date", "CGM", "insulin", "bolus", "carbs", "steps",
        "heartrate", "cgm_device", "age", "insulin_delivery_algorithm",
        "insulin_delivery_modality", "insulin_delivery_device", "treatment_group",
        "gender", "is_test", "subject_split_across_traintest"]
MAX_BYTES = 300 * 1024 * 1024

src = sys.argv[1] if len(sys.argv) > 1 else "train (1).parquet"
out_dir = os.path.join(os.path.dirname(os.path.abspath(src)), "metabonet_train_parts")
os.makedirs(out_dir, exist_ok=True)

pf = pq.ParquetFile(src)
cols = [c for c in COLS if c in pf.schema_arrow.names]
print(f"{pf.metadata.num_rows:,} rows in {pf.metadata.num_row_groups} row groups; keeping {len(cols)} columns")

part, writer, path = 0, None, None
for rg in range(pf.metadata.num_row_groups):
    table = pf.read_row_group(rg, columns=cols)
    if writer is None:
        part += 1
        path = os.path.join(out_dir, f"train_part{part:02d}.parquet")
        writer = pq.ParquetWriter(path, table.schema, compression="zstd", compression_level=9)
    writer.write_table(table)
    if os.path.getsize(path) >= MAX_BYTES:
        writer.close()
        print(f"  wrote {os.path.basename(path)} ({os.path.getsize(path) / 1e6:.0f} MB)")
        writer = None
if writer is not None:
    writer.close()
    print(f"  wrote {os.path.basename(path)} ({os.path.getsize(path) / 1e6:.0f} MB)")
print("Done. Folder:", out_dir)
