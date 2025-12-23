import os
import string
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import sentencepiece as spm
import pyarrow.parquet as pq
from tqdm import tqdm

from soe_vinorm import SoeNormalizer
import soe_vinorm

from utils.norm_time import normalize_time
from utils.norm_letter_number import normalize_letter_number


# ===================== CONFIG =====================

SPM_MODEL = '/minhth11/KenLM/tokenizer/tokenizer.model'
PARQUET_FOLDER = '/minhth11/KenLM/data/tiennv_vietnamese_corpus/vietnamese-corpus/data'
OUTPUT_FILE = '/minhth11/KenLM/process_tiennv_vietnamescorpus.txt'

BATCH_SIZE = 50_000       # số row đọc mỗi lần từ parquet
CHUNKSIZE = 500           # chunksize cho multiprocessing
MAX_WORKERS = 10           # giới hạn worker cho Docker Desktop


# ===================== GLOBALS (per worker) =====================

sp = None
normalizer = None
translator = None


# ===================== WORKER INIT =====================

def init_worker(spm_model):
    global sp, normalizer, translator

    sp = spm.SentencePieceProcessor()
    sp.load(spm_model)

    normalizer = SoeNormalizer(
        expand_sequence=False,
        expand_urle=False
    )

    translator = str.maketrans("", "", string.punctuation)


# ===================== PROCESS FUNCTION =====================

def process_sentence(sent: str):
    try:
        sent = sent.strip()

        sent = normalize_time(sent)
        sent = normalizer.normalize(sent)
        sent = normalize_letter_number(sent)

        sent = sent.lower()
        sent = sent.translate(translator)

        tokens = sp.encode(sent, out_type=int)
        if any(t == sp.unk_id() for t in tokens):
            return None

        return " ".join(sent.strip().split())

    except Exception:
        return None


# ===================== MAIN =====================

def main():
    print("soe_vinorm version:", soe_vinorm.__version__)

    parquet_files = sorted(
        os.path.join(PARQUET_FOLDER, f)
        for f in os.listdir(PARQUET_FOLDER)
        if f.endswith(".parquet")
    )

    print(f"Found {len(parquet_files)} parquet files")
    print(f"Output file: {OUTPUT_FILE}")

    num_workers = min(MAX_WORKERS, os.cpu_count() or 1)
    print(f"Using {num_workers} workers")

    total_written = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as fout:
        for parquet_path in parquet_files:
            print(f"\nProcessing: {parquet_path}")

            pq_file = pq.ParquetFile(parquet_path)
            total_rows = pq_file.metadata.num_rows

            with ProcessPoolExecutor(
                max_workers=num_workers,
                initializer=init_worker,
                initargs=(SPM_MODEL,)
            ) as executor:

                for batch in pq_file.iter_batches(
                    batch_size=BATCH_SIZE,
                    columns=["text"]
                ):
                    texts = batch.column("text").to_pylist()

                    for sent in tqdm(
                        executor.map(
                            process_sentence,
                            texts,
                            chunksize=CHUNKSIZE
                        ),
                        total=len(texts),
                        desc=os.path.basename(parquet_path)
                    ):
                        if sent:
                            fout.write(sent + "\n")
                            total_written += 1

            print(
                f"Finished {os.path.basename(parquet_path)} "
                f"| cumulative written: {total_written}"
            )

    print(f"\nALL DONE | total sentences written: {total_written}")


# ===================== ENTRY =====================

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
