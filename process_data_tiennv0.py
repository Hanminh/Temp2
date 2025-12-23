import pandas as pd
import sentencepiece as spm
import string
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from functools import partial
from soe_vinorm import SoeNormalizer
import soe_vinorm
# print version of soe_vinorm
print("soe_vinorm version:", soe_vinorm.__version__)
import os
from utils.norm_time import normalize_time
from utils.norm_letter_number import normalize_letter_number
# from vinorm import TTSnorm
# Global variables inside worker (each process)
sp = None
normalizer = None
translator = None
df = None
spm_model = '/minhth11/KenLM/tokenizer/tokenizer.model'



def init_worker(spm_model):
    """Load heavy objects per-process."""
    global sp, normalizer, translator
    sp = spm.SentencePieceProcessor()
    sp.load(spm_model)
    normalizer = SoeNormalizer(expand_sequence=False, expand_urle=False)
    translator = str.maketrans('', '', string.punctuation)

def process_sentence(sent: str):
    """Normalize + check UNK + lower + remove punct."""
    try:
        sent = sent.strip()
        sent = normalize_time(sent)
        sent = normalizer.normalize(sent)
        sent = normalize_letter_number(sent)
        # sent = TTSnorm(sent)
        sent = sent.lower()
        sent = sent.translate(translator)
        # Skip if UNK found
        tokens = sp.encode(sent, out_type=int)
        if any(t == sp.unk_id() for t in tokens):
            return None
        return " ".join(sent.strip().split())
    except Exception as e:
        return None


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    folder = '/minhth11/KenLM/data/tiennv_vietnamese_corpus/vietnamese-corpus/data'
    parquet_files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.parquet')]
    output = '/minhth11/KenLM/process_tiennv_vietnamescorpus.txt'
    with open(output, "w", encoding="utf-8") as f:
        for parquet in parquet_files:
            print(f"Processing {parquet}...")
            df = pd.read_parquet(parquet)
            texts = df['text'].astype(str).tolist()
            print("Normalizing texts...")
            # texts = [TTSnorm(text) for text in tqdm(texts)]
            # Use all CPU cores
            num_workers = os.cpu_count() - 6
            print(f"Using {num_workers} workers...")
            with ProcessPoolExecutor(
                    max_workers=num_workers,
                    initializer=init_worker,
                    initargs=(spm_model,)
                ) as exe:

                results = list(tqdm(exe.map(process_sentence, texts), total=len(texts)))
            print("Writing results...")
            for s in results:
                if s:
                    f.write(s + "\n")
            print("Done")
