# saves the openwebtext dataset to a binary file for training. following was helpful:
# https://github.com/HazyResearch/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py

import os
from tqdm import tqdm
import numpy as np
import tiktoken
from datasets import load_dataset # huggingface datasets
import pickle

# number of workers in .map() call
# good number to use is ~order number of cpu cores // 2
num_proc = 8

# number of workers in load_dataset() call
# best number might be different from num_proc above as it also depends on NW speed.
# it is better than 1 usually though
num_proc_load_dataset = num_proc

# SUBSET SIZE: Set to a fraction (e.g., 0.015 = 1.5%) to get ~100MB subset
# Full dataset is ~17GB, so 0.015 gives ~255MB, 0.01 gives ~170MB, 0.05 gives ~850MB
# With 0.05 (5%), we get ~50K documents, ~40-50M tokens (~100MB)
# With 0.10 (10%), we get ~100K documents, ~80-100M tokens (~200MB)
SUBSET_FRACTION = 0.10  # Download 10% of the full dataset (~200MB, 80-100M tokens)

enc = tiktoken.get_encoding("gpt2")

if __name__ == '__main__':
    # Use parquet conversion to avoid deprecated dataset scripts
    print("Loading OpenWebText dataset using parquet format...")
    print(f"This will download the full dataset, then subsample to {SUBSET_FRACTION*100:.2f}%")

    # Load using parquet conversion (avoids deprecated script issue)
    dataset = load_dataset(
        "openwebtext",
        revision="refs/convert/parquet",
        num_proc=num_proc_load_dataset
    )

    # First, sample a subset of the data to reduce processing time
    print(f"Original dataset size: {len(dataset['train']):,} documents")
    subset_size = int(len(dataset['train']) * SUBSET_FRACTION)
    print(f"Sampling {subset_size:,} documents ({SUBSET_FRACTION*100:.2f}% of full dataset)")

    dataset["train"] = dataset["train"].shuffle(seed=2357).select(range(subset_size))
    print(f"Subset dataset size: {len(dataset['train']):,} documents")

    # owt by default only contains the 'train' split, so create a test split
    # Use 5% for validation (good balance for medium-sized datasets)
    split_dataset = dataset["train"].train_test_split(test_size=0.05, seed=2357, shuffle=True)
    split_dataset['val'] = split_dataset.pop('test') # rename the test split to val

    # this results in:
    # >>> split_dataset
    # DatasetDict({
    #     train: Dataset({
    #         features: ['text'],
    #         num_rows: 8009762
    #     })
    #     val: Dataset({
    #         features: ['text'],
    #         num_rows: 4007
    #     })
    # })

    # we now want to tokenize the dataset. first define the encoding function (gpt2 bpe)
    def process(example):
        ids = enc.encode_ordinary(example['text']) # encode_ordinary ignores any special tokens
        ids.append(enc.eot_token) # add the end of text token, e.g. 50256 for gpt2 bpe
        # note: I think eot should be prepended not appended... hmm. it's called "eot" though...
        out = {'ids': ids, 'len': len(ids)}
        return out

    # tokenize the dataset
    tokenized = split_dataset.map(
        process,
        remove_columns=['text'],
        desc="tokenizing the splits",
        num_proc=num_proc,
    )

    # concatenate all the ids in each dataset into one large file we can use for training
    for split, dset in tokenized.items():
        arr_len = np.sum(dset['len'], dtype=np.uint64)
        filename = os.path.join(os.path.dirname(__file__), f'{split}.bin')
        dtype = np.uint16 # (can do since enc.max_token_value == 50256 is < 2**16)
        arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))

        # Use smaller batch count for small datasets (like val split)
        total_batches = min(1024, len(dset))

        idx = 0
        for batch_idx in tqdm(range(total_batches), desc=f'writing {filename}'):
            # Batch together samples for faster write
            batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format('numpy')
            arr_batch = np.concatenate(batch['ids'])
            # Write into mmap
            arr[idx : idx + len(arr_batch)] = arr_batch
            idx += len(arr_batch)
        arr.flush()

    # train.bin is ~17GB, val.bin ~8.5MB
    # train has ~9B tokens (9,035,582,198)
    # val has ~4M tokens (4,434,897)
    # With SUBSET_FRACTION=0.006: train.bin ~100MB, ~50M tokens

    # Save metadata for training (vocab size, etc.)
    meta = {
        'vocab_size': enc.n_vocab,
        'tokenizer': 'gpt2_bpe',
        'encoding': 'gpt2',
    }
    meta_path = os.path.join(os.path.dirname(__file__), 'meta.pkl')
    with open(meta_path, 'wb') as f:
        pickle.dump(meta, f)
    print(f"Saved metadata to {meta_path}")
    print(f"Vocab size: {meta['vocab_size']}")

    # to read the bin files later, e.g. with numpy:
    # m = np.memmap('train.bin', dtype=np.uint16, mode='r')
