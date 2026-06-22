"""
Synthetic sequence tasks designed to stress-test long-range memory.

- CopyingTask:         Copy the first K tokens to the last K positions.
                       Transformer: trivially attends to prefix. Mamba: must compress prefix into state.
- SelectiveCopyTask:   Like copying, but only marked tokens should be copied.
                       Highlights Mamba's selective gating over S4's fixed convolution.
- AssociativeRecall:   Given (key, value) pairs followed by a query key, predict the value.
                       Tests in-context associative memory — Mamba handles this via selective B/C.
"""

import torch
from torch.utils.data import Dataset


class CopyingTask(Dataset):
    """
    Input:  [t_0, ..., t_{K-1}, PAD * (L - 2K), t_0, ..., t_{K-2}]
    Target: [PAD * (L - K + 1), t_0, ..., t_{K-1}]

    The model must reproduce the first K tokens at the end of the sequence.
    With long gaps (L >> K) this becomes hard for Transformers at inference time
    but Mamba can losslessly compress the prefix into its state.
    """

    def __init__(self, n_samples: int, seq_len: int, n_tokens: int = 10, n_copy: int = 10):
        assert seq_len > 2 * n_copy, "sequence too short for copying task"
        self.n_samples = n_samples
        self.seq_len = seq_len
        self.n_tokens = n_tokens
        self.n_copy = n_copy
        self.pad_id = n_tokens   # extra token for padding

    def __len__(self):
        return self.n_samples

    def __getitem__(self, _):
        tokens = torch.randint(0, self.n_tokens, (self.n_copy,))
        pad_len = self.seq_len - 2 * self.n_copy
        pad = torch.full((pad_len,), self.pad_id, dtype=torch.long)
        # marker slots (all pad_id) where the model should reproduce tokens
        markers = torch.full((self.n_copy,), self.pad_id, dtype=torch.long)
        inp = torch.cat([tokens, pad, markers])       # length = seq_len
        tgt_prefix = torch.full((self.seq_len - self.n_copy,), self.pad_id, dtype=torch.long)
        tgt = torch.cat([tgt_prefix, tokens])         # length = seq_len
        return inp, tgt


class SelectiveCopyTask(Dataset):
    """
    Tokens preceded by a marker sentinel must be copied to the output.
    This isolates the selective filtering ability (B/C input-dependence in Mamba).
    """

    MARKER = -1  # replaced with vocab_size in __getitem__

    def __init__(self, n_samples: int, seq_len: int, n_tokens: int = 10, n_select: int = 10):
        self.n_samples = n_samples
        self.seq_len = seq_len
        self.n_tokens = n_tokens
        self.n_select = n_select
        self.marker_id = n_tokens
        self.pad_id = n_tokens + 1

    def __len__(self):
        return self.n_samples

    def __getitem__(self, _):
        inp = torch.full((self.seq_len,), self.pad_id, dtype=torch.long)
        tgt = torch.full((self.seq_len,), self.pad_id, dtype=torch.long)

        # Place n_select marked tokens at random positions in the first half
        positions = torch.randperm(self.seq_len // 2)[: self.n_select].sort().values
        selected_tokens = torch.randint(0, self.n_tokens, (self.n_select,))

        for i, pos in enumerate(positions):
            inp[pos] = self.marker_id
            if pos + 1 < self.seq_len:
                inp[pos + 1] = selected_tokens[i]

        # Target: reproduce selected tokens at end of sequence (right-aligned)
        tgt[self.seq_len - self.n_select :] = selected_tokens
        return inp, tgt


class AssociativeRecallTask(Dataset):
    """
    Sequence: [k1, v1, k2, v2, ..., kM, vM, DELIM, q_key]
    Target:   predict v for the q_key at the last position.

    Tests whether the model can store and retrieve key-value pairs from context.
    """

    def __init__(self, n_samples: int, n_kvpairs: int, n_tokens: int = 20):
        self.n_samples = n_samples
        self.n_kvpairs = n_kvpairs
        self.n_tokens = n_tokens
        self.delim_id = n_tokens
        self.seq_len = 2 * n_kvpairs + 2   # pairs + delimiter + query

    def __len__(self):
        return self.n_samples

    def __getitem__(self, _):
        keys = torch.randperm(self.n_tokens)[: self.n_kvpairs]
        values = torch.randint(0, self.n_tokens, (self.n_kvpairs,))
        kv = torch.stack([keys, values], dim=1).flatten()  # [k1,v1,k2,v2,...]
        query_idx = torch.randint(0, self.n_kvpairs, (1,)).item()
        query_key = keys[query_idx]
        answer = values[query_idx]

        inp = torch.cat([kv, torch.tensor([self.delim_id, query_key])])
        return inp, answer
