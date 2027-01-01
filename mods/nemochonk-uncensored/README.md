# nemochonk-uncensored

Builds OpenUncensored's NemoChonk-Nano-95B-A7B-Uncensored from Mistral's official
checkpoint the first time the recipe starts, then reuses it.

- Downloads only the 1 MB edit file (pinned revision, SHA-256 checked) and applies
  it with `apply_edit.py`, OpenUncensored's script, vendored after review: torch
  and safetensors only, no network, no pickle.
- The edit removes a rank-3 refusal direction from the residual writers of blocks
  8-35 (`W' = W - s·B·Bᵀ·W`, s = 1.15). Experts and the MTP drafter are unchanged.
- Writes `~/.cache/huggingface/local/NemoChonk-Nano-95B-A7B-Uncensored` (59 GB)
  and checks it against the published shard hashes.

License: the Mistral 5 Ecosystem Open-Weight License, as for the original model.
