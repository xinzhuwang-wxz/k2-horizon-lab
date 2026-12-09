#!/usr/bin/env python3
"""Trace one real data buffer through the pinned xLLM BestFit packer."""
import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from xllm.data.buffer_assembler.packer.packer import BestFitPacker, IGNORE_INDEX
from xllm.data.data_types import Instance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_jsonl", type=Path)
    parser.add_argument("tokenizer_json", type=Path)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--buffer-size", type=int, default=512)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    bos = tokenizer.token_to_id("<|begin_of_text|>")
    eos = tokenizer.token_to_id("<|endoftext|>")
    assert bos is not None and eos is not None
    packer = BestFitPacker(seq_len=args.seq_len, pad_id=bos)
    input_lengths = {}
    with args.training_jsonl.open(encoding="utf-8") as source:
        for row, line in enumerate(islice(source, args.buffer_size)):
            data = json.loads(line)
            tokens = tokenizer.encode(data["text"], add_special_tokens=False).ids + [eos]
            input_lengths[row] = len(tokens)
            packer.prefill("tx360-smoke", Instance(
                raw_data=None, filename=args.training_jsonl.name,
                file_pos=0, line_num=row, tokens=tokens,
            ))

    packed = packer.pack()
    rows = []
    traces = {}
    for segment, sequence in enumerate(packed):
        x, y = sequence.x, sequence.y
        mask = np.ones_like(y, dtype=bool) if sequence.mask is None else sequence.mask
        assert x.shape == y.shape == mask.shape == (args.seq_len,)
        assert np.all(y[~mask] == IGNORE_INDEX)
        # The last real target is the final source token, which is not in x.
        # If the sequence is padded, x immediately after the last real input
        # is already padding. Compare only positions with a real successor in x.
        real_positions = args.seq_len - sequence.padding_count
        active_overlap = mask[:real_positions - 1]
        assert np.array_equal(x[1:real_positions][active_overlap], y[:real_positions - 1][active_overlap])
        sources = [
            {"train_ordinal": source.line_num, "document_tokens_with_eos": input_lengths[source.line_num],
             "source_split_by_packer": source.is_truncation}
            for source in sequence.src_infos
        ]
        example = dict(
            segment=segment,
            targets=int(mask.sum()),
            padding=sequence.padding_count,
            boundary_masks=args.seq_len - int(mask.sum()) - sequence.padding_count,
            sources=sources,
        )
        rows.append(example)
        examples = {
            "first_segment": segment == 0,
            "multi_source_segment": len(sources) > 1,
            "padded_segment": sequence.padding_count > 0,
        }
        for key, match in examples.items():
            if match and key not in traces:
                first_mask = int(np.flatnonzero(~mask)[0]) if not mask.all() else 0
                positions = list(range(max(0, first_mask - 2), min(args.seq_len, first_mask + 3)))
                traces[key] = example | {
                    "window": [
                        {"position": i, "x": int(x[i]), "y": int(y[i]), "target_active": bool(mask[i])}
                        for i in positions
                    ]
                }
    if not rows:
        raise RuntimeError("The packer emitted no complete sequences")
    print(json.dumps({
        "input_file_sha256": hashlib.sha256(args.training_jsonl.read_bytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(args.tokenizer_json.read_bytes()).hexdigest(),
        "input_documents": len(input_lengths),
        "input_tokens_with_eos": sum(input_lengths.values()),
        "batch_order": "First rows in saved JSONL, without training stream shuffle",
        "seq_len": args.seq_len,
        "packed_segments_emitted": len(rows),
        "target_positions": sum(row["targets"] for row in rows),
        "padding_positions": sum(row["padding"] for row in rows),
        "boundary_mask_positions": sum(row["boundary_masks"] for row in rows),
        "pending_chunks_after_pack": len(packer.pending_chunks),
        "traces": traces,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
