# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA adapter")


@pytest.mark.parametrize("rank", [0, 3, 7])
@pytest.mark.parametrize(
    "lengths", [[0, 1, 2, 3, 16, 64, 0, 17], [2048] + [1] * 15, [1, 2] * 8, [0] * 4]
)
def test_batched_oe_preserves_request_history(monkeypatch, rank, lengths):
    import os

    from transformers import AutoConfig

    # This test uses a checkpoint's HF hash implementation with small tables.
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    from vllm.models.iquest_m2 import model

    checkpoint = os.getenv("M2_OE_TEST_MODEL")
    if not checkpoint:
        pytest.skip("Set M2_OE_TEST_MODEL to the small M2 checkpoint fixture")
    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    cls = get_class_from_dynamic_module("modeling_m2.M2ForCausalLM", checkpoint)
    import sys

    hf = sys.modules[cls.__module__]
    with torch.device("meta"):
        oe = hf.M2OverEncoding(config)
    monkeypatch.setattr(
        model, "get_tp_group", lambda: SimpleNamespace(world_size=8, rank_in_group=rank)
    )
    table = model.M2OEEmbedding(oe.offsets, config.oe_n_embed_per_ngram).bfloat16()
    torch.manual_seed(82)
    values = torch.randn(oe.offsets[-1], config.oe_n_embed_per_ngram).bfloat16()
    table.load_table(values)
    assert table.weight.data_ptr() != values.data_ptr()
    oe.embedding = table
    owner = SimpleNamespace(config=config, over_encoding=oe)
    ids = torch.randint(0, config.vocab_size, (sum(lengths),))
    lookback = torch.randint(
        -3, config.vocab_size, (len(lengths), config.oe_max_ngram_size - 1)
    )
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    expected = torch.zeros(
        sum(lengths) + 8,
        table.local_heads * table.weight.shape[1],
        dtype=torch.bfloat16,
    )
    for request, length in enumerate(lengths):
        if not length:
            continue
        history = lookback[request].flip(0)
        history = history.masked_fill(history < 0, config.oe_pad_token_id)
        tokens = torch.cat((history, ids[starts[request] : starts[request + 1]]))
        hashes = oe._ngram_tokens(tokens[None])[
            0, table.first_head : table.first_head + table.local_heads, -length:
        ]
        expected[starts[request] : starts[request + 1]].copy_(
            torch.nn.functional.embedding(
                hashes.T - table.first_row, table.weight
            ).flatten(1)
        )
    actual = torch.full_like(expected, 99)
    model.M2Model.prepare_oe_rows(owner, ids, starts, lookback, actual)
    assert torch.equal(actual, expected)
    before = table.weight.clone()
    values.zero_()
    assert torch.equal(table.weight, before)
