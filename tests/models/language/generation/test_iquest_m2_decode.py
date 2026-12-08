# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

from vllm.config import SpeculativeConfig
from vllm.models.iquest_m2.ops import apply_rope, attention_reference

if torch.cuda.is_available():
    from vllm.models.iquest_m2.decode import attend, index_scores


def test_mtp_config_selects_native_proposer():
    config = PretrainedConfig(architectures=["M2ForCausalLM"], mtp_num_layers=1)
    config.model_type = "m2"
    draft = SpeculativeConfig.hf_config_override(config)
    assert draft.model_type == "m2_mtp"
    assert draft.architectures == ["M2MTP"]
    assert draft.n_predict == 1  # Reused serially; this is not the draft step limit.


@pytest.mark.parametrize("count", [0, 2])
def test_mtp_config_rejects_different_checkpoint_depth(count):
    config = PretrainedConfig(architectures=["M2ForCausalLM"], mtp_num_layers=count)
    config.model_type = "m2"
    with pytest.raises(ValueError, match="one checkpoint"):
        SpeculativeConfig.hf_config_override(config)


def _cache(keys, values=None):
    length, heads, dim = keys.shape
    block_size = 16
    pages = torch.randperm((length + 15) // 16, device="cuda").int()
    cache = torch.zeros(
        len(pages), heads, block_size, 2 * dim, device="cuda", dtype=torch.bfloat16
    )
    tokens = torch.arange(length, device="cuda")
    cache[pages[tokens // 16].long(), :, tokens % 16, :dim] = keys
    if values is not None:
        cache[pages[tokens // 16].long(), :, tokens % 16, dim:] = values
    return cache, pages[None]


def _sparse_reference(query, keys, values, ids, positions, sink):
    groups = query.shape[1] // keys.shape[1]
    k = keys.repeat_interleave(groups, 1)[ids.long()].float()
    v = values.repeat_interleave(groups, 1)[ids.long()].float()
    scores = torch.einsum("qhd,qkhd->qhk", query.float(), k) * query.shape[-1] ** -0.5
    scores.masked_fill_(~(ids <= positions[:, None])[:, None], -torch.inf)
    result = torch.einsum("qhk,qkhd->qhd", scores.softmax(-1), v)
    sink_scores = (
        torch.einsum(
            "qhd,nhd->qhn", query.float(), sink.repeat_interleave(groups, 1).float()
        )
        * query.shape[-1] ** -0.5
    )
    result *= torch.sigmoid(
        torch.logsumexp(scores, -1) - torch.logsumexp(sink_scores, -1)
    )[..., None]
    return result.bfloat16()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("sparse", [False, True])
def test_decode_graph_reads_updated_positions_and_query(sparse):
    torch.manual_seed(19)
    dim = 128
    query = torch.randn(3, 6, dim, dtype=torch.bfloat16, device="cuda")
    keys = torch.randn(17, 2, dim, dtype=torch.bfloat16, device="cuda")
    values = torch.randn_like(keys)
    sink = torch.randn(2, 2, dim, dtype=torch.bfloat16, device="cuda")
    cache, table = _cache(keys, values)
    positions = torch.tensor([10, 11, 12], device="cuda")
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3], device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor([13], device="cuda", dtype=torch.int32),
        block_table=table,
    )
    selected = (
        (
            torch.tensor([0, 1, 3, 5, 7, 12, 13, 16], device="cuda", dtype=torch.int32)[
                None
            ]
            .expand(3, -1)
            .contiguous()
        )
        if sparse
        else None
    )
    output = torch.empty_like(query)
    attend(
        query, cache, meta, positions, output, sink=sink, window=8, selected=selected
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        attend(
            query,
            cache,
            meta,
            positions,
            output,
            sink=sink,
            window=8,
            selected=selected,
        )
    positions.add_(4)
    meta.seq_lens.add_(4)
    query.copy_(torch.randn_like(query))
    graph.replay()
    if sparse:
        expected = _sparse_reference(query, keys, values, selected, positions, sink)
    else:
        expected = attention_reference(
            query,
            keys,
            values,
            positions=positions,
            scale=dim**-0.5,
            sink=sink,
            window=8,
        )
    torch.testing.assert_close(output, expected, atol=0.002, rtol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("length", [3, 4, 5, 513, 4097])
def test_indexer_partial_pool_strided_heads(length):
    torch.manual_seed(23)
    dim = 128
    raw = torch.randn(length, dim, device="cuda", dtype=torch.bfloat16)
    count = min(3, length)
    query = torch.randn(count, 8, dim, device="cuda", dtype=torch.bfloat16)
    weights = torch.ones(count, 8, device="cuda", dtype=torch.bfloat16)
    if length != 513:
        query, weights = query[:, 4:], weights[:, 4:]
    positions = torch.arange(length - count, length, device="cuda")
    cache, table = _cache(raw[:, None])
    meta = SimpleNamespace(
        query_start_loc=torch.tensor([0, count], device="cuda", dtype=torch.int32),
        seq_lens=torch.tensor([length], device="cuda", dtype=torch.int32),
        block_table=table,
    )
    gamma = torch.randn(dim, device="cuda", dtype=torch.bfloat16)
    inv = 10000000.0 ** (
        -torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64
    )
    indexer = SimpleNamespace(
        head_dim=dim,
        rope_dim=64,
        k_norm=SimpleNamespace(weight=gamma),
        rotary_emb=SimpleNamespace(inv_freq=inv),
    )
    got = index_scores(
        query,
        weights,
        SimpleNamespace(kv_cache=cache),
        meta,
        positions,
        indexer,
        131072 if length == 5 else length,
        1e-6,
    )
    starts = torch.arange((length + 3) // 4, device="cuda") * 4
    ends = torch.minimum(starts[None] + 4, positions[:, None] + 1).clamp(max=length)
    prefix = torch.nn.functional.pad(raw.float().cumsum(0), (0, 0, 1, 0))
    mean = (
        (prefix[ends] - prefix[starts][None])
        / (ends - starts[None]).clamp_min(1)[..., None]
    ).bfloat16()
    normalized = (
        mean
        * torch.rsqrt(mean.float().square().mean(-1, keepdim=True) + 1e-6).bfloat16()
    )
    normalized = normalized * gamma
    pooled_positions = starts[None].expand(count, -1)
    key = apply_rope(
        normalized.reshape(-1, 1, dim),
        pooled_positions.reshape(-1),
        dim=64,
        theta=10000000.0,
    ).reshape(count, -1, dim)
    expected = (
        torch.einsum("qhd,qbd->qhb", query.float(), key.float()).relu().sum(1)
        * dim**-0.5
    )
    expected.masked_fill_(starts[None] > positions[:, None], -torch.inf)
    if length == 5:
        expected = torch.nn.functional.pad(
            expected, (0, got.shape[1] - expected.shape[1]), value=-torch.inf
        )
    torch.testing.assert_close(got, expected, rtol=0.01, atol=0.04)
