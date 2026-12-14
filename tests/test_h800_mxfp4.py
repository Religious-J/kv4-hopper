"""Bitwise regression checks for the H800 MXFP4 CUDA Graph paths."""

import math

import pytest
import torch

from kv4_hopper.cuda import decode_fp4, merge, store_fp4
from kv4_hopper.cuda.store_fp4 import StoreMXFP4

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA H800",
    reason="requires the H800 MXFP4 dispatch",
)


def _cache(hkv, lengths, table_pages):
    lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    counts = [(n + 63) // 64 for n in lengths]
    page_count = sum(counts) + 1
    pages = torch.full((page_count, hkv, 8704), 255, dtype=torch.uint8, device="cuda")
    ids = torch.randperm(page_count, dtype=torch.int32, device="cuda")
    table = ids[-1].expand(len(lengths), max(table_pages, max(counts))).clone()
    store = StoreMXFP4("cuda", rot_k=True, c=0.156)
    offset = 0
    for row, (length, count) in enumerate(zip(lengths, counts)):
        active = ids[offset : offset + count]
        table[row, :count] = active
        i = torch.arange(length, device="cuda")
        slots = active[i // 64].long() * 64 + i % 64
        key = torch.randn(length, hkv, 128, dtype=torch.bfloat16, device="cuda")
        store(key, torch.randn_like(key), slots, pages)
        offset += count
    return (pages, table, lens), store.decode_args(1 / math.sqrt(128))


def _check(actual, expected, bit_dtype):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(actual.view(bit_dtype), expected.view(bit_dtype))


@torch.inference_mode()
@pytest.mark.parametrize(("n", "layout"), ((1, "contiguous"), (33, "qkv"), (67, "qkv"), (64, "gapped")))
def test_h800_mxfp4_store_projection_views(n, layout):
    torch.manual_seed(83)
    hkv = 4
    if layout == "qkv":
        projection = torch.randn(n, 9 * hkv, 128, device="cuda", dtype=torch.bfloat16)
        key, value = projection[:, -2 * hkv : -hkv], projection[:, -hkv:]
    else:
        width = 256 if layout == "gapped" else 128
        key, value = [torch.randn(n, hkv, width, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        if layout == "gapped":
            key, value = key[..., ::2], value[..., ::2]
    store = StoreMXFP4("cuda", rot_k=True, c=0.156)
    slots = torch.arange(n, device="cuda", dtype=torch.int64)
    slots[1::13] = -1
    mu = torch.randn(hkv, 128, device="cuda")
    initial = torch.randint(0, 256, ((n + 63) // 64 + 2, hkv, 8704), device="cuda", dtype=torch.uint8)
    actual, expected = initial.clone(), initial.clone()

    def reference():
        store_fp4.ext().store_mxfp4(
            key.contiguous(), value.contiguous(), slots, expected, *store.tabs, mu, store.rot_k, store.c
        )

    store(key, value, slots, actual, mu)
    reference()
    assert torch.equal(actual, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        store(key, value, slots, actual, mu)
    actual.copy_(initial)
    expected.copy_(initial)
    slots.copy_(torch.where(slots < 0, slots, slots + 64))
    key.mul_(0.75)
    value.mul_(1.125)
    graph.replay()
    reference()
    assert torch.equal(actual, expected)


@torch.inference_mode()
def test_h800_mxfp4_store_with_nonstandard_value_word_pairs(monkeypatch):
    torch.manual_seed(91)
    monkeypatch.setenv("KV4_STORE_V1", "1")
    n, hkv = 67, 4
    projection = torch.randn(n, 9 * hkv, 128, device="cuda", dtype=torch.bfloat16)
    key, value = projection[:, -2 * hkv : -hkv], projection[:, -hkv:]
    slots = torch.arange(n, device="cuda", dtype=torch.int64)
    store = StoreMXFP4("cuda", rot_k=True, c=0.156)
    tables = list(store.tabs)
    for i in (2, 3):
        layout = tables[i].view(64, 128).clone()
        layout[:, [0, 19, 32]] = layout[:, [19, 32, 0]]
        tables[i] = layout.view_as(tables[i])
    store.tabs = tuple(tables)

    initial = torch.randint(0, 256, (2, hkv, 8704), device="cuda", dtype=torch.uint8)
    actual, expected = initial.clone(), initial.clone()
    store(key, value, slots, actual)
    store_fp4.ext().store_mxfp4(
        key.contiguous(), value.contiguous(), slots, expected, *store.tabs, store.empty, store.rot_k, store.c
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("heads", (4, 7))
def test_h800_mxfp4_split16_merge_with_few_heads(heads):
    torch.manual_seed(79)
    hkv = 4
    padded_heads = 4 if heads == 4 else 8
    partials = torch.randn(1, hkv, 16, padded_heads, 128, device="cuda")
    stats = torch.randn(1, hkv, 16, padded_heads, 2, device="cuda")
    stats[..., 1].abs_()
    stats[:, :, 5, :, 0] = -torch.inf
    stats[:, :, 5, :, 1] = 0
    merger = merge.ext()
    expected = merger.merge(partials, stats).reshape(1, hkv, padded_heads, 128)
    expected = expected[:, :, :heads].reshape(1, hkv * heads, 128)
    actual = merger.merge_mxfp4(partials, stats, heads)
    assert actual is not None
    _check(actual, expected, torch.int16)


@torch.inference_mode()
@pytest.mark.parametrize("heads", (4, 7))
def test_h800_mxfp4_single_request_split_overlap(heads):
    torch.manual_seed(29)
    hkv = 4
    cache, scale = _cache(hkv, (9025,), 256)
    query = torch.randn(1, hkv * heads, 128, dtype=torch.bfloat16, device="cuda")
    decoder, merger = decode_fp4.ext(), merge.ext()
    padded_heads = 4 if heads == 4 else 8

    def baseline():
        qh = merge.prep_q_rot(query, hkv, True)
        partials = decoder.decode_fp4_paged(*cache, qh, *scale, 16, True, 0, padded_heads)
        return merger.merge(*partials).view(1, hkv, padded_heads, 128)[:, :, :heads].reshape_as(query)

    def overlapped():
        partials = decoder.decode_mxfp4_paged_q(*cache, query, *scale, 16, heads)
        return merger.merge_mxfp4(*partials, heads)

    _check(overlapped(), baseline(), torch.int16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = overlapped()
    for length in (0, 257, 4095, 9025):
        cache[2].fill_(length)
        query.mul_(0.875)
        graph.replay()
        _check(actual, baseline(), torch.int16)


@torch.inference_mode()
@pytest.mark.parametrize(("heads", "splits"), ((4, 1), (7, 1), (4, 4), (7, 16)))
def test_h800_mxfp4_decode_into_padded_output(heads, splits):
    torch.manual_seed(101)
    hkv = 4
    cache, scale = _cache(hkv, (513,), 16)
    query = torch.randn(1, hkv * heads, 128, dtype=torch.bfloat16, device="cuda")
    padded = torch.full((3, hkv * heads, 128), -53.0, dtype=torch.bfloat16, device="cuda")
    target = padded[1:2]
    decoder, merger = decode_fp4.ext(), merge.ext()
    compact = heads == 7

    def expected():
        if splits == 1:
            return decoder.decode_mxfp4_paged_single_q(*cache, query, *scale, heads)
        partials = decoder.decode_mxfp4_paged_q(*cache, query, *scale, splits, heads)
        return merger.merge_mxfp4(*partials, heads) if compact else merger.merge(*partials)

    def forward_into():
        if splits == 1:
            assert decoder.decode_mxfp4_paged_single_q_into(*cache, query, *scale, heads, target)
        else:
            partials = decoder.decode_mxfp4_paged_q(*cache, query, *scale, splits, heads)
            assert merger.merge_mxfp4_into(*partials, heads, target, compact)

    forward_into()
    _check(target, expected(), torch.int16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward_into()
    query.mul_(1.125)
    cache[2].fill_(257)
    graph.replay()
    _check(target, expected(), torch.int16)
    assert (padded[0] == -53.0).all() and (padded[2] == -53.0).all()

    if splits == 1:
        assert not decoder.decode_mxfp4_paged_single_q_into(*cache, query, *scale, heads, query)
    else:
        partials = decoder.decode_mxfp4_paged_q(*cache, query, *scale, splits, heads)
        storage = torch.full((1 + target.numel(),), -53.0, dtype=torch.bfloat16, device="cuda")
        assert not merger.merge_mxfp4_into(*partials, heads, storage[1:].view_as(target), compact)
        assert (storage == -53.0).all()


@torch.inference_mode()
@pytest.mark.parametrize("heads", (4, 7))
def test_h800_mxfp4_adaptive_split_tracks_graph_lengths(heads):
    torch.manual_seed(113)
    hkv, cutoff = 4, 32768
    cache, scale = _cache(hkv, (cutoff + 129,), 528)
    pages, table, lens = cache
    query = torch.randn(1, hkv * heads, 128, dtype=torch.bfloat16, device="cuda")
    padded = torch.full((3, hkv * heads, 128), -53.0, dtype=torch.bfloat16, device="cuda")
    target = padded[1:2]
    decoder, merger = decode_fp4.ext(), merge.ext()

    def adaptive():
        partials = decoder.decode_mxfp4_paged_adaptive_split_q(*cache, query, *scale, heads, cutoff)
        assert partials is not None
        assert merger.merge_mxfp4_adaptive(*partials, lens, heads, cutoff, target) is not None

    def fixed(length):
        splits = 16 if length < cutoff else 32
        partials = decoder.decode_mxfp4_paged_q(*cache, query, *scale, splits, heads)
        return merger.merge_mxfp4(*partials, heads)

    adaptive()
    _check(target, fixed(cutoff + 129), torch.int16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        adaptive()
    for length in (257, cutoff - 1, cutoff, cutoff + 1, 4095, cutoff + 129):
        lens.fill_(length)
        query.mul_(0.9375)
        graph.replay()
        _check(target, fixed(length), torch.int16)
    assert (padded[0] == -53.0).all() and (padded[2] == -53.0).all()

    narrow = table[:, :511].contiguous()
    assert decoder.decode_mxfp4_paged_adaptive_split_q(pages, narrow, lens, query, *scale, heads, cutoff) is None

    storage = torch.empty(1 + target.numel() // 2, dtype=torch.int32, device="cuda")
    aliased_lengths = storage[:1]
    aliased_lengths.copy_(lens)
    aliased_output = storage.view(torch.bfloat16)[2:].view_as(target)
    partials = decoder.decode_mxfp4_paged_adaptive_split_q(
        pages, table, aliased_lengths, query, *scale, heads, cutoff
    )
    assert merger.merge_mxfp4_adaptive(*partials, aliased_lengths, heads, cutoff, aliased_output) is None


@torch.inference_mode()
@pytest.mark.parametrize("batch", (33, 64))
def test_h800_mxfp4_single_split_order_tracks_graph_lengths(batch):
    torch.manual_seed(139)
    hkv, heads = 8, 4
    lengths = tuple(4171 if i % 2 else 257 for i in range(batch))
    cache, scale = _cache(hkv, lengths, 96)
    _, table, lens = cache
    initial_table = table.clone()
    original_lengths = lens.clone()
    q = torch.randn(batch, hkv * 6, 128, device="cuda", dtype=torch.bfloat16)[:, :hkv * heads]
    output = torch.empty((batch, hkv * heads, 128), device="cuda", dtype=torch.bfloat16)
    decoder = decode_fp4.ext()

    def step():
        assert decoder.decode_mxfp4_paged_single_q_into(*cache, q, *scale, heads, output)
        return decoder.decode_mxfp4_paged_single_q(*cache, q, *scale, heads)

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        allocated = step()
    for shift in (0, 1, batch // 2):
        table.copy_(initial_table.roll(shift, dims=0))
        lens.copy_(original_lengths.roll(shift))
        lens[::5] = 0
        q.mul_(1.0625)
        graph.replay()
        prepared = merge.prep_q_rot(q, hkv, True)
        reference = decoder.decode_mxfp4_paged_single(*cache, prepared, *scale, heads)
        _check(allocated, reference, torch.int16)
        _check(output, reference, torch.int16)


@torch.inference_mode()
def test_h800_mxfp4_mixed_split_tracks_graph_lengths():
    torch.manual_seed(137)
    batch, hkv, heads = 32, 8, 4
    long_len, short_len, cap = 65536, 257, 32
    cache, scale = _cache(hkv, (long_len,) + (1024,) * (batch - 1), 1024)
    pages, table, lens = cache
    initial_table = table.clone()
    projection = torch.randn(batch, hkv * 6, 128, device="cuda", dtype=torch.bfloat16)
    query = projection[:, :hkv * heads]
    padded = torch.full((batch + 2, hkv * heads, 128), -53.0, device="cuda", dtype=torch.bfloat16)
    target = padded[1:-1]
    decoder, merger = decode_fp4.ext(), merge.ext()

    previous = None
    graphs = []
    for _ in range(2):
        decoder.decode_mxfp4_mixed_q(*cache, query, *scale, cap, target)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            plan = decoder.prepare_mxfp4_mixed(lens, cap, previous)
            assert plan is not None and plan is not previous
            assert decoder.prepare_mxfp4_mixed(lens, cap, plan) is plan
            actual = decoder.decode_mxfp4_mixed_q(*cache, query, *scale, cap, target, plan)
            assert actual.data_ptr() == target.data_ptr()
        previous = plan
        graphs.append(graph)

    for row in (0, None, batch - 1, batch // 2, None):
        shift = row or 0
        table.copy_(initial_table.roll(shift, dims=0))
        lens.fill_(short_len)
        if row is not None:
            lens[row] = long_len
        query.mul_(0.875)
        expected = decoder.decode_mxfp4_paged_single_q(*cache, query, *scale, heads)
        if row is not None:
            region = slice(row, row + 1)
            split = decoder.decode_mxfp4_paged_q(
                pages, table[region], lens[region], query[region], *scale, cap, heads
            )
            expected[region].copy_(merger.merge(*split))
        for graph in graphs:
            graph.replay()
            _check(target, expected, torch.int16)
    assert (padded[0] == -53.0).all() and (padded[-1] == -53.0).all()

    assert decoder.decode_mxfp4_mixed_q(pages, table[:, :127].contiguous(), lens, query, *scale, cap) is None
    storage = torch.empty(target.numel() + 1, device="cuda", dtype=torch.bfloat16)
    assert decoder.decode_mxfp4_mixed_q(*cache, query, *scale, cap, storage[1:].view_as(target)) is None


def test_h800_mxfp4_four_split_merge():
    torch.manual_seed(128)
    b, hkv, heads = 16, 4, 7
    partials = torch.randn(b, hkv, 4, 8, 128, device="cuda")
    stats = torch.randn(b, hkv, 4, 8, 2, device="cuda")
    stats[..., 1].abs_()
    stats[::3, :, -1, :, 0] = -torch.inf
    stats[::3, :, -1, :, 1] = 0
    merger = merge.ext()
    expected = merger.merge(partials, stats).view(b, hkv, 8, 128)[:, :, :heads]
    result = merger.merge_mxfp4(partials, stats, heads)
    _check(result, expected.reshape(b, hkv * heads, 128), torch.int16)


@torch.inference_mode()
@pytest.mark.parametrize("heads", (3, 7))
@pytest.mark.parametrize("qkv_view", (False, True))
def test_h800_mxfp4_fused_query_and_merge(heads, qkv_view):
    torch.manual_seed(71)
    hkv = 4
    longest = 4353 if qkv_view else 513
    cache, scale = _cache(hkv, (1, 65, 258, longest), 256 if qkv_view else 0)
    projection_heads = heads + 2 if qkv_view else heads
    projection = torch.randn(4, hkv * projection_heads, 128, dtype=torch.bfloat16, device="cuda")
    query = projection[:, : hkv * heads]
    assert query.is_contiguous() != qkv_view
    decoder, merger = decode_fp4.ext(), merge.ext()
    padded_heads = 4 if heads <= 4 else 8

    def baseline(splits):
        qh = merge.prep_q_rot(query, hkv, True)
        partials = decoder.decode_fp4_paged(*cache, qh, *scale, splits, True, 0, padded_heads)
        output = merger.merge(*partials).reshape(4, hkv, padded_heads, 128)
        return partials, output[:, :, :heads].reshape(4, hkv * heads, 128)

    def fused():
        one = decoder.decode_mxfp4_paged_single_q(*cache, query, *scale, heads)
        partials = decoder.decode_mxfp4_paged_q(*cache, query, *scale, 3, heads)
        assert one is not None and partials is not None
        packed = merger.merge_mxfp4(*partials, heads)
        assert packed is not None
        return one, partials, packed

    def check(result):
        one, partials, packed = result
        ref_partials, ref_packed = baseline(3)
        _check(one, baseline(1)[1], torch.int16)
        for value, ref in zip(partials, ref_partials):
            _check(value, ref, torch.int32)
        _check(packed, ref_packed, torch.int16)

    check(fused())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fused()
    replay_lengths = (1, 0, 129, 4096 if qkv_view else 512)
    cache[2].copy_(torch.tensor(replay_lengths, device="cuda", dtype=torch.int32))
    query.mul_(0.5)
    graph.replay()
    check(result)
