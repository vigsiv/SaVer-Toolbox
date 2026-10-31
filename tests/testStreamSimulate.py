"""stream_simulate: chunked regeneration of large datasets from one advancing RNG stream."""
import numpy as np

import saverToolbox.tubeUtils as tu


def toy_simulate(N, T, rng, scale=1.0, dtype=np.float64):
    """Stand-in system: ``(2, N, T)`` standard-normal draws times ``scale``."""
    return (scale * rng.standard_normal((2, N, T))).astype(dtype)


class TestStreamSimulate:
    """``tubeUtils.stream_simulate`` yields N trajectories in chunks drawn in turn from one generator."""

    def test_chunks_concatenate_to_total_N_with_remainder_last(self):
        """Chunks hold ``chunk`` trajectories, any shorter remainder comes last, and the sizes add up to N,
        also when N is a multiple of ``chunk`` (no remainder), smaller than ``chunk`` or 0."""
        chunks = list(tu.stream_simulate(toy_simulate, 25, 7, np.random.default_rng(5), T=4))
        assert [c.shape for c in chunks] == [(2, 7, 4)] * 3 + [(2, 4, 4)]
        x = np.concatenate(chunks, axis=1)
        assert x.shape == (2, 25, 4)
        # exact multiple: no remainder chunk; total smaller than chunk: one chunk
        assert [c.shape[1] for c in tu.stream_simulate(toy_simulate, 21, 7, np.random.default_rng(5), T=4)] == [7, 7, 7]
        assert [c.shape[1] for c in tu.stream_simulate(toy_simulate, 5, 7, np.random.default_rng(5), T=4)] == [5]
        assert sum(c.shape[1] for c in tu.stream_simulate(toy_simulate, 0, 7, np.random.default_rng(5), T=4)) == 0

    def test_chunks_are_fresh_draws_from_one_advancing_stream(self):
        """The generator advances between chunks: the 21 initial states of three chunks are all distinct."""
        chunks = list(tu.stream_simulate(toy_simulate, 21, 7, np.random.default_rng(5), T=4))
        rows = np.concatenate(chunks, axis=1)[:, :, 0].T
        assert len({tuple(r) for r in rows}) == 21          # no repeated initial states

    def test_keyword_arguments_reach_every_chunk(self):
        """Extra keyword arguments reach every call: ``T=6`` sets the shape and ``scale=0.0`` zeroes
        each chunk."""
        for c in tu.stream_simulate(toy_simulate, 10, 4, np.random.default_rng(1), T=6, scale=0.0):
            assert c.shape[0] == 2 and c.shape[2] == 6
            assert not c.any()                              # scale=0 arrived: an all-zero chunk

    def test_deterministic_given_seed_and_chunk(self):
        """The same seed and chunk size give identical data, and a different seed gives different data."""
        a = np.concatenate(list(tu.stream_simulate(toy_simulate, 25, 7, np.random.default_rng(5), T=4)), axis=1)
        b = np.concatenate(list(tu.stream_simulate(toy_simulate, 25, 7, np.random.default_rng(5), T=4)), axis=1)
        c = np.concatenate(list(tu.stream_simulate(toy_simulate, 25, 7, np.random.default_rng(6), T=4)), axis=1)
        assert np.array_equal(a, b)
        assert not np.array_equal(a, c)

    def test_float32_chunks(self):
        """float32 chunks keep their dtype and shapes and are reproduced exactly from the same seed."""
        chunks = list(tu.stream_simulate(toy_simulate, 10, 4, np.random.default_rng(3), T=5, dtype=np.float32))
        assert [c.shape for c in chunks] == [(2, 4, 5), (2, 4, 5), (2, 2, 5)]
        assert all(c.dtype == np.float32 for c in chunks)
        again = list(tu.stream_simulate(toy_simulate, 10, 4, np.random.default_rng(3), T=5, dtype=np.float32))
        assert all(np.array_equal(a, b) for a, b in zip(chunks, again))
