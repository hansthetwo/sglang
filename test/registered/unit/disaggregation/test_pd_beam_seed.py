# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ==============================================================================
"""PD beam handoff: the prefill selection survives the metadata round trip."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.beam_search.coordinator import PD_BEAM_MAX_WIDTH
from sglang.srt.beam_search.joint_select import SelectResult
from sglang.srt.disaggregation.utils import MetadataBuffers
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _selection(width: int, *, num_survivors: int = None) -> SelectResult:
    """A prefill selection: one frontier row, so every parent is row 0."""
    survivors = width if num_survivors is None else num_survivors
    return SelectResult(
        next_tokens=torch.arange(width, dtype=torch.int64),
        parent_idx=torch.zeros(width, dtype=torch.int64),
        new_cum_logprobs=torch.arange(width, dtype=torch.float32) / 8,
        num_survivors=torch.tensor(survivors, dtype=torch.int64),
        fin_tokens=torch.zeros(0, dtype=torch.int64),
        fin_parent_idx=torch.zeros(0, dtype=torch.int64),
        fin_cum_logprobs=torch.zeros(0, dtype=torch.float32),
        num_finished=torch.tensor(0, dtype=torch.int64),
    )


def _buffers(rows: int = 2) -> MetadataBuffers:
    return MetadataBuffers(
        size=rows,
        hidden_size=4,
        hidden_states_dtype=torch.float32,
        max_sampling_mask_tokens=0,
    )


def _req(idx: int, width: int, seed: SelectResult) -> SimpleNamespace:
    return SimpleNamespace(
        metadata_buffer_index=idx,
        beam_group=SimpleNamespace(beam_width=width),
        pd_beam_seed=seed,
    )


class TestPDBeamSeedRoundTrip(CustomTestCase):
    """set_beam_seed -> get_beam_seed must reconstruct the same selection."""

    def test_round_trip_preserves_tokens_and_scores(self):
        buffers = _buffers()
        width = 4
        seed = _selection(width)
        buffers.set_beam_seed(_req(0, width, seed))

        got = buffers.get_beam_seed(0)
        self.assertIsNotNone(got)
        self.assertTrue(torch.equal(got.next_tokens, seed.next_tokens))
        self.assertTrue(torch.allclose(got.new_cum_logprobs, seed.new_cum_logprobs))
        self.assertEqual(int(got.num_survivors), int(seed.num_survivors))
        self.assertEqual(int(got.num_finished), int(seed.num_finished))

    def test_round_trip_keeps_parent_idx_all_zero(self):
        """Prefill runs on a one-row frontier, so decode must rebuild zeros."""
        buffers = _buffers()
        buffers.set_beam_seed(_req(0, 3, _selection(3)))

        got = buffers.get_beam_seed(0)
        self.assertTrue(torch.equal(got.parent_idx, torch.zeros(3, dtype=torch.int64)))
        self.assertEqual(got.fin_tokens.numel(), 0)

    def test_rows_are_independent(self):
        """Two live beam requests must not read each other's slots."""
        buffers = _buffers()
        buffers.set_beam_seed(_req(0, 2, _selection(2)))
        buffers.set_beam_seed(_req(1, 3, _selection(3)))

        first = buffers.get_beam_seed(0)
        second = buffers.get_beam_seed(1)
        self.assertEqual(first.next_tokens.numel(), 2)
        self.assertEqual(second.next_tokens.numel(), 3)

    def test_untouched_row_reads_as_none(self):
        """A normal (non-beam) request must not decode a phantom seed."""
        buffers = _buffers()
        self.assertIsNone(buffers.get_beam_seed(0))

    def test_partial_frontier_survives(self):
        """A short frontier means the group finishes; that count must carry."""
        buffers = _buffers()
        buffers.set_beam_seed(_req(0, 4, _selection(4, num_survivors=2)))

        got = buffers.get_beam_seed(0)
        self.assertEqual(int(got.num_survivors), 2)

    def test_full_width_is_accepted(self):
        buffers = _buffers()
        width = PD_BEAM_MAX_WIDTH
        buffers.set_beam_seed(_req(0, width, _selection(width)))

        got = buffers.get_beam_seed(0)
        self.assertEqual(got.next_tokens.numel(), width)

    def test_seed_without_group_is_ignored(self):
        """A request that lost its group must not write beam slots."""
        buffers = _buffers()
        req = _req(0, 4, _selection(4))
        req.beam_group = None
        buffers.set_beam_seed(req)

        self.assertIsNone(buffers.get_beam_seed(0))


if __name__ == "__main__":
    unittest.main()
