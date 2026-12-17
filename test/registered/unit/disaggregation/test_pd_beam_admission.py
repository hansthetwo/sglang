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
"""PD beam admission: what a beam request must satisfy before it is served."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.beam_search.coordinator import PD_BEAM_MAX_WIDTH, BeamCoordinator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _disagg(max_width: int):
    """A get_disagg() stand-in pinned to one beam width limit."""
    return SimpleNamespace(
        disaggregation_mode="prefill",
        disaggregation_beam_max_width=max_width,
    )


def _req(bootstrap_host="127.0.0.1"):
    return SimpleNamespace(bootstrap_host=bootstrap_host)


class TestPDBeamAdmission(CustomTestCase):
    """_validate_pd_beam rejects what decode could never continue from."""

    def _validate(self, *, max_width, beam_width, bootstrap_host="127.0.0.1"):
        with mock.patch(
            "sglang.srt.beam_search.coordinator.get_disagg",
            return_value=_disagg(max_width),
        ):
            return BeamCoordinator._validate_pd_beam(_req(bootstrap_host), beam_width)

    def test_disabled_by_default(self):
        """Width 0 means the feature is off, not 'unlimited'."""
        error = self._validate(max_width=0, beam_width=2)
        self.assertIsNotNone(error)
        self.assertIn("not enabled", error)

    def test_width_above_configured_limit_is_rejected(self):
        error = self._validate(max_width=4, beam_width=8)
        self.assertIsNotNone(error)
        self.assertIn("--disaggregation-beam-max-width", error)

    def test_width_above_buffer_row_is_rejected(self):
        """The metadata row bounds the width regardless of the flag."""
        error = self._validate(max_width=64, beam_width=PD_BEAM_MAX_WIDTH + 1)
        self.assertIsNotNone(error)
        self.assertIn("metadata row", error)

    def test_missing_bootstrap_host_is_rejected(self):
        """No real peer means decode never receives the selection."""
        error = self._validate(max_width=4, beam_width=2, bootstrap_host=None)
        self.assertIsNotNone(error)
        self.assertIn("real GPU handoff", error)

    def test_supported_request_is_admitted(self):
        self.assertIsNone(self._validate(max_width=4, beam_width=4))

    def test_largest_supported_width_is_admitted(self):
        self.assertIsNone(self._validate(max_width=64, beam_width=PD_BEAM_MAX_WIDTH))


if __name__ == "__main__":
    unittest.main()
