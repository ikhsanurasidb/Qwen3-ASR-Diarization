"""Known time-map and streaming-state invariants on CPU."""

import unittest
from importlib.util import find_spec

from qwen3_asr_diarization.feature_grid import contributions, qwen_intervals


class TimeMapTests(unittest.TestCase):
    def test_packed_positions_and_block_borders(self) -> None:
        for samples, mel, positions, frames in (
            (16000, 100, 13, 13),
            (16480, 103, 14, 13),
            (960000, 6000, 780, 750),
        ):
            spans = qwen_intervals(0, samples, mel, positions)
            rows = contributions(spans)
            self.assertEqual(sum(row.overlap for row in rows), samples)
            self.assertEqual(rows[-1].target_index, frames - 1)

    @unittest.skipUnless(find_spec("torch"), "requires PyTorch")
    def test_weighting_and_state_core_excludes_right_context(self) -> None:
        import torch

        from qwen3_asr_diarization.grid import Frame
        from qwen3_asr_diarization.shared_head import StreamConfig, build_head, grid_average

        result, _ = grid_average(
            torch.tensor([[1.0], [3.0]]), [Frame(0, 1000), Frame(1000, 1640)], 0, 1640
        )
        torch.testing.assert_close(result[:, 0], torch.tensor([1.4375, 3.0]))
        head = build_head(
            StreamConfig(core=1, right=1, fifo=1, update=1, cache=2), checkpoint=None, device="cpu"
        )
        features = torch.stack([torch.full((1024,), value) for value in (1.0, 2.0, 3.0, 1.0)])
        for use_cache in (True, False):
            state = head.initial_state(features, use_cache)
            self.assertEqual((state.cache.shape[1], state.fifo.shape[1]), (0, 0))
            for index in range(4):
                core = features[index : index + 1]
                logits, state, trace = head.step(
                    core, features[index + 1 : index + 2], state, use_cache=use_cache
                )
                self.assertEqual(logits.shape, (1, 4))
                self.assertEqual(trace["first_frame"], index)
                torch.testing.assert_close(state.fifo[0, -1], head.adapter(core)[0])
                if not use_cache:
                    self.assertEqual(state.cache.shape[1], 0)
            self.assertEqual(state.next_frame, 4)
            if use_cache:
                self.assertEqual(state.cache.shape[1], 2)
            self.assertEqual(head.initial_state(features, use_cache).next_frame, 0)


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class StreamingTrainingTests(unittest.TestCase):
    def test_gradient_reaches_frames_held_in_fifo_and_cache(self) -> None:
        import torch

        from qwen3_asr_diarization.shared_head import StreamConfig, build_head

        torch.manual_seed(0)
        head = build_head(
            StreamConfig(core=2, right=0, fifo=2, update=2, cache=4), checkpoint=None, device="cpu"
        )
        grid = torch.randn(8, 1024, requires_grad=True)
        head(grid)[-2:].sum().backward()  # the last chunk sees frames 0-5 only via FIFO/cache
        self.assertGreater(float(grid.grad[:2].abs().sum()), 0.0)
