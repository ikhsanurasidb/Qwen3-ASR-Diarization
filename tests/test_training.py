"""The reported BCE denominator ignores masked frames and counts all four slots."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class TrainingTests(unittest.TestCase):
    def test_masked_frames_have_no_loss_or_gradient(self) -> None:
        import torch

        from qwen3_asr_diarization.training import masked_bce

        logits = torch.zeros((2, 4), requires_grad=True)
        labels = torch.tensor([[0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
        loss, denominator = masked_bce(logits, labels, torch.tensor([True, False]))
        self.assertEqual(denominator, 4)
        self.assertAlmostEqual(loss.item() / denominator, 0.69314718)
        loss.backward()
        self.assertFalse(bool(logits.grad[1].any()))
