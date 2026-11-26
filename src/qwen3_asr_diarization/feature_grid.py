"""Map packed Qwen positions to half-open sample intervals and the 80 ms grid."""

from dataclasses import dataclass

from qwen3_asr_diarization.contracts import ContractError
from qwen3_asr_diarization.grid import FRAME_SAMPLES, Frame

MEL_HOP = 160
INTERNAL_MEL = 100
CONV_STRIDE = 8  # three kernel-3 stride-2 padding-1 convolutions


@dataclass(frozen=True)
class Contribution:
    source_index: int
    source: Frame
    target_index: int
    overlap: int


def qwen_intervals(offset: int, sample_count: int, mel: int, positions: int) -> list[Frame]:
    """Reconstruct the documented Qwen 1.7B packed time layout.

    Each convolution preserves the first center and multiplies the hop by 2.
    Outside centers use the actual valid edges of each internal audio chunk.
    """
    if offset < 0 or sample_count <= 0 or mel <= 0 or abs(mel * MEL_HOP - sample_count) > MEL_HOP:
        raise ContractError("audio length and Qwen mel mask disagree")
    spans = []
    for start_mel in range(0, mel, INTERNAL_MEL):
        left = offset + start_mel * MEL_HOP
        size = min(INTERNAL_MEL, mel - start_mel)
        right = offset + sample_count if start_mel + size == mel else left + size * MEL_HOP
        count = (size + CONV_STRIDE - 1) // CONV_STRIDE
        hop = MEL_HOP * CONV_STRIDE
        for index in range(count):
            edge = right if index + 1 == count else left + index * hop + hop // 2
            start = left if index == 0 else left + index * hop - hop // 2
            if edge <= start:
                raise ContractError("Qwen packed position falls outside valid audio")
            spans.append(Frame(start, edge))
    if len(spans) != positions:
        raise ContractError(f"expected {len(spans)} packed audio positions, received {positions}")
    return spans


def contributions(spans: list[Frame]) -> list[Contribution]:
    """Use absolute target indices so two blocks can contribute to one frame."""
    output = []
    for source_index, source in enumerate(spans):
        if source.start_sample < 0 or source.valid_samples <= 0:
            raise ContractError("invalid source interval")
        if source_index and spans[source_index - 1].end_sample != source.start_sample:
            raise ContractError("source intervals must be contiguous and non-overlapping")
        first = source.start_sample // FRAME_SAMPLES
        last = (source.end_sample - 1) // FRAME_SAMPLES
        for target in range(first, last + 1):
            count = min(source.end_sample, (target + 1) * FRAME_SAMPLES) - max(
                source.start_sample, target * FRAME_SAMPLES
            )
            output.append(Contribution(source_index, source, target, count))
    return output
