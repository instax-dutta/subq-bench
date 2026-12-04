"""Fast token estimation, calibration, and synthetic haystack generation."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

_ENCODER = None
_ENCODER_UNAVAILABLE = False


def _get_encoder():
    global _ENCODER, _ENCODER_UNAVAILABLE
    if _ENCODER is not None:
        return _ENCODER
    if _ENCODER_UNAVAILABLE:
        return None
    try:
        import tiktoken

        _ENCODER = tiktoken.get_encoding("cl100k_base")
        return _ENCODER
    except Exception:
        _ENCODER_UNAVAILABLE = True
        return None

_FILLER_SENTENCES = (
    "The quarterly audit reviewed regional distribution warehouses and inventory reconciliation logs.",
    "Atmospheric pressure readings across coastal monitoring stations remained steady throughout the week.",
    "Municipal transit schedules were updated following seasonal ridership surveys in the northern corridor.",
    "Archival manuscripts cataloged during the spring expedition revealed previously unrecorded trade routes.",
    "Hydroelectric turbine maintenance windows are coordinated across interconnected grid operators each autumn.",
    "Botanical field researchers documented soil moisture variability along elevated granite ridges.",
    "Commercial shipping manifests require standardized customs codes prior to port clearance inspection.",
    "Acoustic telemetry buoys recorded migratory pod movements along the outer continental shelf.",
)


@dataclass
class TokenCalibration:
    """Ratio between SubQ API prompt_tokens and local cl100k_base count."""

    local_tokens: int
    api_prompt_tokens: int
    ratio: float = 1.0  # api_tokens / local_tokens

    def local_for_target_api(self, target_api_tokens: int) -> int:
        if self.ratio <= 0:
            return target_api_tokens
        return max(1, int(target_api_tokens / self.ratio))


def count_local_tokens(text: str) -> int:
    """Count tokens using cl100k_base when cached/online, else deterministic regex heuristic."""
    enc = _get_encoder()
    if enc is not None:
        return len(enc.encode(text))
    # Fallback heuristic (~1.3 tokens per word/punctuation cluster) for offline sandboxes.
    pieces = re.findall(r"\w+|[^\w\s]", text)
    return max(1, int(round(len(pieces) * 1.25))) if text else 0


def build_salted_haystack(
    target_tokens: int,
    *,
    seed: int = 42,
    unique_salt: str | None = None,
    needles: list[tuple[float, str]] | None = None,
    calibration: TokenCalibration | None = None,
) -> tuple[str, int]:
    """Generate deterministic haystack text of ~target_tokens with optional needles at fractional depths.

    Each chunk includes a deterministic index/salt marker so repeated runs with a
    different `unique_salt` defeat prefix caching when cold TTFT is measured.
    Returns `(text, approx_local_tokens)`.
    """
    local_target = (
        calibration.local_for_target_api(target_tokens)
        if calibration is not None
        else target_tokens
    )
    rng = random.Random(seed)
    salt_tag = unique_salt or f"s{seed}"

    # Pre-measure average tokens per line using the exact same tag format for fast O(N) construction.
    sample_lines = [
        f"[{hashlib.blake2b(f'{salt_tag}:{i}'.encode(), digest_size=3).hexdigest()}] "
        f"{_FILLER_SENTENCES[i % len(_FILLER_SENTENCES)]}\n"
        for i in range(32)
    ]
    sample_block = "".join(sample_lines)
    tokens_per_line = count_local_tokens(sample_block) / len(sample_lines)

    needle_tokens = sum(count_local_tokens(n + "\n") for _, n in (needles or []))
    filler_target = max(16, local_target - needle_target_guard(needle_tokens))
    num_lines = max(1, int(round(filler_target / tokens_per_line)))

    # Place needles at requested fractional line indices.
    sorted_needles = sorted(needles or [], key=lambda item: item[0])
    insert_map: dict[int, list[str]] = {}
    for depth, needle_text in sorted_needles:
        clamped = min(1.0, max(0.0, depth))
        idx = min(num_lines, max(0, int(round(clamped * num_lines))))
        insert_map.setdefault(idx, []).append(needle_text.strip() + "\n")

    chunks: list[str] = []
    n_sent = len(_FILLER_SENTENCES)
    for i in range(num_lines):
        if i in insert_map:
            chunks.extend(insert_map[i])
        sent = _FILLER_SENTENCES[(i + rng.randint(0, n_sent - 1)) % n_sent]
        # Compact deterministic tag keeps prefix unique per salt without inflating tokens.
        tag = hashlib.blake2b(f"{salt_tag}:{i}".encode(), digest_size=3).hexdigest()
        chunks.append(f"[{tag}] {sent}\n")
    if num_lines in insert_map:
        chunks.extend(insert_map[num_lines])

    text = "".join(chunks)
    # Estimate precisely without tokenizing 16MB unless relatively small.
    if len(text) < 400_000:
        actual_local = count_local_tokens(text)
    else:
        actual_local = int(num_lines * tokens_per_line + needle_tokens)
    return text, actual_local


def needle_target_guard(needle_tokens: int) -> int:
    return max(0, needle_tokens)
