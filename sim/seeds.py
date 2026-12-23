"""Central disjoint seed blocks to prevent any cross-experiment scenario reuse or split leakage."""

from __future__ import annotations

SEED_BLOCKS: dict[str, tuple[int, int]] = {
    "checkpoint1": (100_000, 199_999),
    "dataset_R0": (200_000, 299_999),
    "phase6_regimes": (600_000, 699_999),       # 10,000 per regime (R0..R6 -> 600k..669,999)
    "phase6_fault_sweeps": (750_000, 799_999),
    "phase7_latency_x86": (850_000, 859_999),
    "bench_arm64": (860_000, 869_999),
    "validate_3d_mc": (870_000, 899_999),
    "phase3_science": (900_000, 999_999),
    "scaleup": (10_000_000, 19_999_999),
}


def check_seed_blocks_disjoint() -> None:
    """Assert that no two named seed blocks overlap."""
    items = list(SEED_BLOCKS.items())
    for i in range(len(items)):
        name_a, (lo_a, hi_a) = items[i]
        assert lo_a <= hi_a, f"Invalid seed block {name_a}: ({lo_a}, {hi_a})"
        for j in range(i + 1, len(items)):
            name_b, (lo_b, hi_b) = items[j]
            overlap = max(lo_a, lo_b) <= min(hi_a, hi_b)
            assert not overlap, f"Seed block collision between {name_a} and {name_b}"
