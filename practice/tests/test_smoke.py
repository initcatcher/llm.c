"""Smoke test for the workspace itself.

Proves the three things every later ticket depends on:
  1. numpy and torch both import,
  2. they agree numerically (so `assert_allclose` against torch is meaningful),
  3. the starter-pack data is on disk where the loaders will look for it.
"""

import numpy as np
import pytest
import torch

from practice.paths import DATA_DIR

# Files the starter pack provides. Ticket 10 reads the checkpoint, ticket 16
# reads the debug state, ticket 17 reads the tinyshakespeare tokens.
STARTER_PACK = [
    "gpt2_124M.bin",
    "gpt2_124M_debug_state.bin",
    "gpt2_tokenizer.bin",
    "tiny_shakespeare_train.bin",
    "tiny_shakespeare_val.bin",
]


def test_numpy_and_torch_agree_on_a_matmul():
    """The whole verification strategy rests on this comparison working."""
    rng = np.random.default_rng(1337)
    a = rng.standard_normal((8, 16), dtype=np.float32)
    b = rng.standard_normal((16, 4), dtype=np.float32)

    mine = a @ b
    reference = (torch.from_numpy(a) @ torch.from_numpy(b)).numpy()

    np.testing.assert_allclose(mine, reference, atol=1e-5)


def test_practice_package_does_not_import_torch():
    """torch is a reference, not a dependency. Guard the rule structurally."""
    import practice

    assert not hasattr(practice, "torch")


@pytest.mark.parametrize("filename", STARTER_PACK)
def test_starter_pack_file_is_present(filename):
    path = DATA_DIR / filename
    assert path.exists(), (
        f"{filename} missing from {DATA_DIR}. "
        "Re-run: bash dev/download_starter_pack.sh "
        "&& uv run python -m practice.setup_data"
    )
    assert path.stat().st_size > 0, f"{filename} is empty — the download likely failed"


def test_checkpoint_is_the_expected_size():
    """gpt2_124M.bin = 256 int32 header + 124,475,904 float32 parameters.

    Note the parameter count is NOT the familiar 124,439,808. llm.c pads the
    vocabulary from V=50257 up to Vp=50304 (the next multiple of 128, which
    keeps the matmuls tensor-core friendly), so `wte` is stored as (50304, 768).
    That is 47 * 768 = 36,096 extra floats. Ticket 10 must allocate for Vp and
    slice to V, or every tensor after `wte` lands at the wrong file offset.

    If this fails, the download truncated and ticket 10 would fail confusingly.
    """
    expected = 256 * 4 + 124_475_904 * 4
    actual = (DATA_DIR / "gpt2_124M.bin").stat().st_size
    assert actual == expected, f"expected {expected} bytes, got {actual}"
