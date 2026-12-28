"""Execute the production selection kernel statements on CPU.

The tiny Triton-language adapter models masked pointer loads/stores, not the
selection algorithm. CUDA compilation and device parity remain separate tests.
"""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


class _Pointer:
    def __init__(self, tensor, offset=0):
        self.tensor, self.offset = tensor, offset

    def __add__(self, offset):
        return _Pointer(self.tensor, self.offset + offset)


class _Language:
    constexpr = object()
    int32, int64 = torch.int32, torch.int64
    arange = staticmethod(torch.arange)
    where = staticmethod(lambda condition, a, b: torch.where(torch.as_tensor(condition), a, b))

    def program_id(self, axis):
        return self.program[axis]

    @staticmethod
    def maximum(a, b):
        return torch.maximum(torch.as_tensor(a), torch.as_tensor(b))

    @staticmethod
    def minimum(a, b):
        return torch.minimum(torch.as_tensor(a), torch.as_tensor(b))

    @staticmethod
    def _indices(ptr, mask):
        indices = torch.as_tensor(ptr.offset, dtype=torch.int64)
        valid = torch.ones_like(indices, dtype=torch.bool) if mask is None else (
            torch.broadcast_to(torch.as_tensor(mask), indices.shape)
        )
        return indices, valid

    def load(self, ptr, mask=None, other=0):
        indices, valid = self._indices(ptr, mask)
        result = torch.full(indices.shape, other, dtype=ptr.tensor.dtype)
        result[valid] = ptr.tensor.reshape(-1)[indices[valid]]
        return result

    def store(self, ptr, value, mask=None):
        indices, valid = self._indices(ptr, mask)
        values = torch.broadcast_to(torch.as_tensor(value), indices.shape)
        ptr.tensor.reshape(-1)[indices[valid]] = values[valid].to(ptr.tensor.dtype)


@pytest.fixture
def transform():
    language = _Language()

    class Kernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                bound = inspect.signature(self.fn).bind(*args, **kwargs)
                for key, value in bound.arguments.items():
                    if isinstance(value, torch.Tensor):
                        bound.arguments[key] = _Pointer(value)
                for row in range(grid[0]):
                    for block in range(grid[1]):
                        language.program = (row, block)
                        self.fn(*bound.args, **bound.kwargs)
            return launch

    path = Path(__file__).resolve().parents[2] / (
        "batchgen_kernels/attention/dsa/selected_page_table.py"
    )
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    namespace = {
        "torch": torch, "tl": language,
        "triton": SimpleNamespace(
            jit=lambda **kwargs: Kernel,
            cdiv=lambda a, b: (a + b - 1) // b,
        ),
    }
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace["transform_selected_positions_out"]


@pytest.mark.parametrize("safe_empty", [None, False, True])
@pytest.mark.parametrize("with_counts", [False, True])
@pytest.mark.parametrize("clamp", [False, True])
def test_selected_positions_empty_rows_and_live_rows(transform, safe_empty, with_counts, clamp):
    width = 260  # Multiple blocks and a masked tail in the last block.
    table = torch.arange(30, dtype=torch.int32).reshape(6, 5) + 1
    local = torch.tensor([0, 2, 300, 5, 4, 4], dtype=torch.int32)
    whole = torch.tensor([0, 2, 300, 1000, 4, 4], dtype=torch.int32)
    topk = torch.arange(width, dtype=torch.int64).repeat(6, 1)
    topk[2, :4] = torch.tensor([299, -1, 300, 63])
    ids = torch.full((6, width), -77, dtype=torch.int32)
    lengths = torch.full((6,), -77, dtype=torch.int32)
    kwargs = {} if safe_empty is None else {"safe_empty": safe_empty}
    actual = transform(
        table, local, topk, ids, lengths, page_size=64,
        primary_slot_indices=torch.tensor([0, 1, 2, 3, -1, 5], dtype=torch.int32),
        num_valid_tokens=torch.tensor([5], dtype=torch.int32),
        selection_seqlens=whole,
        selected_counts=torch.tensor([0, 0, width, 0, 0, 0], dtype=torch.int32)
        if with_counts else None,
        clamp_long_indices=clamp, **kwargs,
    )
    assert actual[0] is ids and actual[1] is lengths
    empty_rows = [0, 4, 5] + ([3] if with_counts else [])
    for row in empty_rows:
        assert lengths[row] == int(bool(safe_empty))
        assert ids[row, 0] == (0 if safe_empty else -1)
        assert (ids[row, 1:] == -1).all()
    assert lengths[1] == 2
    assert ids[1, :2].tolist() == [384, 385]
    assert (ids[1, 2:] == -1).all()
    expected_long = torch.arange(width, dtype=torch.int32) + 704
    expected_long[:4] = torch.tensor([1003, -1, 1003 if clamp else -1, 767])
    assert lengths[2] == width and torch.equal(ids[2], expected_long)
    if not with_counts:
        assert lengths[3] == 5 and ids[3, :5].tolist() == list(range(1024, 1029))
        assert (ids[3, 5:] == -1).all()


def test_safe_empty_rejects_a_table_without_a_first_position(transform):
    with pytest.raises(ValueError, match="at least one selected position"):
        transform(
            torch.zeros(1, 1, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            torch.zeros(1, 0, dtype=torch.int32),
            torch.empty(1, 0, dtype=torch.int32),
            torch.empty(1, dtype=torch.int32), page_size=64, safe_empty=True,
        )

