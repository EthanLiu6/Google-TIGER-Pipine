import torch
from torch import Tensor
from torch.autograd import Function
from torch.nested import Tensor as NestedTensor

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


def _padded_to_jagged_torch(ctx, x: Tensor, lengths: Tensor, max_len: int) -> NestedTensor:
    B, N, D = x.shape

    mask = torch.arange(max_len, device=x.device)[None, :] < lengths[:, None]
    ctx.save_for_backward(mask)

    values = x[mask]
    offsets = torch.cat([
        torch.zeros(1, device=x.device, dtype=torch.int64),
        lengths.cumsum(0)
    ])

    return torch.nested.nested_tensor(
        values,
        offsets=offsets,
        layout=torch.jagged,
        device=x.device,
        requires_grad=x.requires_grad
    )

class PaddedToJaggedTensor(Function):
    @staticmethod
    def forward(ctx, x: Tensor, lengths: Tensor, max_len: int) -> NestedTensor:
        assert x.dim() == 3
        assert lengths.shape[0] == x.shape[0]

        # -------- Mac / no triton --------
        if not TRITON_AVAILABLE:
            return _padded_to_jagged_torch(ctx, x, lengths, max_len)

        # -------- Triton path (GPU only) --------
        assert x.is_contiguous()

        B, N, D = x.shape
        lengths = lengths.to(torch.int32)

        offsets = torch.cat([
            torch.zeros(1, dtype=lengths.dtype, device=lengths.device),
            lengths.cumsum(dim=0)
        ])

        jagged_batch_size = lengths.sum().to(torch.int32)

        target = torch.nested.nested_tensor(
            [[]],
            layout=torch.jagged,
            device=x.device,
            requires_grad=x.requires_grad
        )
        target._size = (B, target.shape[1], D)
        target._values = torch.empty(
            jagged_batch_size, D,
            dtype=x.dtype, device=x.device,
            requires_grad=x.requires_grad
        )
        target._offsets = offsets
        target._metadata_cache = {}

        grid = lambda meta: (
            B * triton.cdiv(N, meta['BLOCK_SIZE_N']),
            triton.cdiv(D, meta['BLOCK_SIZE_D']),
        )

        _padded_to_jagged_kernel[grid](
            x, lengths, offsets,
            target._values, target._offsets,
            x.stride(0), x.stride(1), x.stride(2),
            target._values.stride(0),
            B, N, D,
            BLOCK_SIZE_N=32,
            BLOCK_SIZE_D=D
        )

        target._get_max_seqlen()
        target._get_min_seqlen()

        return target

    @staticmethod
    def backward(ctx, grad_output):
        (mask,) = ctx.saved_tensors
        grad_values = grad_output.values()

        grad_x = torch.zeros(
            *mask.shape,
            grad_values.shape[-1],
            dtype=grad_values.dtype,
            device=grad_values.device
        )
        grad_x[mask] = grad_values
        return grad_x, None, None


def padded_to_jagged_tensor(x: Tensor, lengths: Tensor, max_len: int) -> NestedTensor:
    return PaddedToJaggedTensor.apply(x, lengths, max_len)


def jagged_to_flattened_tensor(x: NestedTensor) -> Tensor:
    return x.values()

if TRITON_AVAILABLE:
    @triton.jit
    def _padded_to_jagged_kernel(
        x_ptr,
        lengths_ptr,
        offsets_ptr,
        out_values_ptr,
        out_offsets_ptr,
        x_stride_B, x_stride_N, x_stride_D,
        out_values_stride_B,
        B, N, D,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        num_pids_n = tl.cdiv(N, BLOCK_SIZE_N)

        row = pid_n // num_pids_n
        col = pid_n % num_pids_n

        row_start = tl.load(offsets_ptr + row)
        row_end = tl.load(offsets_ptr + row + 1)

        in_ptr = x_ptr + row * x_stride_B + col * BLOCK_SIZE_N * x_stride_N
        offsets = tl.arange(0, BLOCK_SIZE_N * BLOCK_SIZE_D)

        max_offset = (row_end - row_start - col * BLOCK_SIZE_N) * x_stride_N
        mask = offsets < max_offset

        values = tl.load(in_ptr + offsets, mask=mask)
        out_ptr = out_values_ptr + (row_start + col * BLOCK_SIZE_N) * out_values_stride_B
        tl.store(out_ptr + offsets, values, mask=mask)