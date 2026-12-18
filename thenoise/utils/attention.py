# SDPA wrapper for the blocks that compile (masking, GQA, layout), the manual attention
# the VAE decoders use instead of SDPA, and the wrapper with compilation off for it.

from dataclasses import dataclass
import torch
import torch.nn.functional as F
from typing import Callable, Optional, Union

from thenoise.utils.device import nvidia_capability
from thenoise.utils.optimizations import INT8_ATTENTION, allowed
from thenoise.utils.wide_head_attention import (
    wide_head_attention,
    wide_head_attention_for,
    wide_head_attention_serves,
)
from thenoise.utils.head_major import head_major


@dataclass
class AttentionParams:
    attention_mask: Optional[torch.Tensor] = None
    # A crop of the leading keys, in place of a mask. Compiled blocks guard on this
    # int by value and automatic dynamic promotes it; ``dynamic=False`` would not.
    key_prefix: Optional[int] = None

    @staticmethod
    def create_attention_params() -> "AttentionParams":
        return AttentionParams()

    @staticmethod
    def create_attention_params_from_mask(
        img_len: int, attention_mask: Optional[torch.Tensor]
    ) -> "AttentionParams":
        """Params for a key-padding mask over the text tail of a sequence.

        Reads the mask to choose, so it belongs to the eager side of a compiled block.
        """
        if attention_mask is None:
            return AttentionParams()
        # The mask covers text tokens only; expand to include the (always valid)
        # image tokens and shape it as an SDPA key-padding mask.
        attention_mask = F.pad(attention_mask, (img_len, 0), value=1)  # [B, img_len + L]
        attention_mask = attention_mask[:, None, None, :].to(torch.bool)  # [B, 1, 1, img_len + L]

        prefix = shared_key_prefix(attention_mask)
        if prefix is not None:
            if prefix == attention_mask.shape[-1]:
                # Nothing to crop, and the whole length as an int would be a guard
                # the block recompiles for.
                return AttentionParams()
            return AttentionParams(key_prefix=prefix)

        return AttentionParams(attention_mask)


def shared_key_prefix(attention_mask: torch.Tensor) -> Optional[int]:
    """The valid-key count when every query sees exactly the same keys, else None.

    Such a mask constrains keys and never queries, so the same attention is K and V
    cropped to that run with no mask. Rows that disagree, a hole inside the run, and
    per-head or per-query structure keep the mask: no single crop expresses them.
    """
    if (attention_mask.ndim != 4 or attention_mask.shape[1] != 1
            or attention_mask.shape[-2] != 1):
        return None
    keys = attention_mask.shape[-1]
    rows = attention_mask.reshape(-1, keys)
    counts = rows.sum(-1)
    if not bool((counts == counts[0]).all()):
        return None
    valid = int(counts[0])
    if valid == 0:
        return None                      # nothing valid is the mask's problem, not a crop
    ladder = torch.arange(keys, device=rows.device) < valid
    return valid if bool((rows == ladder).all()) else None


def interleaved_heads(fused: torch.Tensor, num_heads: int, parts: int) -> tuple:
    """``[B, L, parts*heads*d]`` -> ``parts`` ``[B, heads, L, d]``, parts inside each head.

    Head ``i`` owns features ``[i*parts*d, (i+1)*parts*d)`` and the parts slice across that,
    so a fused qkv keeps head 0's query, key and value inside the first ``3d`` features.
    Splitting each projection into heads on its own gives the same shapes and a different
    function; the trained weights of Hunyuan3D's shape DiT and shape codec answer only here.
    """
    batches, tokens, total = fused.shape
    per = total // (num_heads * parts)
    grouped = fused.view(batches, tokens, num_heads, parts, per)
    return tuple(head.transpose(1, 2) for head in torch.unbind(grouped, dim=3))


def l_major(t: torch.Tensor) -> bool:
    """True when ``L`` is the second-innermost dimension of a ``[B, H, L, D]`` tensor.

    The layout the fused SDPA kernels want; a transpose of a packed ``[B, L, H, D]``
    projection is contiguous in the plain sense but not ``L``-major.
    """
    return t.dim() == 4 and t.stride(-1) == 1 and t.stride(-2) == t.size(-1)


def uniform_layout(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Put ``q``/``k``/``v`` in the ``L``-major layout SDPA's fast kernels require.

    The kernels pick their code path from the input strides, and a straggler in packed
    order costs an order of magnitude. Blocks hand over ``v`` as a transpose of its packed
    projection and, when compiled, possibly q/k too, so the trio is normalised on every
    call. Already-``L``-major tensors copy nothing, and a segment's offset ``q`` keeps the
    strides of the buffer it slices. An eager copy walks the projection in its own order
    (:func:`~thenoise.utils.head_major.head_major`), which is what keeps it at bandwidth.
    """
    if not l_major(q):
        q = head_major(q)
    if not l_major(k):
        k = head_major(k)
    if not l_major(v):
        v = head_major(v)
    return q, k, v

SCORE_LIMIT_BYTES = 2 << 30   # at or under this a whole matrix is scored at once
SCORE_TILE_BYTES = 256 << 20  # target tile size above it
MIN_TILE_ROWS = 64            # thinner than this a tile is launch overhead, not a tile


def score_tile_rows(n: int) -> int:
    """Query rows to score at once for an ``N x N`` score matrix. ``n`` means: all of it.

    A row costs ``2N`` bytes since the probabilities overwrite the scores, so the ``4N``
    divisor leaves every tile at half of ``SCORE_TILE_BYTES`` and tiling engages at half the
    token count the limit suggests: the footprints were taken for the launches.
    """
    if 4 * n * n <= SCORE_LIMIT_BYTES:
        return n
    rows = -(-SCORE_TILE_BYTES // (4 * n))
    return max(MIN_TILE_ROWS, min(n, rows))


def single_head_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                          rows: int | None = None) -> torch.Tensor:
    """Attention over the second-to-last axis as two matmuls and a softmax.

    A VAE attention block is one head as wide as the whole channel count, over every
    pixel of the latent. As of ROCm 10.1.0rc2, the fused SDPA backends do not serve 
    that shape honestly: they refuse it, or accept it and return wrong values, and the 
    math backend they fall back to costs several times these two matmuls.

    Both paths write the probabilities over the scores they came from: the same row
    operation, a whole score matrix less. ``out=`` aliasing is not an ATen promise — were it
    ever dropped, the answer stays correct and only the footprint returns.
    """
    n, embed = q.shape[-2], q.shape[-1]
    keys_t = (k * embed ** -0.5).transpose(-2, -1)
    if rows is None:
        rows = score_tile_rows(n)

    if rows >= n:
        scores = q @ keys_t
        return torch.softmax(scores, -1, out=scores) @ v

    rows = max(MIN_TILE_ROWS, rows)
    out = torch.empty((*q.shape[:-1], v.shape[-1]), dtype=q.dtype, device=q.device)
    scratch = torch.empty((*q.shape[:-2], rows, n), dtype=q.dtype, device=q.device)
    for start in range(0, n, rows):
        stop = min(start + rows, n)
        tile = scratch[..., : stop - start, :]
        torch.matmul(q[..., start:stop, :], keys_t, out=tile)
        probs = torch.softmax(tile, -1, out=tile)
        torch.matmul(probs, v, out=out[..., start:stop, :])
    return out


@torch._dynamo.disable()
def eager_attention(
    qkv_or_q: Union[torch.Tensor, list],
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    attn_params: Optional[AttentionParams] = None,
    drop_rate: float = 0.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """SDPA launched by the eager dispatcher rather than inside the compiled region.

    What this buys is ``uniform_layout``'s dense copies. Traced, that request is answered
    with a buffer whose pitch Inductor picks for its own convenience — packed
    ``[B, L, H, D]`` — and the fused kernel has a correct generic stride path it crawls
    through: the same answer, far slower, and nothing in the call to tell the two apart.

    A custom op was measured as the cheaper way to buy the same copies — its body runs
    untraced, so the copies happen as written and the graph stays in one piece. It came out
    a wash: a small diffuse gain over most blocks against a substantial regression on the
    blocks that fill a KV cache, and it split by model rather than by anything the engine
    could state as a rule, since one shared call site regressed one trunk and improved
    another. One mechanism everywhere beats a fleet of carve-outs, so the break stays.
    """
    return attention(qkv_or_q, k=k, v=v, attn_params=attn_params, drop_rate=drop_rate, out=out)

# Below sm_80 the memory-efficient SDPA kernel does not take bf16 and the math kernel
# materializes the full score matrix, so long bf16 sequences run in fp16 there.
# Largest bf16 value that fp16 can hold (65504 itself rounds up to 65536 in bf16).
_FP16_MAX = 65280.0
# Score-matrix elements (q_len * k_len): below this, the math kernel is cheaper
# than converting all three inputs to fp16.
_LONG = 1 << 24


def _bf16_needs_fp16(q: torch.Tensor) -> bool:
    if q.dtype is not torch.bfloat16 or not q.is_cuda:
        return False
    cap = nvidia_capability(q.device)
    return cap is not None and cap < (8, 0)


def _fp16_mask(mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Convert the fallback mask; large negative values become -inf, positive ones clamp."""
    if mask is None or not mask.is_floating_point() or mask.dtype is torch.float16:
        return mask
    return mask.clamp(max=_FP16_MAX).to(torch.float16)


def _one_dtype(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """Bring q, k and v to one dtype, the narrowest of the three.

    autocast keeps ``F.rms_norm`` on its fp32 list, so a QK-norm leaves q and k fp32 beside a v
    that came straight off the bf16 projection, whatever the latent dtype was. Nothing depends
    on that reaching SDPA, which is itself on autocast's bf16 list and has its operands cast at
    the op boundary. A custom op has no autocast policy: the INT8 kernel is handed the raw trio
    and refuses it, which killed a render on a head width the kernel otherwise serves.

    The narrowest operand is the dtype the model's weights carry, and a norm answering wider
    than its input is autocast's doing rather than the checkpoint's, so the two wide operands
    come down rather than v going up.
    """
    dtypes = {q.dtype, k.dtype, v.dtype}
    if len(dtypes) == 1:
        return q, k, v
    narrow = min(dtypes, key=lambda d: torch.finfo(d).bits)
    return tuple(t if t.dtype is narrow else t.to(narrow) for t in (q, k, v))


def _memory_efficient_dtype(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    if not _bf16_needs_fp16(q) or q.shape[-2] * k.shape[-2] < _LONG:
        return q, k, v, None
    half = [t.clamp(-_FP16_MAX, _FP16_MAX).to(torch.float16) for t in (q, k, v)]
    return (*half, torch.bfloat16)


#: Head widths comfy_kitchen's exact BF16 kernel (gfx11 WMMA) takes, each with the fewest
#: keys from which it is the faster path. Measured on gfx1151 through ``attention()`` itself
#: at the calls the block fixtures make (their strides, GQA and KV-cache views, generation
#: and editing, both weight formats), each rival paying its own copies: across 308 distinct
#: calls the kernel was never slower than the path main's bounds pick there. A 128-wide head
#: runs a median 21% under INT8 and 27% under SDPA, a 256-wide one 30% under INT8 and 32%
#: under the Triton server, and it quantizes nothing. A short key set is where a workgroup's
#: fixed cost shows: walked down from the prompt attentions' 512 keys, the 128-wide head
#: stays ahead from 192 keys at every captured query count, and falls up to 30% behind SDPA
#: at 16 to 128 keys beside a long query set.
BF16_KERNEL_HEAD_DIMS = ((128, 192), (256, 1))
#: Above this head width SDPA is off its fast path at every length, so a wider head
#: is quantized whatever the call.
SDPA_CLIFF_HEAD_DIM = 128
#: The head widths the INT8 kernel tiles and refuses past outright. A narrower head
#: would be all padding and has never been measured.
INT8_HEAD_DIM_MIN = 64
INT8_HEAD_DIM_MAX = 256
#: A head at or below the cliff stays with SDPA — exact, and faster — until this many
#: ``queries x keys`` make quantizing win. A workload and not a length: the product
#: leaves the asymmetric shapes the crossover was not measured on — many queries over
#: few keys — on SDPA by construction.
INT8_MIN_WORK = 1 << 24
#: The preference between the two fast answers to a head above the cliff: up to this
#: many query rows the exact Triton server is faster whole-path, past them the
#: quantized kernel. Eligibility is not length-bounded: where no quantized kernel
#: exists the server answers at any length, still beating SDPA for such a head.
WIDE_MAX_QUERIES = 4608

_int8_kernels: dict[int, Optional[Callable]] = {}
_bf16_kernels: dict[int, Optional[Callable]] = {}
#: Whether the resolved BF16 kernel writes into a caller's buffer (``out=``); a
#: comfy_kitchen that predates it answers False and its result is copied instead.
_bf16_kernel_out: dict[int, bool] = {}


def _device_index(device: Union[str, torch.device]) -> Optional[int]:
    """The CUDA ordinal ``device`` names, the current one for a bare ``cuda``; else None."""
    if not isinstance(device, torch.device):    # a model may hold it as a string
        device = torch.device(device)
    if device.type != "cuda":
        return None
    if device.index is not None:
        return device.index
    if torch.cuda.is_available():
        return torch.cuda.current_device()
    return None


def int8_attention_for(device: Union[str, torch.device]) -> Optional[Callable]:
    """comfy_kitchen's INT8 attention on ``device``, ``None`` when it has none.

    Asked once per device and cached by index, because availability reads device
    properties and a trace must not follow that read: a model load asks it eagerly, which
    is the only moment a probe is safe. Compiling past an answer nobody wrote takes the
    exact path and keeps it, since nothing here can invalidate the graph that chose it.
    """
    index = _device_index(device)
    if index is None:
        return None
    if index in _int8_kernels:
        return _int8_kernels[index]
    if torch.compiler.is_compiling():
        return None
    try:
        from comfy_kitchen import int8_attention as kernel, sage_attention
        resolved = (kernel if sage_attention.is_available(torch.device("cuda", index))
                    else None)
    except ImportError:
        resolved = None
    _int8_kernels[index] = resolved
    return resolved


def bf16_attention_for(device: Union[str, torch.device]) -> Optional[Callable]:
    """comfy_kitchen's exact BF16 attention on ``device``, ``None`` when it has none.

    Resolved and cached exactly like :func:`int8_attention_for`. A comfy_kitchen that
    predates the kernel answers ``None``, and every head keeps the path it had.
    """
    index = _device_index(device)
    if index is None:
        return None
    if index in _bf16_kernels:
        return _bf16_kernels[index]
    if torch.compiler.is_compiling():
        return None
    try:
        from comfy_kitchen import bf16_attention as kernel, bf16_attention_is_available
        resolved = (kernel if bf16_attention_is_available(torch.device("cuda", index))
                    else None)
    except ImportError:
        resolved = None
    takes_out = False
    if resolved is not None:
        import inspect
        try:
            takes_out = "out" in inspect.signature(resolved).parameters
        except (TypeError, ValueError):
            pass
    _bf16_kernel_out[index] = takes_out
    _bf16_kernels[index] = resolved
    return resolved


def resolve_attention_kernels(device: Union[str, torch.device]) -> None:
    """Answer every per-device kernel question a block will ask, while nothing traces.

    A model load calls this once: each answer reads device properties, which a trace
    must not follow, and a block that finds nothing written keeps the exact SDPA path.
    """
    int8_attention_for(device)
    wide_head_attention_for(device)
    bf16_attention_for(device)


def bf16_attention_kernel(q: torch.Tensor, k: torch.Tensor) -> Optional[Callable]:
    """The exact BF16 kernel for these operands: see :data:`BF16_KERNEL_HEAD_DIMS`."""
    if q.dtype is not torch.bfloat16:
        return None
    # Compared rather than looked up: traced with dynamic shapes, the sizes are symbolic.
    if not any(q.shape[-1] == width and k.shape[-2] >= keys
               for width, keys in BF16_KERNEL_HEAD_DIMS):
        return None
    return bf16_attention_for(q.device)


def int8_attention_kernel(device: Union[str, torch.device], head_dim: int,
                          work: int) -> Optional[Callable]:
    """The INT8 kernel for this call, ``None`` when SDPA serves it at least as well.

    The trace guards on :func:`~thenoise.utils.optimizations.allowed`, so switching
    the permission retraces the gated blocks once. ``work`` is ``queries x keys``;
    the bounds above say who qualifies at how much.
    """
    if INT8_ATTENTION not in allowed():
        return None
    if not INT8_HEAD_DIM_MIN <= head_dim <= INT8_HEAD_DIM_MAX:
        return None
    if head_dim <= SDPA_CLIFF_HEAD_DIM and work < INT8_MIN_WORK:
        return None
    return int8_attention_for(device)


def attention(
    qkv_or_q: Union[torch.Tensor, list],
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    attn_params: Optional[AttentionParams] = None,
    drop_rate: float = 0.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute scaled dot-product attention over a batch of sequences.

    ``q``, ``k`` and ``v`` are ``[B, H, L, D]``, which is the order the kernels read.
    Weights and any norm over them should land in that order where they can: a tensor
    laid out ``[B, L, H*D]`` reaches the call as a transposed view at best, and a
    materialised copy of it per attention where the backend will not read the strides.

    The whole batch goes through a single SDPA call; variable sequence lengths are
    handled by the key-padding mask in ``attn_params``, or by ``key_prefix``, which
    crops K and V to the keys every query shares and leaves the call unmasked: a
    mask is an operand, not an annotation.

    ``key_prefix`` must stay a view or end in a copy. The crop leaves K's row pitch
    that of the uncropped buffer and SDPA reads through it; a GQA fold that merges
    heads into the batch with ``as_strided`` cannot consume it, because Inductor
    re-derives the folded stride from that uncropped buffer and reads past the crop,
    silently in a compiled block.

    ``out``, a ``[B, L, H*D]`` tensor in q's dtype (typically a token slice of a longer
    sequence's output), receives the result and is returned. The exact BF16 kernel writes
    it directly, so attention run segment by segment needs no concatenation afterwards;
    every other path copies its result in.

    Returns:
        Attention output tensor [B, L, H*D].
    """
    if isinstance(qkv_or_q, list):
        assert k is None and v is None, "with a [q, k, v] list, attn_params is keyword-only"
        q, k, v = qkv_or_q
        q: torch.Tensor = q
        qkv_or_q.clear()
        del qkv_or_q
    else:
        q: torch.Tensor = qkv_or_q
        del qkv_or_q
        assert k is not None and v is not None, "k and v must be provided if qkv_or_q is a tensor"
    if attn_params is None:
        attn_params = AttentionParams.create_attention_params()

    if attn_params.key_prefix is not None:
        # An oversized prefix slices nothing and attends to the keys the crop replaced.
        prefix = attn_params.key_prefix
        assert 0 < prefix <= k.shape[-2], f"key_prefix {prefix} is not a crop of {k.shape[-2]} keys"
        k = k[..., :prefix, :]
        v = v[..., :prefix, :]

    q, k, v = _one_dtype(q, k, v)
    mask = attn_params.attention_mask
    # None of the kernels below takes a mask or dropout: SDPA keeps those calls. The
    # quantized one would read a mask at quantized precision, and has no port of dropout.
    plain = mask is None and not drop_rate
    # The exact BF16 kernel first, where it serves: it was never the slower path at the
    # calls it takes (see BF16_KERNEL_HEAD_DIMS), so neither quantizing nor the Triton
    # server is asked. It reads GQA and strided operands in place, so it is asked before
    # the head expansion and the layout copies, both of which it would only pay for. Its
    # answer is a view of a token-major buffer, which makes the fold below free.
    exact = bf16_attention_kernel(q, k) if plain else None
    kernel = None
    if exact is None and plain:
        kernel = int8_attention_kernel(q.device, q.shape[-1], q.shape[-2] * k.shape[-2])
        if wide_head_attention_serves(q, k, v) and (
                kernel is None or q.shape[-2] <= WIDE_MAX_QUERIES):
            # Reads strides and answers token-major, so the copies below are never
            # made for it; it is also the exact fallback where no kernel exists.
            x = wide_head_attention(q, k, v)
            return x if out is None else out.copy_(x)

    if exact is not None:
        if (out is not None and out.dtype == q.dtype
                and _bf16_kernel_out.get(_device_index(q.device))):
            exact(q, k, v, out=out.view(q.shape[0], q.shape[2], q.shape[1], q.shape[3]))
            return out
        x = exact(q, k, v)
    else:
        # GQA: expand k/v to q's head count. ``enable_gqa`` is the same answer and no
        # cheaper: with a mask it reaches no fused kernel at all, only MATH.
        if q.shape[1] != k.shape[1]:
            g = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(g, dim=1)
            v = v.repeat_interleave(g, dim=1)

        q, k, v = uniform_layout(q, k, v)

        if kernel is not None:
            x = kernel(q, k, v)
        else:
            q, k, v, out_dtype = _memory_efficient_dtype(q, k, v)
            if out_dtype is not None:
                mask = _fp16_mask(mask)
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop_rate)
            if out_dtype is not None:
                x = x.to(out_dtype)

    # Token-major output, heads concatenated per token.
    x = x.transpose(1, 2)  # [B, L, H, D]
    x = x.reshape(x.shape[0], x.shape[1], -1)  # [B, L, H*D]

    if out is not None:
        return out.copy_(x)
    return x
