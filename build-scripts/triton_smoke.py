"""Cold-cache launch of the package's own Triton kernels on this GPU.

Runs against a portable bundle on a box with no C toolchain and an empty
Triton cache: the first launch then builds the HIP glue and the kernels
from what the bundle carries alone, which is the whole runtime path a
user gets. Run by qualify_thenoise.sh / qualify_thenoise.ps1.
"""
import sys

import torch
import torch.nn.functional as F

from thenoise.utils.head_major import _walks_source, head_major
from thenoise.utils.wide_head_attention import (wide_head_attention,
                                                wide_head_attention_for,
                                                wide_head_attention_serves)


def check_head_major(device):
    projection = torch.randn(2, 5, 4 * 64, dtype=torch.bfloat16, device=device)
    heads = projection.view(2, 5, 4, 64).permute(0, 2, 1, 3)
    if not _walks_source(heads):
        raise AssertionError("head_major would not take the kernel path")
    out = head_major(heads)
    if not (out.is_contiguous() and torch.equal(out, heads.contiguous())):
        raise AssertionError("head_major changed the copy")
    return "head_major kernel OK"


def check_wide_head(device):
    if torch.version.hip is None:
        return "wide_head_attention skipped (not ROCm)"
    q, k, v = (torch.randn(2, 3, 48, 256, dtype=torch.bfloat16, device=device)
               for _ in range(3))
    if not (wide_head_attention_for(device) and wide_head_attention_serves(q, k, v)):
        raise AssertionError("wide_head_attention would not take the kernel path")
    out = wide_head_attention(q, k, v)
    ref = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(2, 48, 768)
    if out.shape != ref.shape or not torch.allclose(out.float(), ref.float(),
                                                    atol=2e-2, rtol=2e-2):
        raise AssertionError("wide_head_attention disagrees with SDPA")
    return "wide_head_attention kernel OK"


def main():
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        print("no usable GPU", file=sys.stderr)
        return 1
    device = torch.device("cuda")
    print("; ".join([check_head_major(device), check_wide_head(device)]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
