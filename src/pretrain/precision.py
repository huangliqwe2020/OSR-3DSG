"""BF16 autocast with FP32 master parameters and sensitive reductions."""
from contextlib import nullcontext
from functools import wraps
import torch


def validate_precision(precision, device):
    if precision not in ('fp32', 'bf16'):
        raise ValueError('training.precision must be fp32 or bf16')
    if precision == 'bf16' and (
            torch.device(device).type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('BF16 training requires a CUDA device with BF16 support')
    return precision


def training_autocast(precision):
    return (torch.autocast(device_type='cuda', dtype=torch.bfloat16)
            if precision == 'bf16' else nullcontext())


def fp32_math(function):
    """Keep loss reductions in FP32 while preserving the legacy FP32 path."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        tensors = [x for x in (*args, *kwargs.values()) if torch.is_tensor(x)]
        if not tensors:
            return function(*args, **kwargs)
        device = tensors[0].device.type
        active = torch.is_autocast_enabled(device)
        low_precision = any(x.dtype in (torch.float16, torch.bfloat16) for x in tensors)
        if not active and not low_precision:
            return function(*args, **kwargs)
        def promote(x):
            return x.float() if torch.is_tensor(x) and x.dtype in (
                torch.float16, torch.bfloat16) else x
        with torch.autocast(device_type=device, enabled=False):
            return function(*(promote(x) for x in args),
                            **{k: promote(v) for k, v in kwargs.items()})
    return wrapped
