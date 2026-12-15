import torch


def get_device(allow_mps=False):
    """Pick CUDA if available, else (optionally) Apple-silicon MPS, else CPU.

    MPS is opt-in because torch sparse ops (used by the GCN models) are not
    supported on it.
    """
    if torch.cuda.is_available():
        return torch.device('cuda')
    if allow_mps and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')
