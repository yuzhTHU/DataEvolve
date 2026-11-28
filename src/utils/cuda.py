"""Optional CuPy backend for large array operations."""


def try_cuda(function, *args):
    try:
        import cupy as cp
        device_errors = (ImportError, OSError, cp.cuda.runtime.CUDARuntimeError, cp.cuda.memory.OutOfMemoryError,
                         cp.cuda.cublas.CUBLASError, cp.cuda.cufft.CuFFTError, cp.cuda.cusolver.CUSOLVERError)
    except (ImportError, OSError):
        return None
    try:
        if cp.cuda.runtime.getDeviceCount():
            return function(cp, *args)
    except device_errors:
        # An unavailable device or insufficient workspace falls back to the CPU.
        pass
    return None


def device_matrix(cp, x):
    if not x.flags.c_contiguous:
        return cp.asarray(x, blocking=True)
    device = cp.empty(x.shape, dtype=x.dtype)
    device.set(x)
    return device
