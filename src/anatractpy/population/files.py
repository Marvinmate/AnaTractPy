"""Portable content identity and filesystem operations used at population stage boundaries."""
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil


def digest(path):
    with Path(path).open('rb') as stream:
        value = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
        return value.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def link_or_copy(source, destination):
    """Share files on a single volume and copy when a hard link is unavailable."""
    try:
        os.link(Path(source).resolve(strict=True), destination)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EACCES, errno.EPERM, errno.EOPNOTSUPP, errno.EMLINK):
            raise
        shutil.copyfile(source, destination)
    return destination


def snapshot_verified(source, destination, expected):
    """Capture mutable external input, using COW when available; authenticate the saved bytes."""
    import sys
    source, destination = Path(source), Path(destination)
    if not expected or len(expected) != 64:
        raise ValueError(f'Missing SHA-256 for input {source}')
    if destination.exists():
        raise FileExistsError(destination)
    cloned = False
    if sys.platform == 'darwin':
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        clone = getattr(libc, 'clonefile', None)
        if clone is not None:
            clone.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
            clone.restype = ctypes.c_int
            cloned = clone(os.fsencode(source), os.fsencode(destination), 0) == 0
    elif sys.platform.startswith('linux'):
        import fcntl
        with source.open('rb') as src, destination.open('xb') as dst:
            try:
                fcntl.ioctl(dst.fileno(), 0x40049409, src.fileno())  # FICLONE, linux/fs.h
                cloned = True
            except OSError as error:
                if error.errno not in (errno.EOPNOTSUPP,errno.ENOTTY,errno.EXDEV,errno.EINVAL,errno.EPERM):
                    raise
        if not cloned:
            destination.unlink()
    try:
        if cloned:
            observed = digest(destination)
        else:
            checksum = hashlib.sha256()
            with source.open('rb') as src, destination.open('xb') as dst:
                for block in iter(lambda: src.read(1 << 20), b''):
                    dst.write(block)
                    checksum.update(block)
            observed = checksum.hexdigest()
        if observed != expected:
            raise ValueError(f'Input contents changed since inventory: {source}')
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
