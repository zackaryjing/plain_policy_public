"""Configure the renderer used by LIBERO worker processes."""

import os
from pathlib import Path
import sys


def configure_rendering():
    libero_config = Path(sys.prefix) / 'libero_config'
    if (libero_config / 'config.yaml').is_file():
        os.environ.setdefault('LIBERO_CONFIG_PATH', str(libero_config))

    backend = os.environ.setdefault('MUJOCO_GL', 'egl')
    if backend in ('egl', 'osmesa'):
        os.environ.setdefault('PYOPENGL_PLATFORM', backend)

    egl_root = os.environ.get('PLAIN_EGL_ROOT')
    if backend != 'egl' or not egl_root:
        return

    root = Path(egl_root).resolve()
    vendor = root / 'extracted' / '10_nvidia.json'
    libraries = root / 'egl_lib'
    if not vendor.is_file() or not (libraries / 'libEGL_nvidia.so.0').is_file():
        raise FileNotFoundError(f'Missing NVIDIA EGL files in {root}')
    os.environ.setdefault('__EGL_VENDOR_LIBRARY_FILENAMES', str(vendor))
    previous = os.environ.get('LD_LIBRARY_PATH', '').split(os.pathsep)
    paths = [str(libraries), *filter(None, previous)]
    os.environ['LD_LIBRARY_PATH'] = os.pathsep.join(dict.fromkeys(paths))
