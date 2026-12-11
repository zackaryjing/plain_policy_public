"""Control the MuJoCo visual mask without changing simulation or dependencies.

MuJoCo 2.3.7's uint8 views have zero strides with the installed NumPy 2.
The six bytes in MjvOption.geomgroup still exist contiguously in native memory;
writing through that checked native view avoids aliasing every group to group 0.
"""
import ctypes
import importlib.metadata
import importlib.util
import sys
import numpy as np


RENDER_MODES=('visual-only','legacy')
RENDER_FIX_VERSION='native_geomgroup_v1'


def runtime_provenance():
    packages={}
    for name in ('numpy','mujoco','robosuite','libero','torch','torchvision'):
        try: version=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: version=None
        spec=importlib.util.find_spec(name)
        packages[name]={'version':version,'source':spec.origin if spec is not None else None}
    return {'python':sys.executable,'packages':packages}


def native_geomgroup(vopt):
    field=vopt.geomgroup
    if field.shape!=(6,) or field.dtype!=np.dtype('uint8'):
        raise RuntimeError(f'unsupported MuJoCo geomgroup: {field.shape}, {field.dtype}')
    # MjvOption declares mjtByte geomgroup[mjNGROUP], where mjNGROUP is six.
    # Keep vopt alive while using this view. Do not use this for arbitrary arrays.
    return np.ctypeslib.as_array((ctypes.c_ubyte*6).from_address(field.ctypes.data))


def configure_visual_mask(env, mode):
    if mode not in RENDER_MODES: raise ValueError(f'unknown render mode: {mode}')
    import mujoco
    context=env.sim._render_context_offscreen
    if context is None: raise RuntimeError('offscreen render context has not been created')
    groups=native_geomgroup(context.vopt)
    before=groups.copy().tolist()
    if mode=='visual-only':
        groups[0]=0
        groups[1]=1
        if groups[0]!=0 or groups[1]!=1: raise RuntimeError('visual mesh mask was not applied')
    return {'mode':mode,'fix_version':RENDER_FIX_VERSION if mode=='visual-only' else None,
            'numpy':np.__version__,'mujoco':mujoco.__version__,
            'python_geomgroup_strides':list(context.vopt.geomgroup.strides),
            'native_geomgroup_before':before,'native_geomgroup_after':groups.copy().tolist()}


def verify_visual_mask(env, mode):
    if mode=='visual-only':
        groups=native_geomgroup(env.sim._render_context_offscreen.vopt)
        if groups[:2].tolist()!=[0,1]:
            raise RuntimeError('collision mesh mask changed during the episode; refusing corrupted observations')
