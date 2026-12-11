"""Match RLDS instructions to LIBERO filenames, including Long scene prefixes."""
from pathlib import PurePosixPath
import re


def converted_task_filename(language,source_path):
    source=PurePosixPath(source_path).name
    if not source.endswith('_demo.hdf5'):
        raise ValueError('unexpected upstream demonstration filename')
    task=source.removesuffix('_demo.hdf5')
    task=re.sub(r'^[A-Z][A-Z_]*_SCENE\d+_','',task)
    filename=language.replace(' ','_')+'_demo.hdf5'
    if task.replace('_',' ')!=language or PurePosixPath(filename).name!=filename:
        raise ValueError('task language and upstream file identity differ')
    return filename
