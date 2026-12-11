"""Copy existing raw HDF5 files to an explicitly named local cache."""
import argparse
import json
from pathlib import Path
import shutil
import os
from tqdm.auto import tqdm


def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',required=True); p.add_argument('--destination',required=True); args=p.parse_args()
    source=Path(args.source).resolve(); target=Path(args.destination).resolve()
    if source==target: raise ValueError('cache must differ from source')
    paths=sorted(source.glob('*.hdf5'))
    if len(paths)!=10: raise ValueError('expected exactly ten task files')
    target.mkdir(parents=True,exist_ok=True); manifest=[]
    for path in tqdm(paths,desc='Stage existing LIBERO HDF5'):
        destination=target/path.name; info=path.stat()
        if not destination.exists() or destination.stat().st_size!=info.st_size or destination.stat().st_mtime_ns!=info.st_mtime_ns:
            temp=destination.with_suffix('.copying'); shutil.copy2(path,temp); os.replace(temp,destination)
        manifest.append({'source':str(path),'cache':str(destination),'bytes':info.st_size,'mtime_ns':info.st_mtime_ns})
    (target/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
    for name in ('conversion_manifest.json','render_manifest.json'):
        if (source/name).is_file():shutil.copy2(source/name,target/name)


if __name__=='__main__': main()
