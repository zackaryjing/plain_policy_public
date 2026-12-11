"""Fetch pinned, author-published OpenVLA RLDS files with checksums."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.request


def checksum(path, item):
    digest = hashlib.sha256() if 'lfs' in item else hashlib.sha1()
    if 'lfs' not in item:
        digest.update(f'blob {item["size"]}\0'.encode())
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=32)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    validate_manifest(manifest)
    args.destination.mkdir(parents=True, exist_ok=True)
    (args.destination / 'download_plan.json').write_text(json.dumps(manifest, indent=2))
    def download(item):
        relative = Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('invalid upstream path')
        path = args.destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        expected = item['lfs']['oid'] if 'lfs' in item else item['oid']
        if path.exists():
            if path.stat().st_size == item['size'] and checksum(path, item) == expected:
                return {'path': item['path'], 'verified': True, 'reused': True}
            raise ValueError(f'existing file checksum differs: {path}')
        partial = path.with_suffix(path.suffix + '.partial')
        for attempt in range(6):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                if offset < item['size']:
                    route='resolve' if 'lfs' in item else 'raw'
                    url = (f'https://huggingface.co/datasets/{manifest["repo_id"]}/{route}/'
                           f'{manifest["revision"]}/{item["path"]}')
                    headers={}
                    if offset:
                        url += f'?download=true&range_start={offset}'
                        headers['Range']=f'bytes={offset}-{item["size"]-1}'
                    request = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(request, timeout=90) as response:
                        if response.status == 206:
                            if response.headers.get('Content-Range') != f'bytes {offset}-{item["size"]-1}/{item["size"]}':
                                raise RuntimeError('upstream byte range differs')
                        elif response.status == 200 and offset == 0:
                            pass
                        else:
                            raise RuntimeError('upstream does not support this resume request')
                        with partial.open('ab') as stream:
                            for block in iter(lambda: response.read(4 * 1024**2), b''):
                                stream.write(block)
                if partial.stat().st_size != item['size']:
                    raise RuntimeError('download size differs')
                if checksum(partial, item) != expected:
                    raise RuntimeError(f'upstream checksum differs: {item["path"]}')
                os.replace(partial, path)
                return {'path': item['path'], 'bytes': item['size'], 'verified': True}
            except Exception as error:
                if attempt == 5:
                    raise
                print(json.dumps({'retry': attempt + 1, 'path': item['path'],
                                  'error': type(error).__name__, 'http_status': getattr(error, 'code', None)}), flush=True)
                time.sleep(min(30, 2**attempt))
    reports = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(download, item) for item in manifest['files']]):
            report = future.result(); reports.append(report)
            print(json.dumps({'completed': len(reports), 'total': len(manifest['files']), **report}), flush=True)
    manifest.update(complete=True, verified_files=reports)
    temporary = args.destination / 'upstream_manifest.json.tmp'
    temporary.write_text(json.dumps(manifest, indent=2))
    os.replace(temporary, args.destination / 'upstream_manifest.json')
    print(json.dumps({'complete': True, 'revision': manifest['revision']}), flush=True)


def validate_manifest(manifest):
    if manifest['repo_id'] != 'openvla/modified_libero_rlds':
        raise ValueError('expected the pinned official OpenVLA manifest')
    suite=manifest.get('suite','libero_object')
    if suite not in ('libero_object','libero_spatial','libero_goal','libero_10'):
        raise ValueError('unsupported suite')
    prefix=f'{suite}_no_noops/1.0.0/'
    files=manifest['files'];paths=[item['path'] for item in files]
    if len(paths)!=len(set(paths)) or not all(path.startswith(prefix) for path in paths):
        raise ValueError('duplicate files or files from a different suite')
    metadata={prefix+'dataset_info.json',prefix+'features.json'}
    shards=[path for path in paths if path not in metadata]
    # The pinned upstream Long builder spells its shard dataset name liber_o10.
    shard_name='liber_o10' if suite=='libero_10' else suite
    pattern=re.compile(re.escape(prefix+shard_name)+r'-train.tfrecord-(\d{5})-of-(\d{5})')
    matches=[pattern.fullmatch(path) for path in shards]
    if not metadata.issubset(paths) or not matches or not all(matches):
        raise ValueError('missing metadata or invalid shard names')
    totals={int(m.group(2)) for m in matches}
    if totals!={len(shards)} or {int(m.group(1)) for m in matches}!=set(range(len(shards))):
        raise ValueError('incomplete shard coverage')


if __name__ == '__main__':
    main()
