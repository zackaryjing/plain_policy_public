"""Create a local LIBERO configuration without an interactive prompt."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='LIBERO source checkout')
    parser.add_argument('--config-dir', type=Path, default=Path('.libero-config'))
    parser.add_argument('--datasets', type=Path, default=Path('data'))
    args = parser.parse_args()

    root = args.source.resolve() / 'libero' / 'libero'
    paths = {key: root / name for key, name in (
        ('bddl_files', 'bddl_files'),
        ('init_states', 'init_files'),
        ('assets', 'assets'),
    )}
    missing = [str(path) for path in paths.values() if not path.is_dir()]
    if missing:
        parser.error(f'Expected a LIBERO source checkout with assets. Missing {", ".join(missing)}')

    args.config_dir.mkdir(parents=True, exist_ok=True)
    config = args.config_dir / 'config.yaml'
    paths.update(benchmark_root=root, datasets=args.datasets.resolve())
    config.write_text(json.dumps({key: str(path) for key, path in paths.items()}, indent=2) + '\n')
    print(config.resolve())


if __name__ == '__main__':
    main()
