"""Report every Phase 1 prerequisite, returning nonzero on missing items."""
from importlib.metadata import PackageNotFoundError, version
import argparse
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess


def main(required_sumo_version=None):
    missing = []
    print('Python', platform.python_version())
    home = os.environ.get('SUMO_HOME')
    print('SUMO_HOME', home)
    if not home or not (Path(home) / 'tools').is_dir():
        missing.append('SUMO_HOME/tools')
    for command in ('sumo', 'sumo-gui', 'netconvert'):
        if shutil.which(command):
            banner = subprocess.check_output([command, '--version'], text=True).splitlines()[0]
            print(banner)
            if required_sumo_version:
                match = re.search(r'\b(\d+\.\d+\.\d+)\b', banner)
                if not match or match.group(1) != required_sumo_version:
                    missing.append(f'{command} version must be {required_sumo_version}')
        else:
            missing.append(command)
    for package in ('sumo-rl', 'gymnasium', 'pettingzoo', 'traci', 'sumolib', 'numpy'):
        try:
            installed = version(package)
            print(package, installed)
            if required_sumo_version and package in ('traci', 'sumolib') and installed != required_sumo_version:
                missing.append(f'{package} version must be {required_sumo_version}')
        except PackageNotFoundError:
            missing.append(package)
    if missing:
        raise SystemExit('Missing: ' + ', '.join(missing))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-sumo-version')
    main(parser.parse_args().require_sumo_version)
