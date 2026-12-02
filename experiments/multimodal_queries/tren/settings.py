"""Explicit portable paths. No model imports or downloads during replay."""
import json
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get('MULTI_QUERY_CONFIG', CODE / 'config.local.json')).expanduser().resolve()
if not CONFIG_PATH.is_file():
    raise SystemExit('Copy config.example.json to config.local.json and set data_root; see README.md.')
CFG = json.loads(CONFIG_PATH.read_text())
for directory in CFG.get('dependency_dirs', []):
    directory = Path(directory).expanduser()
    sys.path.insert(0, str((CONFIG_PATH.parent / directory).resolve() if not directory.is_absolute() else directory))


def asset_path(name):
    value = CFG.get(name)
    if not value:
        raise ValueError('Configure ' + name + ' in ' + str(CONFIG_PATH))
    path = Path(value).expanduser()
    return (CONFIG_PATH.parent / path).resolve() if not path.is_absolute() else path.resolve()


DATA = asset_path('data_root')
OUTPUT = asset_path('output_root')
LIVE = os.environ.get('MULTI_QUERY_LIVE') == '1'


def media_path(value):
    """Catalog media may reference only files beneath the configured data root."""
    path = (DATA / value).resolve()
    if not path.is_relative_to(DATA):
        raise ValueError('Media path escapes data_root')
    return path
