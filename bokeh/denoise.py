"""Optional bridge to a local JRDN Photo installation."""
from dataclasses import replace
from pathlib import Path
import json
import os
import subprocess
import tempfile

import numpy as np
import tifffile

from .adobe_input import main_page, orient, value
from .config import HOME, NO_WINDOW, ROOT
from .files import RAWS


def installation():
    folder = os.environ.get('BOKEH_JRDN')
    if not folder:
        return None
    folder = Path(folder).resolve()
    python_config = folder / 'python.txt'
    python = os.environ.get('BOKEH_JRDN_PYTHON')
    if not python and python_config.is_file():
        python = python_config.read_text('utf-8-sig').strip()
    if python and Path(python).is_file() and (folder / 'src' / 'engine.py').is_file():
        return folder, Path(python)
    return None


def can_offer(path):
    suffix = Path(path).suffix.lower()
    if suffix not in RAWS:
        return False
    if suffix == '.dng':
        try:
            with tifffile.TiffFile(path) as document:
                _, raw = main_page(document)
                return (int(raw.photometric) == 32803 and raw.samplesperpixel == 1
                        and value(raw, 33421) == (2, 2))
        except (OSError, ValueError):
            return False
    return True


def apply(photo, local, progress):
    folder, python = local
    scratch = HOME / 'tmp'
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='jrdn-', dir=scratch) as work:
        output = Path(work) / 'linear.npy'
        env = dict(os.environ, TEMP=work, TMP=work, PYTHONUTF8='1')
        env.pop('PYTHONPATH', None)
        command = [python, '-B', ROOT / 'tools' / 'jrdn_cnn.py', folder, photo.path, output]
        progress('JRDN-CNN · 读取 Bayer 原片')
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf8', errors='replace', env=env,
                              creationflags=NO_WINDOW) as process:
            result = {}
            for line in process.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    print(line.rstrip(), flush=True)
                    continue
                if isinstance(event, dict):
                    result.update(event)
                    if 'progress' in event:
                        progress('JRDN-CNN · ' + event['progress'])
            if process.wait() or 'orientation' not in result:
                raise RuntimeError('JRDN-CNN 降噪未完成。' + result.get('error', '详情见运行日志。') +
                                   '\n可重新打开照片并选择直接打开。')
        cleaned = orient(np.load(output, allow_pickle=False), result['orientation'])
    if cleaned.shape != photo.linear.shape or result['orientation'] != photo.ori:
        raise ValueError('JRDN-CNN 和 Adobe RAW 的像素范围或方向不同。可重新打开照片并选择直接打开。')
    if cleaned.dtype != np.float32 or not np.isfinite(cleaned).all():
        raise ValueError('JRDN-CNN 返回的线性像素无效。')
    print('JRDN-CNN', result['model'], result['noise'], cleaned.shape, flush=True)
    return replace(photo, denoised=cleaned)
