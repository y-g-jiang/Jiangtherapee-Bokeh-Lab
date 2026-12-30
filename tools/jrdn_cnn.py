"""Run the local JRDN-CNN engine with a blind Bayer noise estimate."""
import json
from pathlib import Path
import struct
import sys
import traceback


def emit(**event):
    print(json.dumps(event, ensure_ascii=True), flush=True)


def apply_gain_maps(image, data):
    """Parse the four phase-specific DNG GainMap opcodes of the 17 Ultra."""
    import cv2
    import numpy as np

    if data is None:
        return
    height, width = image.shape[:2]
    count, = struct.unpack_from('>I', data)
    offset = 4
    maps = {}
    for _ in range(count):
        opcode, _, _, length = struct.unpack_from('>4I', data, offset)
        offset += 16
        y, x, bottom, right, plane, planes, dy, dx, rows, cols, sy, sx, oy, ox, channels = (
            struct.unpack_from('>10I4dI', data, offset))
        if (opcode != 9 or (y, x) not in ((0, 0), (0, 1), (1, 0), (1, 1))
                or (y, x) in maps or (bottom, right, plane, planes, dy, dx, channels)
                != (height, width, 0, 1, 2, 2, 1) or length != 76 + rows * cols * 4
                or not np.isfinite((sy, sx, oy, ox)).all() or min(sy, sx) <= 0):
            raise ValueError('当前手机 DNG 的镜头增益布局不受支持。')
        table = np.frombuffer(data, dtype='>f4', count=rows * cols, offset=offset + 76)
        table = table.reshape(rows, cols).astype(np.float32)
        if not np.isfinite(table).all() or table.min() <= 0:
            raise ValueError('手机 DNG 的镜头增益无效。')
        x_coords = ((np.arange(width, dtype='f') + .5) / width - ox) / sx
        y_coords = ((np.arange(height, dtype='f') + .5) / height - oy) / sy
        maps[y, x] = table, x_coords, y_coords
        offset += length
    if len(maps) != 4 or offset != len(data):
        raise ValueError('手机 DNG 缺少完整的四相位镜头增益。')

    def interpolate(phase, rows):
        table, x_coords, y_coords = maps[phase]
        return cv2.remap(table, *np.meshgrid(x_coords, y_coords[rows]), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    for start in range(0, height, 128):
        rows = slice(start, start + 128)
        image[rows, :, 0] *= interpolate((1, 1), rows)
        image[rows, :, 1] *= (interpolate((0, 1), rows) + interpolate((1, 0), rows)) * .5
        image[rows, :, 2] *= interpolate((0, 0), rows)


def phone_bayer(path):
    """Read the 17 Ultra Bayer DNG, including files compressed as JPEG XL."""
    import numpy as np
    import tifffile

    if path.suffix.lower() != '.dng':
        return None
    with tifffile.TiffFile(path) as document:
        root = document.pages[0]
        for page in (root, *(root.pages or ())):
            if int(page.photometric) == 32803 and page.subfiletype == 0:
                tags = {tag.code: tag.value for image in (root, page) for tag in image.tags.values()}
                break
        else:
            return None
        if not any(k in str(tags.get(272, '')) for k in ('17 Ultra', '25128PNA1')):
            return None
        h, w = 3072, 4096
        if (page.shape != (h, w) or tags.get(33421) != (2, 2)
                or bytes(tags.get(33422, ())) != bytes((2, 1, 1, 0))
                or tags.get(50829) != (0, 0, h, w) or tags.get(50713) != (2, 2)
                or any(key in tags for key in (50712, 50715, 50716, 51008))):
            raise ValueError('当前 17 Ultra DNG 与已支持的主摄 Bayer 布局不同。')
        black = np.asarray(tags[50714], dtype='f').reshape(4, 2)
        if np.any(black[:, 1] <= 0):
            raise ValueError('手机 DNG 的黑电平无效。')
        black = (black[:, 0] / black[:, 1]).reshape(2, 2)
        white = float(tags[50717])
        if not np.isfinite(black).all() or np.any(black >= white):
            raise ValueError('手机 DNG 的黑白电平无效。')
        mosaic = page.asarray().astype(np.float32)
        for y, x in np.ndindex(2, 2):
            samples = mosaic[y::2, x::2]
            samples -= black[y, x]
            samples /= white - black[y, x]
        return (np.ascontiguousarray(mosaic[::-1, ::-1]),
                int(tags.get(274, 1)), tags.get(51009))


def main(folder, source, output):
    from blind_noise import estimate

    sys.path.insert(0, str(folder / 'src'))
    import engine as jrdn
    import numpy as np

    phone = phone_bayer(source)
    is_phone = phone is not None
    if not is_phone:
        mosaic, saturated, metadata = jrdn.decode_file(source)
        del saturated
        orientation = metadata['dng_orientation']
    else:
        mosaic, orientation, opcodes = phone
        del phone
    emit(progress='盲估计原片噪声')
    prior, noise = estimate(mosaic)
    emit(noise=noise)
    image, info = jrdn.infer(mosaic, prior, 'cnn', 'reference',
                             lambda percent, message: emit(progress=f'{message} {percent:.0f}%'))
    del mosaic
    if not is_phone:
        image = np.moveaxis(jrdn.restore_geometry(np.moveaxis(image, 2, 0), metadata), 0, 2)
    else:
        image = image[::-1, ::-1]
        apply_gain_maps(image, opcodes)
    np.save(output, image, allow_pickle=False)
    emit(orientation=orientation, model=info, noise=noise)


if __name__ == '__main__':
    try:
        main(*map(Path, sys.argv[1:]))
    except Exception as exc:
        traceback.print_exc()
        emit(error=str(exc) or type(exc).__name__)
        sys.exit(1)
