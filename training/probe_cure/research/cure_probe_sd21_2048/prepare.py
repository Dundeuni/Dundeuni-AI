from common import hashlib, np
from PIL import Image
from scipy.fftpack import dct


def phash(im):
    a = np.asarray(
        im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float
    )
    a = dct(dct(a, axis=0), axis=1)[:8, :8]
    bits = (a > np.median(a)).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def pixel(im):
    return hashlib.sha256(
        np.asarray(im.convert("RGB"), dtype=np.uint8).tobytes()
    ).hexdigest()
