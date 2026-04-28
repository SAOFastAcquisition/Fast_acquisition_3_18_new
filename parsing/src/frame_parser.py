"""
Низкоуровневый парсинг фреймов из бинарного файла
"""
import numpy as np
from pathlib import Path
import gzip

from radio_constants import HardwareConfig, RawFrame


class FrameParser:
    """Парсер бинарного потока данных радиометра"""

    # Маски для полей в служебных словах
    WORD0_FRAME_NUM_MASK = 0xFFFFFFF
    WORD0_N_AVER_SHIFT = 32
    WORD0_N_AVER_MASK = 0xFF
    WORD0_BOUND_LEFT_SHIFT = 40
    WORD0_BOUND_LEFT_MASK = 0x1FF
    WORD0_BOUND_RIGHT_SHIFT = 49
    WORD0_BOUND_RIGHT_MASK = 0x1FF

    WORD1_ATT1_MASK = 0x3F
    WORD1_ATT2_SHIFT = 6
    WORD1_ATT2_MASK = 0x3F
    WORD1_ATT3_SHIFT = 12
    WORD1_ATT3_MASK = 0x3F
    WORD1_POLARIZATION_SHIFT = 18
    WORD1_POLARIZATION_MASK = 0x1
    WORD1_NOISE_GEN_SHIFT = 20
    WORD1_NOISE_GEN_MASK = 0x1
    WORD1_BAND_SHIFT = 32
    WORD1_BAND_MASK = 0xF

    # Структура фрейма для numpy
    FRAME_DTYPE = np.dtype([
        ('word0', '<u8'),
        ('word1', '<u8'),
        ('data', '<f4', 256)
    ])

    def __init__(self, file_path: Path):
        self.file_path = Path(file_path)
        self._file_handle = None
        self._is_gzipped = file_path.suffix == '.gz'
        self._total_frames = None

    def __enter__(self):
        self._file_handle = (gzip.open(self.file_path, 'rb') if self._is_gzipped
                            else open(self.file_path, 'rb'))
        return self

    def __exit__(self, *args):
        if self._file_handle:
            self._file_handle.close()

    @property
    def file_size(self) -> int:
        return 0 if self._is_gzipped else self.file_path.stat().st_size

    @property
    def total_frames(self) -> int:
        if self._total_frames is None:
            if self._is_gzipped:
                self._total_frames = 0
                with self.__class__(self.file_path) as p:
                    for _ in p.iterate_frames():
                        self._total_frames += 1
            else:
                self._total_frames = self.file_size // HardwareConfig.FRAME_SIZE_BYTES
        return self._total_frames

    def _read_chunk(self, chunk_size: int = 1024) -> np.ndarray:
        bytes_to_read = chunk_size * HardwareConfig.FRAME_SIZE_BYTES
        data = self._file_handle.read(bytes_to_read)
        if not data:
            return np.array([], dtype=self.FRAME_DTYPE)

        valid = (len(data) // HardwareConfig.FRAME_SIZE_BYTES) * HardwareConfig.FRAME_SIZE_BYTES
        return np.frombuffer(data[:valid], dtype=self.FRAME_DTYPE)

    def parse_frame(self, rec) -> RawFrame:
        w0, w1 = rec['word0'], rec['word1']
        data = rec['data']

        return RawFrame(
            frame_num=w0 & self.WORD0_FRAME_NUM_MASK,
            n_aver=(w0 >> self.WORD0_N_AVER_SHIFT) & self.WORD0_N_AVER_MASK,
            bound_left=(w0 >> self.WORD0_BOUND_LEFT_SHIFT) & self.WORD0_BOUND_LEFT_MASK,
            bound_right=(w0 >> self.WORD0_BOUND_RIGHT_SHIFT) & self.WORD0_BOUND_RIGHT_MASK,
            attenuators=(
                w1 & self.WORD1_ATT1_MASK,
                (w1 >> self.WORD1_ATT2_SHIFT) & self.WORD1_ATT2_MASK,
                (w1 >> self.WORD1_ATT3_SHIFT) & self.WORD1_ATT3_MASK
            ),
            polarization='right' if (w1 >> self.WORD1_POLARIZATION_SHIFT) & 1 else 'left',
            noise_gen=bool((w1 >> self.WORD1_NOISE_GEN_SHIFT) & 1),
            band=((w1 >> self.WORD1_BAND_SHIFT) & self.WORD1_BAND_MASK) - 1,
            power=data[0::2].copy(),      # четные индексы
            good_fraction=data[1::2].copy()  # нечетные индексы
        )

    def iterate_frames(self, chunk_size: int = 1024):

        while True:
            chunk = self._read_chunk(chunk_size)
            if len(chunk) == 0:
                break
            for rec in chunk:
                yield self.parse_frame(rec)
