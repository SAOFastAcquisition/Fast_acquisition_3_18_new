"""
Константы и типы данных для радиометра 3-18 ГГц
"""
from dataclasses import dataclass
from typing import List, Tuple, Optional
from pathlib import Path
import numpy as np


# ============= АППАРАТНЫЕ КОНСТАНТЫ =============
class HardwareConfig:
    """Железо-зависимые константы"""
    FFT_SIZE = 32768                # размер БПФ
    BINS_PER_FRAME = 128            # частотных бинов во фрейме
    WORDS_PER_FRAME = 130           # слов во фрейме
    BYTES_PER_WORD = 8
    FRAME_SIZE_BYTES = WORDS_PER_FRAME * BYTES_PER_WORD  # 1040 байт

    # Частоты дискретизации по каналам (МГц)
    SAMPLING_RATES = {
        0: 5400, 1: 5400, 2: 4800, 3: 5400,
        4: 5400, 5: 5400, 6: 5400, 7: 5400,
    }

    # Базовое частотное разрешение при n_aver=1 (МГц)
    DELTA_F_BASE = 0.082397461


# ============= ЧАСТОТНЫЙ ПЛАН =============
@dataclass
class BandInfo:
    """Информация о частотной полосе"""
    band_num: int
    name: str
    freq_min: float      # мин частота полезной полосы (МГц)
    freq_max: float      # макс частота полезной полосы (МГц)
    fs: float            # частота дискретизации (МГц)
    nyquist_min: float   # начало зоны Найквиста (МГц)
    nyquist_max: float   # конец зоны Найквиста (МГц)
    inverted: bool       # инверсия спектра?


BAND_TABLE = {
    0: BandInfo(0, "0-2500", 0, 2500, 5400, 0, 2700, False),
    1: BandInfo(1, "2900-5200", 2900, 5200, 5400, 2700, 5400, True),
    2: BandInfo(2, "5200-6500", 5200, 6500, 4800, 4800, 7200, False),
    3: BandInfo(3, "6500-8800", 6500, 8800, 5400, 6300, 9000, False),
    4: BandInfo(4, "8800-11100", 8800, 11100, 5400, 8600, 11300, False),
    5: BandInfo(5, "11100-13400", 11100, 13400, 5400, 10900, 13600, True),
    6: BandInfo(6, "13400-15700", 13400, 15700, 5400, 13200, 15900, True),
    7: BandInfo(7, "15700-18000", 15700, 18000, 5400, 15500, 18200, True),
}


# ============= СТРУКТУРЫ ДАННЫХ =============
@dataclass
class RawFrame:
    """Сырой фрейм после парсинга"""
    frame_num: int
    n_aver: int
    bound_left: int
    bound_right: int
    attenuators: Tuple[int, int, int]
    polarization: str  # 'left' или 'right'
    noise_gen: bool
    band: int  # 0-7
    power: np.ndarray      # 128 значений, float32
    good_fraction: np.ndarray  # 128 значений, float32 (0-1)


@dataclass
class ObservationMetadata:
    """Метаданные наблюдения"""
    file_path: Path
    file_size: int
    total_frames: int
    n_aver_mode: int
    active_bands: List[int]
    polarizations_present: List[str]
    observation_type: str  # 'sun', 'moon', 'ng_calibration', 'test', 'unknown'
    observation_date: str = ''


# ============= ФУНКЦИИ-ПОМОЩНИКИ =============
def get_frequency_axis(band: int, n_aver: int) -> np.ndarray:
    """
    Возвращает частотную шкалу для полезной полосы канала (МГц)
    """
    info = BAND_TABLE[band]
    n_bins = HardwareConfig.FFT_SIZE // n_aver

    # Полная шкала Найквиста
    freqs = np.linspace(info.nyquist_min, info.nyquist_max, n_bins)

    # Обрезаем до полезной полосы
    mask = (freqs >= info.freq_min) & (freqs <= info.freq_max)
    freqs = freqs[mask]

    if info.inverted:
        freqs = freqs[::-1]

    return freqs


def get_observation_type(path: Path) -> str:
    """Определяет тип наблюдения по пути к файлу"""
    name = str(path).lower()
    if 'sun' in name:
        return 'sun'
    if 'moon' in name:
        return 'moon'
    if 'ng_calibration' in name or 'calibr' in name:
        return 'ng_calibration'
    if 'test' in name:
        return 'test'
    return 'unknown'
