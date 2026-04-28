"""
frequency_calculator.py - расчёт частотных сеток для каналов
Использует BandInfo из пакета парсинга
"""
import numpy as np
import xarray as xr
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class BandInfo:
    """Информация о частотной полосе (из пакета парсинга)"""
    band_num: int
    name: str
    freq_min: float      # мин частота полезной полосы (МГц)
    freq_max: float      # макс частота полезной полосы (МГц)
    fs: float            # частота дискретизации (МГц)
    nyquist_min: float   # начало зоны Найквиста (МГц)
    nyquist_max: float   # конец зоны Найквиста (МГц)
    inverted: bool       # инверсия спектра?


# Таблица параметров каналов из пакета парсинга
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


class FrequencyCalculator:
    """
    Расчёт частотных сеток для каналов с учётом:
    - Зоны Найквиста (полная полоса)
    - Полезной полосы (с защитными интервалами)
    - Инверсии спектра
    """

    def __init__(self, dataset: xr.Dataset, band_table: dict = None):
        """
        Параметры:
        ----------
        dataset : xr.Dataset
            Загруженный датасет
        band_table : dict
            Таблица параметров каналов (по умолчанию BAND_TABLE)
        """
        self.ds = dataset
        self.band_table = band_table or BAND_TABLE
        self.n_aver = dataset.attrs.get('n_aver', 128)
        self.cached_frequencies = {}  # кэш для ускорения

    def get_nyquist_frequencies(self, band: int, kf: int = 1) -> np.ndarray:
        """
        Возвращает частотную сетку для ВСЕЙ зоны Найквиста (МГц)

        Параметры:
        ----------
        band : int
            Номер канала
        kf : int
            Коэффициент уменьшения разрешения (степень двойки)

        Returns:
        --------
        np.ndarray
            Массив частот для всех бинов зоны Найквиста
        """
        cache_key = (band, kf, 'nyquist')
        if cache_key in self.cached_frequencies:
            return self.cached_frequencies[cache_key]

        # Получаем параметры канала из таблицы
        info = self.band_table[band]
        nyquist_min = info.nyquist_min
        nyquist_max = info.nyquist_max
        inverted = info.inverted

        # Количество бинов после усреднения
        n_bins_original = self.ds.dims['bin']
        n_bins = n_bins_original // kf

        # Шаг по частоте в зоне Найквиста
        delta_f = (nyquist_max - nyquist_min) / n_bins  # МГц

        # Создаём сетку частот
        j = np.arange(n_bins)

        freqs = nyquist_min + (j + 0.5) * delta_f

        self.cached_frequencies[cache_key] = freqs
        return freqs

    def get_useful_frequencies(self, band: int, kf: int = 1) -> np.ndarray:
        """
        Возвращает частотную сетку только для ПОЛЕЗНОЙ полосы (МГц)

        Параметры:
        ----------
        band : int
            Номер канала
        kf : int
            Коэффициент уменьшения разрешения

        Returns:
        --------
        np.ndarray
            Массив частот только для бинов полезной полосы
        """
        cache_key = (band, kf, 'useful')
        if cache_key in self.cached_frequencies:
            return self.cached_frequencies[cache_key]

        # Получаем полную сетку Найквиста
        all_freqs = self.get_nyquist_frequencies(band, kf)

        # Получаем границы полезной полосы
        info = self.band_table[band]
        useful_min = info.freq_min
        useful_max = info.freq_max

        # Маска полезной полосы
        mask = (all_freqs >= useful_min) & (all_freqs <= useful_max)

        useful_freqs = all_freqs[mask]
        self.cached_frequencies[cache_key] = useful_freqs
        return useful_freqs

    def get_useful_mask(self, band: int, kf: int = 1) -> np.ndarray:
        """
        Возвращает булеву маску бинов, попадающих в полезную полосу

        Returns:
        --------
        np.ndarray
            Маска длиной n_bins, True для бинов в полезной полосе
        """
        cache_key = (band, kf, 'mask')
        if cache_key in self.cached_frequencies:
            return self.cached_frequencies[cache_key]

        all_freqs = self.get_nyquist_frequencies(band, kf)
        info = self.band_table[band]

        mask = (all_freqs >= info.freq_min) & (all_freqs <= info.freq_max)
        self.cached_frequencies[cache_key] = mask
        return mask

    def get_frequency_step(self, band: int, kf: int = 1) -> float:
        """
        Возвращает шаг по частоте в зоне Найквиста (МГц)
        """
        info = self.band_table[band]
        n_bins = self.ds.dims['bin'] // kf
        return (info.nyquist_max - info.nyquist_min) / n_bins

    def get_frequency_bin(self, band: int, target_freq_mhz: float,
                         kf: int = 1) -> Tuple[int, float, bool]:
        """
        Находит ближайший бин к заданной частоте в зоне Найквиста

        Returns:
        --------
        Tuple[int, float, bool]
            (индекс бина, реальная частота, попадает_ли_в_полезную_полосу)
        """
        freqs = self.get_nyquist_frequencies(band, kf)
        idx = np.argmin(np.abs(freqs - target_freq_mhz))
        actual_freq = freqs[idx]

        # Проверяем, попадает ли в полезную полосу
        info = self.band_table[band]
        in_useful = (info.freq_min <= actual_freq <= info.freq_max)

        return idx, actual_freq, in_useful

    def get_frequency_range(self, band: int, freq_min: float, freq_max: float,
                           kf: int = 1, restrict_to_useful: bool = True) -> Tuple[int, int]:
        """
        Находит диапазон бинов, покрывающий заданный частотный диапазон

        Параметры:
        ----------
        restrict_to_useful : bool
            Если True, ограничивает диапазон полезной полосой канала

        Returns:
        --------
        Tuple[int, int]
            (start_bin, end_bin) - индексы бинов в зоне Найквиста
        """
        freqs = self.get_nyquist_frequencies(band, kf)
        info = self.band_table[band]

        if restrict_to_useful:
            # Ограничиваем запрос полезной полосой канала
            f_min = max(freq_min, info.freq_min)
            f_max = min(freq_max, info.freq_max)
        else:
            f_min = freq_min
            f_max = freq_max

        if f_min >= f_max:
            return None

        # Находим индексы
        start = np.searchsorted(freqs, f_min, side='left')
        end = np.searchsorted(freqs, f_max, side='right') - 1

        # Проверяем границы
        start = max(0, min(start, len(freqs)-1))
        end = max(0, min(end, len(freqs)-1))

        return start, end

    def print_channel_info(self, band: int, kf: int = 1):
        """Выводит информацию о частотной сетке канала"""
        info = self.band_table[band]
        nyq_freqs = self.get_nyquist_frequencies(band, kf)
        useful_freqs = self.get_useful_frequencies(band, kf)
        step = self.get_frequency_step(band, kf)

        print(f"\n{'='*60}")
        print(f"КАНАЛ {band}: {info.name}")
        print(f"{'='*60}")
        print(f"  Зона Найквиста: {info.nyquist_min:.0f} - {info.nyquist_max:.0f} МГц")
        print(f"  Полезная полоса: {info.freq_min:.0f} - {info.freq_max:.0f} МГц")
        print(f"  Защитные интервалы: слева {info.freq_min-info.nyquist_min:.0f} МГц, "
              f"справа {info.nyquist_max-info.freq_max:.0f} МГц")
        print(f"  Инверсия: {info.inverted}")
        print(f"  n_aver = {self.n_aver}")
        print(f"  kf = {kf}")
        print(f"\n  Частотная сетка:")
        print(f"    Шаг: {step:.6f} МГц")
        print(f"    Всего бинов в зоне Найквиста: {len(nyq_freqs)}")
        print(f"    Бинов в полезной полосе: {len(useful_freqs)}")
        print(f"    Первый бин (0): {nyq_freqs[0]:.2f} МГц")
        print(f"    Последний бин ({len(nyq_freqs)-1}): {nyq_freqs[-1]:.2f} МГц")
        print(f"    Первый бин полезной: {useful_freqs[0]:.2f} МГц")
        print(f"    Последний бин полезной: {useful_freqs[-1]:.2f} МГц")
