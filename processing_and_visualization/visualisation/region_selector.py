"""
region_selector.py - выбор региона данных по частоте и времени
Использует BandInfo из пакета парсинга
"""
import numpy as np
import xarray as xr
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Union
from pathlib import Path

# Импортируем BandInfo из frequency_calculator
from frequency_calculator import BandInfo, BAND_TABLE, FrequencyCalculator


@dataclass
class FreqRange:
    """Диапазон частот в МГц"""
    min_mhz: float
    max_mhz: float

    def __post_init__(self):
        if self.min_mhz >= self.max_mhz:
            raise ValueError(f"min_mhz ({self.min_mhz}) должно быть меньше max_mhz ({self.max_mhz})")

    def __str__(self):
        return f"{self.min_mhz:.1f}-{self.max_mhz:.1f} МГц"


@dataclass
class TimeRange:
    """Диапазон времени в секундах"""
    min_sec: float
    max_sec: float

    def __post_init__(self):
        if self.min_sec >= self.max_sec:
            raise ValueError(f"min_sec ({self.min_sec}) должно быть меньше max_sec ({self.max_sec})")

    def __str__(self):
        return f"{self.min_sec:.1f}-{self.max_sec:.1f} с"


class RegionSelector:
    """
    Выбор региона данных по частоте и времени
    Работает с координатами, не загружая данные
    Учитывает зону Найквиста и полезную полосу каналов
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
        self.freq_calc = FrequencyCalculator(dataset, band_table)
        self._prepare_band_info()

    def _prepare_band_info(self):
        """Подготавливает информацию о каналах для быстрого поиска"""
        self.band_info = []
        for band in self.ds.band.values:
            info = self.band_table[band]
            self.band_info.append({
                'band': band,
                'name': info.name,
                'freq_min': info.freq_min,
                'freq_max': info.freq_max,
                'nyquist_min': info.nyquist_min,
                'nyquist_max': info.nyquist_max,
                'fs': info.fs,
                'inverted': info.inverted
            })

    def find_bands_for_freq_range(self, freq_range: FreqRange) -> List[int]:
        """
        Находит каналы, чья ПОЛЕЗНАЯ полоса пересекается с заданным диапазоном

        Returns:
        --------
        List[int]
            Список номеров каналов
        """
        bands_needed = []
        for info in self.band_info:
            # Проверяем пересечение с полезной полосой
            if (info['freq_min'] <= freq_range.max_mhz and
                info['freq_max'] >= freq_range.min_mhz):
                bands_needed.append(info['band'])

        if not bands_needed:
            print(f"⚠️  Ни один канал не покрывает диапазон {freq_range}")
            print(f"   Доступные каналы:")
            for info in self.band_info:
                print(f"     Канал {info['band']}: {info['freq_min']:.0f}-{info['freq_max']:.0f} МГц")

        return bands_needed

    def get_time_indices(self, time_range: TimeRange) -> Tuple[int, int]:
        """
        Возвращает индексы начала и конца временного диапазона

        Returns:
        --------
        Tuple[int, int]
            (start_idx, end_idx) - индексы в шкале времени
        """
        time_array = self.ds.time.values

        # Находим ближайшие индексы
        start_idx = np.argmin(np.abs(time_array - time_range.min_sec))
        end_idx = np.argmin(np.abs(time_array - time_range.max_sec))

        # Убеждаемся, что start <= end
        if start_idx > end_idx:
            start_idx, end_idx = end_idx, start_idx

        return start_idx, end_idx

    def get_bin_indices(self, band: int, freq_range: FreqRange,
                       kf: int = 1, restrict_to_useful: bool = True) -> Tuple[int, int]:
        """
        Возвращает индексы бинов в зоне Найквиста,
        соответствующие запрошенному частотному диапазону

        Параметры:
        ----------
        band : int
            Номер канала
        freq_range : FreqRange
            Запрошенный частотный диапазон
        kf : int
            Коэффициент уменьшения разрешения
        restrict_to_useful : bool
            Если True, ограничивает диапазон полезной полосой канала

        Returns:
        --------
        Tuple[int, int]
            (start_bin, end_bin) - индексы бинов или None если нет пересечения
        """
        info = self.band_table[band]

        # Определяем реальный диапазон с учётом полезной полосы
        if restrict_to_useful:
            f_min = max(freq_range.min_mhz, info.freq_min)
            f_max = min(freq_range.max_mhz, info.freq_max)
        else:
            f_min = freq_range.min_mhz
            f_max = freq_range.max_mhz
            # Ограничиваем зоной Найквиста
            f_min = max(f_min, info.nyquist_min)
            f_max = min(f_max, info.nyquist_max)

        if f_min >= f_max:
            return None  # нет пересечения

        # Получаем частотную сетку
        freqs = self.freq_calc.get_nyquist_frequencies(band, kf)

        # Находим индексы
        start_bin = np.searchsorted(freqs, f_min, side='left')
        end_bin = np.searchsorted(freqs, f_max, side='right') - 1

        # Проверяем границы
        start_bin = max(0, min(start_bin, len(freqs)-1))
        end_bin = max(0, min(end_bin, len(freqs)-1))

        return start_bin, end_bin

    def select_region(self,
                      freq_range: Optional[FreqRange] = None,
                      time_range: Optional[TimeRange] = None,
                      bands: Optional[List[int]] = None,
                      polarization: Optional[str] = None,
                      kf: int = 1) -> Dict:
        """
        Выбирает регион интереса и возвращает информацию для загрузки

        Returns:
        --------
        Dict
            Словарь с информацией о выбранном регионе:
            - bands: список каналов
            - time_slice: slice для времени
            - bin_slices: словарь {band: (start_bin, end_bin)}
            - polarization: индекс поляризации или None для всех
            - useful_masks: словарь {band: маска полезных бинов}
        """
        result = {
            'bands': [],
            'time_slice': None,
            'bin_slices': {},
            'useful_masks': {},
            'polarization': None,
            'freq_range': freq_range,
            'time_range': time_range,
            'kf': kf
        }

        # Выбор каналов
        if bands is not None:
            result['bands'] = bands
        elif freq_range is not None:
            result['bands'] = self.find_bands_for_freq_range(freq_range)
        else:
            result['bands'] = list(self.ds.band.values)

        # Выбор времени
        if time_range is not None:
            start_idx, end_idx = self.get_time_indices(time_range)
            result['time_slice'] = slice(start_idx, end_idx + 1)
        else:
            result['time_slice'] = slice(0, self.ds.dims['time'])

        # Выбор бинов для каждого канала
        if freq_range is not None:
            for band in result['bands']:
                bin_indices = self.get_bin_indices(band, freq_range, kf)
                if bin_indices is not None:
                    result['bin_slices'][band] = bin_indices

                # Также сохраняем маску полезных бинов
                useful_mask = self.freq_calc.get_useful_mask(band, kf)
                result['useful_masks'][band] = useful_mask

        # Выбор поляризации
        if polarization is not None:
            if polarization in self.ds.polarization.values:
                result['polarization'] = list(self.ds.polarization.values).index(polarization)
            else:
                print(f"⚠️  Поляризация {polarization} не найдена. Доступны: {list(self.ds.polarization.values)}")

        return result

    def estimate_memory(self, region_info: Dict) -> float:
        """
        Оценивает объем памяти для выбранного региона (в ГБ)
        """
        n_bands = len(region_info['bands'])
        n_pol = 2 if region_info['polarization'] is None else 1
        n_time = region_info['time_slice'].stop - region_info['time_slice'].start

        # Оцениваем среднее количество бинов
        if region_info['bin_slices']:
            avg_bins = np.mean([end-start for start, end in region_info['bin_slices'].values()])
        else:
            avg_bins = self.ds.dims['bin']

        # float32 = 4 байта
        memory_bytes = n_bands * n_pol * n_time * avg_bins * 4
        memory_gb = memory_bytes / 1024**3

        return memory_gb

    def print_region_info(self, region_info: Dict):
        """Выводит информацию о выбранном регионе"""
        print("\n" + "="*60)
        print("ИНФОРМАЦИЯ О ВЫБРАННОМ РЕГИОНЕ")
        print("="*60)

        if region_info['freq_range']:
            print(f"Частотный диапазон: {region_info['freq_range']}")
        else:
            print("Частотный диапазон: все")

        if region_info['time_range']:
            print(f"Временной диапазон: {region_info['time_range']}")
        else:
            print("Временной диапазон: все")

        print(f"Коэффициент kf: {region_info['kf']}")
        print(f"\nКаналы: {region_info['bands']}")

        if region_info['polarization'] is not None:
            pol = self.ds.polarization.values[region_info['polarization']]
            print(f"Поляризация: {pol}")
        else:
            print("Поляризации: обе")

        print(f"\nВременной срез: [{region_info['time_slice'].start}:{region_info['time_slice'].stop}]")
        print(f"  {region_info['time_slice'].stop - region_info['time_slice'].start} отсчетов")

        if region_info['bin_slices']:
            print("\nЧастотные срезы по каналам:")
            for band, (start, end) in region_info['bin_slices'].items():
                info = self.band_table[band]
                useful = region_info['useful_masks'][band]
                n_useful = np.sum(useful[start:end+1])
                print(f"  Канал {band} ({info.name}): бины [{start}:{end}] ({end-start+1} бинов, "
                      f"из них {n_useful} в полезной полосе)")

        memory_gb = self.estimate_memory(region_info)
        print(f"\nОценка памяти: {memory_gb:.3f} ГБ")

        if memory_gb > 10:
            print("⚠️  Большой объем данных! Рекомендуется:")
            print("   - Уменьшить временной диапазон")
            print("   - Увеличить kf")
            print("   - Выбрать одну поляризацию")
            