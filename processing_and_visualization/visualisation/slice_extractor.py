""""
slice_extractor.py - извлечение сканов и спектров из данных
"""
import numpy as np
import xarray as xr
from typing import Optional, Tuple, List, Dict, Union

# Импортируем наши модули
from frequency_calculator import FrequencyCalculator, BAND_TABLE
from region_selector import RegionSelector, FreqRange, TimeRange


class SliceExtractor:
    """
    Извлечение сканов и спектров с правильным учётом:
    - Зоны Найквиста для частотной шкалы
    - Полезной полосы канала
    - Защитных интервалов
    - Чередования поляризаций
    """

    def __init__(self, dataset: xr.Dataset, band_table: dict = BAND_TABLE):
        """
        Параметры:
        ----------
        dataset : xr.Dataset
            Загруженный датасет
        band_table : dict
            Таблица параметров каналов (по умолчанию BAND_TABLE)
        """
        self.ds = dataset
        self.band_table = band_table
        self.freq_calc = FrequencyCalculator(dataset, band_table)
        self.region_sel = RegionSelector(dataset, band_table)

    def get_spectrum(self, time_sec: float, band: int,
                     polarization: str = 'left',
                     use_useful_band: bool = True,
                     kf: int = 1) -> Dict:
        """
        Извлекает спектр для указанного времени

        Параметры:
        ----------
        time_sec : float
            Время в секундах
        band : int
            Номер канала (0-7)
        polarization : str
            'left' или 'right'
        use_useful_band : bool
            если True - возвращает только полезную полосу,
            если False - всю зону Найквиста
        kf : int
            Коэффициент уменьшения разрешения по частоте (степень двойки)

        Returns:
        --------
        Dict
            Словарь с данными спектра
        """
        # Находим время
        time_idx = np.argmin(np.abs(self.ds.time.values - time_sec))
        actual_time = self.ds.time.values[time_idx]

        # Получаем данные
        pol_idx = 0 if polarization == 'left' else 1
        power = self.ds.power.isel(
            band=band,
            polarization=pol_idx,
            time=time_idx
        ).values

        # Если нужно усреднение по частоте
        if kf > 1:
            # Проверяем, что количество бинов кратно kf
            n_bins = len(power)
            n_groups = n_bins // kf

            # Усредняем
            power_avg = np.zeros(n_groups)
            for i in range(n_groups):
                power_avg[i] = np.nanmean(power[i*kf:(i+1)*kf])
            power = power_avg

        # Частотная шкала (уже с учётом kf)
        if use_useful_band:
            freqs = self.freq_calc.get_useful_frequencies(band, kf)
            mask = self.freq_calc.get_useful_mask(band, kf)
            power = power[mask]  # теперь размерности совпадают
        else:
            freqs = self.freq_calc.get_nyquist_frequencies(band, kf)

        # ДИАГНОСТИКА
        print(f"      get_spectrum: band={band}, pol={polarization}, time={time_sec:.1f}")
        print(f"         power shape: {power.shape}, min={np.nanmin(power):.2e}, max={np.nanmax(power):.2e}")

        # Статистика
        n_nan = np.isnan(power).sum()

        return {
            'frequencies': freqs,
            'power': power,
            'time': actual_time,
            'time_idx': time_idx,
            'band': band,
            'band_name': self.band_table[band].name,
            'polarization': polarization,
            'useful_band': use_useful_band,
            'kf': kf,
            'n_bins': len(power),
            'n_nan': n_nan,
            'n_valid': len(power) - n_nan,
            'power_min': float(np.nanmin(power)) if n_nan < len(power) else None,
            'power_max': float(np.nanmax(power)) if n_nan < len(power) else None,
            'power_mean': float(np.nanmean(power)) if n_nan < len(power) else None
        }

    def get_scan(self, frequency_mhz: float, band: int,
                 polarization: str = 'left',
                 time_range: Optional[Tuple[float, float]] = None,
                 kt: int = 1) -> Dict:
        """
        Извлекает скан по времени для фиксированной частоты

        Параметры:
        ----------
        frequency_mhz : float
            Частота в МГц
        band : int
            Номер канала (0-7)
        polarization : str
            'left' или 'right'
        time_range : tuple, optional
            (t_min, t_max) - диапазон времени в секундах
        kt : int
            Коэффициент уменьшения разрешения по времени (степень двойки)

        Returns:
        --------
        Dict
            Словарь с данными скана
        """
        # Находим ближайший бин в зоне Найквиста
        freqs = self.freq_calc.get_nyquist_frequencies(band, kf=1)
        bin_idx = np.argmin(np.abs(freqs - frequency_mhz))
        actual_freq = freqs[bin_idx]

        # Получаем временной ряд
        pol_idx = 0 if polarization == 'left' else 1
        scan = self.ds.power.isel(
            band=band,
            polarization=pol_idx,
            bin=bin_idx
        ).values

        time_array = self.ds.time.values

        # Если нужно усреднение по времени
        if kt > 1:
            n_times = len(scan)
            n_groups = n_times // kt

            # Усредняем
            scan_avg = np.zeros(n_groups)
            time_avg = np.zeros(n_groups)
            for i in range(n_groups):
                scan_avg[i] = np.nanmean(scan[i*kt:(i+1)*kt])
                time_avg[i] = np.nanmean(time_array[i*kt:(i+1)*kt])

            scan = scan_avg
            time_array = time_avg

        # Обрезаем по времени если нужно
        if time_range:
            t_min, t_max = time_range
            mask = (time_array >= t_min) & (time_array <= t_max)
            scan = scan[mask]
            time_array = time_array[mask]

        # Проверяем, попадает ли частота в полезную полосу
        band_info = self.band_table[band]
        in_useful = (band_info.freq_min <= actual_freq <= band_info.freq_max)

        # Статистика
        n_nan = np.isnan(scan).sum()

        return {
            'time': time_array,
            'power': scan,
            'frequency': actual_freq,
            'frequency_error': abs(actual_freq - frequency_mhz),
            'bin': bin_idx,
            'band': band,
            'band_name': band_info.name,
            'polarization': polarization,
            'in_useful_band': in_useful,
            'kt': kt,
            'n_points': len(scan),
            'n_nan': n_nan,
            'n_valid': len(scan) - n_nan,
            'power_min': float(np.nanmin(scan)) if n_nan < len(scan) else None,
            'power_max': float(np.nanmax(scan)) if n_nan < len(scan) else None,
            'power_mean': float(np.nanmean(scan)) if n_nan < len(scan) else None
        }

    def get_spectrum_multi_band(self, time_sec: float,
                                freq_range: FreqRange,
                                polarization: str = 'left',
                                kf: int = 1) -> Dict:
        """
        Извлекает спектр из нескольких каналов для заданного частотного диапазона

        Параметры:
        ----------
        time_sec : float
            Время в секундах
        freq_range : FreqRange
            Диапазон частот
        polarization : str
            'left' или 'right'
        kf : int
            Коэффициент уменьшения разрешения по частоте

        Returns:
        --------
        Dict
            Словарь с объединённым спектром
        """
        # Находим каналы, покрывающие диапазон
        bands = self.region_sel.find_bands_for_freq_range(freq_range)

        if not bands:
            print(f"❌ Нет каналов в диапазоне {freq_range}")
            return None

        print(f"Используются каналы: {bands}")

        # Собираем спектры из всех каналов
        all_freqs = []
        all_power = []
        all_bands = []

        for band in bands:
            # Получаем спектр для канала
            spectrum = self.get_spectrum(
                time_sec=time_sec,
                band=band,
                polarization=polarization,
                use_useful_band=True,  # всегда берём полезную полосу
                kf=kf
            )

            # Оставляем только частоты в запрошенном диапазоне
            mask = (spectrum['frequencies'] >= freq_range.min_mhz) & \
                   (spectrum['frequencies'] <= freq_range.max_mhz)

            if np.any(mask):
                all_freqs.extend(spectrum['frequencies'][mask])
                all_power.extend(spectrum['power'][mask])
                all_bands.extend([band] * np.sum(mask))

        if not all_freqs:
            print(f"❌ Нет данных в диапазоне {freq_range}")
            return None

        # Сортируем по частоте
        sort_idx = np.argsort(all_freqs)

        return {
            'frequencies': np.array(all_freqs)[sort_idx],
            'power': np.array(all_power)[sort_idx],
            'bands': np.array(all_bands)[sort_idx],
            'time': time_sec,
            'polarization': polarization,
            'freq_range': freq_range,
            'kf': kf,
            'n_points': len(sort_idx)
        }

    def print_spectrum_info(self, spectrum_dict: Dict):
        """Выводит информацию о спектре"""
        print(f"\n{'='*50}")
        print(f"СПЕКТР: канал {spectrum_dict['band']} - {spectrum_dict['band_name']}")
        print(f"{'='*50}")
        print(f"  Время: {spectrum_dict['time']:.3f} сек")
        print(f"  Поляризация: {spectrum_dict['polarization']}")
        print(f"  Режим: {'полезная полоса' if spectrum_dict['useful_band'] else 'зона Найквиста'}")
        print(f"  kf = {spectrum_dict['kf']}")
        print(f"  Всего бинов: {spectrum_dict['n_bins']}")
        print(f"  Валидных бинов: {spectrum_dict['n_valid']} ({100*spectrum_dict['n_valid']/spectrum_dict['n_bins']:.1f}%)")

        if spectrum_dict['power_min'] is not None:
            print(f"\n  Статистика мощности:")
            print(f"    мин: {spectrum_dict['power_min']:.2e}")
            print(f"    макс: {spectrum_dict['power_max']:.2e}")
            print(f"    среднее: {spectrum_dict['power_mean']:.2e}")

        # Диапазон частот
        freqs = spectrum_dict['frequencies']
        print(f"\n  Частотный диапазон: {freqs[0]:.1f} - {freqs[-1]:.1f} МГц")
        print(f"  Шаг: {freqs[1] - freqs[0]:.6f} МГц")

    def print_scan_info(self, scan_dict: Dict):
        """Выводит информацию о скане"""
        print(f"\n{'='*50}")
        print(f"СКАН: канал {scan_dict['band']} - {scan_dict['band_name']}")
        print(f"{'='*50}")
        print(f"  Частота: {scan_dict['frequency']:.2f} МГц")
        print(f"  Ошибка по частоте: {scan_dict['frequency_error']:.3f} МГц")
        print(f"  Бин: {scan_dict['bin']}")
        print(f"  Поляризация: {scan_dict['polarization']}")
        print(f"  В полезной полосе: {scan_dict['in_useful_band']}")
        print(f"  kt = {scan_dict['kt']}")
        print(f"\n  Временных точек: {scan_dict['n_points']}")
        print(f"  Валидных точек: {scan_dict['n_valid']} ({100*scan_dict['n_valid']/scan_dict['n_points']:.1f}%)")

        if scan_dict['power_min'] is not None:
            print(f"\n  Статистика мощности:")
            print(f"    мин: {scan_dict['power_min']:.2e}")
            print(f"    макс: {scan_dict['power_max']:.2e}")
            print(f"    среднее: {scan_dict['power_mean']:.2e}")

        # Временной диапазон
        times = scan_dict['time']
        print(f"\n  Временной диапазон: {times[0]:.3f} - {times[-1]:.3f} сек")
        print(f"  Длительность: {times[-1] - times[0]:.2f} сек")


# ============================================================================
# ТЕСТИРОВАНИЕ
# ============================================================================

if __name__ == "__main__":
    from data_loader import DataLoader
    from pathlib import Path
    measure_kind = 'test'
    primary_file = '2026-02-27_03'
    date = primary_file[:10].replace("-", "_", 2)

    # Загружаем данные
    data_path = Path(f"G:/Fast_acquisition_3_18/2026/Converted_data_3_18/{date}{measure_kind}_conv/{primary_file}.nc")
    loader = DataLoader(memory_limit_gb=12)
    ds = loader.load(data_path)



    # Создаём экстрактор
    extractor = SliceExtractor(ds)

    # Тест 1: Спектр для t=10 сек, правая поляризация
    print("\n" + "="*60)
    print("ТЕСТ 1: Спектр канала 6, t=10 сек, правая поляризация")
    print("="*60)

    spectrum = extractor.get_spectrum(
        time_sec=10.0,
        band=6,
        polarization='right',
        use_useful_band=True
    )
    extractor.print_spectrum_info(spectrum)

    # Тест 2: Скан для частоты 14500 МГц
    print("\n" + "="*60)
    print("ТЕСТ 2: Скан канала 6, частота 14500 МГц, правая поляризация")
    print("="*60)

    scan = extractor.get_scan(
        frequency_mhz=14500,
        band=6,
        polarization='right',
        time_range=(0, 100)  # первые 100 секунд
    )
    extractor.print_scan_info(scan)

    # Тест 3: Многоканальный спектр
    print("\n" + "="*60)
    print("ТЕСТ 3: Многоканальный спектр 14000-15000 МГц")
    print("="*60)

    multi_spec = extractor.get_spectrum_multi_band(
        time_sec=10.0,
        freq_range=FreqRange(14000, 15000),
        polarization='right',
        kf=1
    )

    if multi_spec:
        print(f"\nПолучено точек: {multi_spec['n_points']}")
        print(f"Использованы каналы: {np.unique(multi_spec['bands'])}")
        print(f"Диапазон частот: {multi_spec['frequencies'][0]:.1f} - {multi_spec['frequencies'][-1]:.1f} МГц")

