"""
resolution_reducer.py - уменьшение разрешения данных
"""
import numpy as np
import xarray as xr
from typing import Optional, Tuple, List, Dict, Union
from dataclasses import dataclass


class ResolutionReducer:
    """
    Уменьшение разрешения данных по времени (kt) и частоте (kf)
    с симметричным усреднением
    """

    def __init__(self, dataset: xr.Dataset):
        """
        Параметры:
        ----------
        dataset : xr.Dataset
            Исходный датасет
        """
        self.ds = dataset
        self._validate_powers_of_two()

    def _validate_powers_of_two(self, kt: int = 1, kf: int = 1):
        """Проверяет, что kt и kf - степени двойки"""
        for name, val in [('kt', kt), ('kf', kf)]:
            if val & (val - 1) != 0:
                raise ValueError(f"{name} должно быть степенью двойки, получено {val}")

    def reduce_time(self, kt: int, time_indices: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Создает индексы для усреднения по времени

        Параметры:
        ----------
        kt : int
            Коэффициент усреднения (степень двойки)
        time_indices : Tuple[int, int], optional
            (start_idx, end_idx) - диапазон времени для обработки

        Returns:
        --------
        np.ndarray
            Массив с номерами групп для усреднения
        """
        if time_indices:
            start, end = time_indices
            n_times = end - start
        else:
            n_times = self.ds.dims['time']
            start = 0

        # Создаем группы для усреднения
        n_groups = n_times // kt
        groups = np.repeat(np.arange(n_groups), kt)

        # Добавляем остаток если нужно
        remainder = n_times - n_groups * kt
        if remainder > 0:
            groups = np.append(groups, [n_groups] * remainder)

        # Сдвигаем на start если нужно
        if start > 0:
            # Это для случая, когда мы работаем с подмножеством
            full_groups = np.full(self.ds.dims['time'], -1)
            full_groups[start:start + len(groups)] = groups
            return full_groups
        else:
            return groups

    def reduce_frequency(self, kf: int, band: int,
                         bin_range: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Создает индексы для усреднения по частоте для конкретного канала

        Параметры:
        ----------
        kf : int
            Коэффициент усреднения (степень двойки)
        band : int
            Номер канала
        bin_range : Tuple[int, int], optional
            (start_bin, end_bin) - диапазон бинов для обработки

        Returns:
        --------
        np.ndarray
            Массив с номерами групп для усреднения
        """
        if bin_range:
            start, end = bin_range
            n_bins = end - start
        else:
            n_bins = self.ds.dims['bin']
            start = 0

        # Создаем группы для усреднения
        n_groups = n_bins // kf
        groups = np.repeat(np.arange(n_groups), kf)

        # Добавляем остаток если нужно
        remainder = n_bins - n_groups * kf
        if remainder > 0:
            groups = np.append(groups, [n_groups] * remainder)

        # Сдвигаем на start если нужно
        if start > 0:
            full_groups = np.full(self.ds.dims['bin'], -1)
            full_groups[start:start + len(groups)] = groups
            return full_groups
        else:
            return groups

    def get_averaged_slice_time(self, target_idx: int, kt: int,
                                time_indices: Optional[Tuple[int, int]] = None) -> slice:
        """
        Возвращает срез для усреднения по времени вокруг целевого индекса

        Симметричное усреднение: [target - kt//2 : target + kt//2 + (kt % 2)]
        """
        if time_indices:
            start_global, end_global = time_indices
            # Конвертируем глобальный индекс в локальный
            target_local = target_idx - start_global
        else:
            start_global = 0
            target_local = target_idx

        half = kt // 2
        local_start = target_local - half
        local_end = target_local + half + (kt % 2)

        # Проверяем границы
        if time_indices:
            max_local = end_global - start_global
        else:
            max_local = self.ds.dims['time']

        if local_start < 0 or local_end > max_local:
            print(f"⚠️  Выход за границы времени: [{local_start}:{local_end}]")
            local_start = max(0, local_start)
            local_end = min(max_local, local_end)

        # Конвертируем обратно в глобальные индексы
        global_start = local_start + start_global
        global_end = local_end + start_global

        return slice(global_start, global_end)

    def get_averaged_slice_freq(self, target_bin: int, kf: int,
                                bin_range: Optional[Tuple[int, int]] = None) -> slice:
        """
        Возвращает срез для усреднения по частоте вокруг целевого бина
        """
        if bin_range:
            start_global, end_global = bin_range
            target_local = target_bin - start_global
        else:
            start_global = 0
            target_local = target_bin

        half = kf // 2
        local_start = target_local - half
        local_end = target_local + half + (kf % 2)

        # Проверяем границы
        if bin_range:
            max_local = end_global - start_global
        else:
            max_local = self.ds.dims['bin']

        if local_start < 0 or local_end > max_local:
            print(f"⚠️  Выход за границы бинов: [{local_start}:{local_end}]")
            local_start = max(0, local_start)
            local_end = min(max_local, local_end)

        global_start = local_start + start_global
        global_end = local_end + start_global

        return slice(global_start, global_end)

    def apply_time_averaging(self, data: xr.DataArray, kt: int) -> xr.DataArray:
        """
        Применяет усреднение по времени ко всему массиву

        Используется для подготовки colour map
        """
        n_times = len(data.time)
        n_groups = n_times // kt

        # Создаем координату для усредненного времени
        time_groups = np.arange(n_groups)
        time_new = np.array([data.time.values[i * kt:(i + 1) * kt].mean()
                             for i in time_groups])

        # Группируем и усредняем
        result = []
        for i in time_groups:
            averaged = data.isel(time=slice(i * kt, (i + 1) * kt)).mean(dim='time')
            result.append(averaged)

        # Объединяем результаты
        if result:
            result = xr.concat(result, dim='time')
            result = result.assign_coords(time=time_new)

        return result

    def apply_freq_averaging(self, data: xr.DataArray, kf: int) -> xr.DataArray:
        """
        Применяет усреднение по частоте ко всему массиву
        """
        n_bins = len(data.bin)
        n_groups = n_bins // kf

        # Создаем координату для усредненной частоты
        bin_groups = np.arange(n_groups)

        # Группируем и усредняем
        result = []
        for i in bin_groups:
            averaged = data.isel(bin=slice(i * kf, (i + 1) * kf)).mean(dim='bin')
            result.append(averaged)

        if result:
            result = xr.concat(result, dim='bin')
            # Частотная координата будет обновлена позже в FrequencyCalculator

        return result


# ============================================================================
# ТЕСТИРОВАНИЕ
# ============================================================================

if __name__ == "__main__":
    from data_loader import DataLoader
    from region_selector import RegionSelector, FreqRange, TimeRange

    # Загружаем данные
    data_path = "G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc"
    loader = DataLoader(memory_limit_gb=12)
    ds = loader.load(data_path)

    # Создаем селектор и редуктор
    selector = RegionSelector(ds)
    reducer = ResolutionReducer(ds)

    # Тест 1: Усреднение по времени для конкретного момента
    print("\n" + "=" * 60)
    print("ТЕСТ 1: Усреднение по времени (kt=16)")
    print("=" * 60)

    target_time = 125.5  # секунд
    time_idx = np.argmin(np.abs(ds.time.values - target_time))

    time_slice = reducer.get_averaged_slice_time(time_idx, kt=16)
    print(f"Целевое время: {target_time} сек (индекс {time_idx})")
    print(f"Окно усреднения: индексы [{time_slice.start}:{time_slice.stop}]")
    print(f"  время: {ds.time.values[time_slice.start]:.3f} - {ds.time.values[time_slice.stop - 1]:.3f} сек")
    print(f"  ширина: {time_slice.stop - time_slice.start} отсчетов")

    # Тест 2: Усреднение по частоте для канала 6
    print("\n" + "=" * 60)
    print("ТЕСТ 2: Усреднение по частоте (kf=4)")
    print("=" * 60)

    band = 6
    target_freq = 14500  # МГц

    # Получаем частоты канала
    # (здесь пока заглушка, позже будет FrequencyCalculator)
    f_min = ds.freq_min.sel(band=band).item()
    f_max = ds.freq_max.sel(band=band).item()
    freqs = np.linspace(f_min, f_max, ds.dims['bin'])

    bin_idx = np.argmin(np.abs(freqs - target_freq))

    freq_slice = reducer.get_averaged_slice_freq(bin_idx, kf=4)
    print(f"Целевая частота: {target_freq} МГц (бин {bin_idx})")
    print(f"Окно усреднения: бины [{freq_slice.start}:{freq_slice.stop}]")
    print(f"  частота: {freqs[freq_slice.start]:.1f} - {freqs[freq_slice.stop - 1]:.1f} МГц")
    print(f"  ширина: {freq_slice.stop - freq_slice.start} бинов")

    # Тест 3: Применение ко всему каналу
    print("\n" + "=" * 60)
    print("ТЕСТ 3: Усреднение всего канала 6 по времени (kt=16)")
    print("=" * 60)

    data_band6 = ds.power.sel(band=6, polarization='left')
    print(f"Исходная форма: {data_band6.shape}")

    averaged = reducer.apply_time_averaging(data_band6, kt=16)
    print(f"После усреднения: {averaged.shape}")
    print(f"  временных отсчетов: {len(data_band6.time)} -> {len(averaged.time)}")
    print(f"  шаг по времени: {ds.time.values[1] - ds.time.values[0]:.6f} сек -> "
          f"{averaged.time.values[1] - averaged.time.values[0]:.6f} сек")