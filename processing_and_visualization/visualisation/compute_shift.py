"""
compute_shift.py - вычисление и применение временного сдвига между low и high диапазонами
"""
import numpy as np
from pathlib import Path
import sys
import xarray as xr
from datetime import datetime
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from visualisation.data_loader import DataLoader
from visualisation.slice_extractor import SliceExtractor
from visualisation.frequency_calculator import BAND_TABLE


class ShiftCalculator:
    """Вычисление и применение временного сдвига между рупорами"""

    FREQ_PAIRS = [
        (8600, 9000),
        (8700, 9100),
        (8750, 9150),
    ]

    def __init__(self):
        pass

    # ========== СУЩЕСТВУЮЩИЕ МЕТОДЫ ==========
    # (get_scan_at_frequency, compute_shift, print_summary,
    #  save_shift_to_file, has_shift_in_metadata,
    #  get_shift_from_netcdf, save_shift_to_netcdf)

    # ========== НОВЫЕ МЕТОДЫ ==========

    def ensure_shift_in_metadata(self, filepath: Path, polarization: str = 'left') -> dict:
        """
        Проверяет наличие сдвига в метаданных.
        Если нет — вычисляет, используя временную загрузку данных.
        НЕ требует предварительной загрузки датасета.
        """
        # Проверяем, есть ли уже сдвиг в метаданных (быстро, без загрузки данных)
        if self.has_shift_in_metadata(filepath, polarization):
            return self.get_shift_from_netcdf(filepath)

        # Нет сдвига — вычисляем (временно загружаем данные)
        print("\n📡 Вычисление временного сдвига между рупорами...")
        result = self.compute_shift(filepath, polarization)

        if result:
            # Сохраняем в метаданные (файл закрыт после compute_shift)
            self.save_shift_to_netcdf(filepath, result)
            return result

        return None

    def apply_shift_to_dataset(self, ds: xr.Dataset, shift_samples: int) -> xr.Dataset:
        """
        Применяет временной сдвиг к low диапазону (каналы 1,2,3)
        """
        if shift_samples == 0:
            return ds

        print(f"   Применение сдвига: {shift_samples} отсч. для low диапазона")

        ds_shifted = ds.copy()
        low_bands = [1, 2, 3]
        n_pol = ds.dims['polarization']

        power = ds.power.values

        for band in low_bands:
            if band not in ds.band.values:
                continue
            band_idx = list(ds.band.values).index(band)

            for pol in range(n_pol):
                if shift_samples > 0:
                    shifted = np.roll(power[band_idx, pol, :, :], shift_samples, axis=0)
                    shifted[:shift_samples, :] = 0
                else:
                    shifted = np.roll(power[band_idx, pol, :, :], shift_samples, axis=0)
                    shifted[shift_samples:, :] = 0

                ds_shifted.power.values[band_idx, pol, :, :] = shifted

        ds_shifted.attrs['shift_applied'] = True
        ds_shifted.attrs['shift_samples'] = shift_samples

        return ds_shifted

    def process_shifts(self, ds: xr.Dataset, filepath: Path) -> xr.Dataset:
        """
        Полностью обрабатывает сдвиги для датасета:
        1. Проверяет/вычисляет сдвиг в метаданных
        2. Применяет сдвиг к данным (если есть)
        """
        polarization = ds.attrs.get('calibration_polarization', 'left')

        shift_info = self.ensure_shift_in_metadata(filepath, polarization)

        if shift_info and shift_info['shift_samples'] != 0:
            print(f"📡 Применение сдвига low диапазона: {shift_info['shift_samples']} отсч.")
            ds = self.apply_shift_to_dataset(ds, shift_info['shift_samples'])
        else:
            print("📡 Сдвиг не требуется или не определён")

        return ds

    def get_scan_at_frequency(self, ds, freq_mhz: int, polarization: str = 'left') -> tuple:
        """
        Получает скан для заданной частоты из сырых данных
        Без усреднения по времени, с усреднением по частоте
        """
        # Определяем канал
        band = None
        for b in range(1, 8):
            info = BAND_TABLE[b]
            if info.freq_min <= freq_mhz <= info.freq_max:
                band = b
                break

        if band is None:
            raise ValueError(f"Частота {freq_mhz} МГц не попадает ни в один канал")

        # Создаём экстрактор
        extractor = SliceExtractor(ds)

        # Получаем скан (kt=1 - без усреднения по времени)
        scan = extractor.get_scan(
            frequency_mhz=freq_mhz,
            band=band,
            polarization=polarization,
            kt=1
        )

        return scan['power'], scan['time']

    def compute_shift(self, filepath: Path, polarization: str = 'left') -> dict:
        """
        Вычисляет сдвиг между low и high диапазонами
        """
        print(f"\nФайл: {filepath.name}")
        print(f"Поляризация: {polarization}")

        # Загружаем сырые данные (без калибровки)
        loader = DataLoader(memory_limit_gb=12)
        ds = loader.load(filepath)

        # Получаем сканы для всех частот
        print("\nИзвлечение сканов:")
        print("-" * 60)

        scans = {}

        for freq in [8600, 8700, 8750, 9000, 9100, 9150]:
            try:
                power, time = self.get_scan_at_frequency(ds, freq, polarization)
                scans[freq] = {'power': power, 'time': time}
                print(f"  {freq} МГц: OK, {len(power)} точек")
            except Exception as e:
                print(f"  {freq} МГц: ошибка - {e}")

        # Вычисляем сдвиг для каждой пары
        print("\nВычисление корреляции:")
        print("-" * 60)

        shifts = []
        dt = None

        for freq_low, freq_high in self.FREQ_PAIRS:
            if freq_low not in scans or freq_high not in scans:
                print(f"  {freq_low}/{freq_high} МГц: нет данных")
                continue

            scan_low = scans[freq_low]['power']
            scan_high = scans[freq_high]['power']
            time_low = scans[freq_low]['time']

            # Очищаем от NaN
            scan_low = np.nan_to_num(scan_low, nan=0.0)
            scan_high = np.nan_to_num(scan_high, nan=0.0)

            if dt is None:
                dt = time_low[1] - time_low[0]

            # Ограничиваем длину
            min_len = min(len(scan_low), len(scan_high))
            scan_low = scan_low[:min_len]
            scan_high = scan_high[:min_len]

            # Вычисляем корреляцию для разных сдвигов
            max_shift_sec = 20
            max_shift_samples = int(max_shift_sec / dt)

            correlations = []
            shifts_range = range(-max_shift_samples, max_shift_samples + 1)

            for s in shifts_range:
                if s > 0:
                    if len(scan_high[s:]) > 0 and len(scan_low[:-s]) > 0:
                        corr = np.corrcoef(scan_high[s:], scan_low[:-s])[0, 1]
                    else:
                        corr = -1
                elif s < 0:
                    if len(scan_high[:s]) > 0 and len(scan_low[-s:]) > 0:
                        corr = np.corrcoef(scan_high[:s], scan_low[-s:])[0, 1]
                    else:
                        corr = -1
                else:
                    corr = np.corrcoef(scan_high, scan_low)[0, 1]

                correlations.append(corr)

            correlations = np.array(correlations)
            print(f'correlation {freq_low} - {freq_high} : {correlations}')
            plt.plot(correlations)
            plt.title(f'correlation {freq_low} - {freq_high}')
            plt.show()
            best_idx = np.argmax(correlations)
            best_shift = shifts_range[best_idx]
            best_corr = correlations[best_idx]

            shifts.append({
                'freq_low': freq_low,
                'freq_high': freq_high,
                'shift_samples': best_shift,
                'shift_seconds': best_shift * dt,
                'correlation': best_corr
            })

            print(f"  {freq_low}/{freq_high} МГц: сдвиг = {best_shift * dt:.3f} сек "
                  f"({best_shift:4d} отсч.), корреляция = {best_corr:.4f}")

        if not shifts:
            raise ValueError("Не удалось вычислить сдвиг ни по одной паре частот")

        # Фильтруем по корреляции > 0.9
        good_shifts = [s for s in shifts if s['correlation'] > 0.9]
        if not good_shifts:
            good_shifts = shifts
            print("\n⚠️  Все корреляции ниже 0.5, используется среднее по всем")

        # Усредняем
        avg_shift_samples = int(np.round(np.mean([s['shift_samples'] for s in good_shifts])))
        avg_shift_seconds = np.mean([s['shift_seconds'] for s in good_shifts])
        avg_correlation = np.mean([s['correlation'] for s in good_shifts])
        shift_std = np.std([s['shift_samples'] for s in good_shifts])

        return {
            'shift_samples': avg_shift_samples,
            'shift_seconds': avg_shift_seconds,
            'shift_std': shift_std,
            'correlation': avg_correlation,
            'dt': dt,
            'polarization': polarization,
            'individual_shifts': shifts
        }

    def print_summary(self, result: dict):
        """Выводит сводку результатов"""
        print(f"\n{'=' * 60}")
        print(f"РЕЗУЛЬТАТЫ")
        print(f"{'=' * 60}")
        print(f"Шаг по времени (dt): {result['dt'] * 1000:.3f} мс")
        print(f"\nСдвиг (средний):")
        print(f"  Сдвиг (отсчёты): {result['shift_samples']} ± {result['shift_std']:.1f}")
        print(f"  Сдвиг (секунды): {result['shift_seconds']:.3f} сек")
        print(f"  Средняя корреляция: {result['correlation']:.4f}")

        print(f"\nИндивидуальные результаты:")
        print(f"  {'Low,МГц':>8} | {'High,МГц':>8} | {'Сдвиг,отсч.':>10} | {'Сдвиг,сек':>10} | {'Корреляция':>10}")
        print("-" * 65)
        for s in result['individual_shifts']:
            print(
                f"  {s['freq_low']:8} | {s['freq_high']:8} | {s['shift_samples']:10} | {s['shift_seconds']:10.3f} | {s['correlation']:10.4f}")
        print("=" * 60)

    def has_valid_data(self, ds, polarization: str) -> bool:
        """Проверяет, есть ли валидные данные для указанной поляризации"""
        pol_idx = 0 if polarization == 'left' else 1
        # Проверяем небольшой срез данных
        sample = ds.power.isel(polarization=pol_idx, band=2, time=slice(0, 100), bin=slice(0, 100))
        return not np.all(np.isnan(sample.values))

    def save_shift_to_file(self, result: dict, filepath: Path, suffix: str):
        """Сохраняет результаты сдвига в текстовый файл"""
        output_file = filepath.parent / f"shift_{suffix}.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"Файл: {filepath.name}\n")
            f.write(f"Поляризация: {result['polarization']}\n")
            f.write(f"Шаг по времени: {result['dt'] * 1000:.3f} мс\n")
            f.write(f"\nСдвиг (средний):\n")
            f.write(f"  Отсчёты: {result['shift_samples']} ± {result['shift_std']:.1f}\n")
            f.write(f"  Секунды: {result['shift_seconds']:.3f}\n")
            f.write(f"  Корреляция: {result['correlation']:.4f}\n")
            f.write(f"\nИндивидуальные результаты:\n")
            f.write(f"  Low,МГц | High,МГц | Сдвиг,отсч. | Сдвиг,сек | Корреляция\n")
            f.write("-" * 60 + "\n")
            for s in result['individual_shifts']:
                f.write(
                    f"  {s['freq_low']:7} | {s['freq_high']:8} | {s['shift_samples']:11} | {s['shift_seconds']:10.3f} | {s['correlation']:10.4f}\n")

        print(f"\n✅ Результаты сохранены в: {output_file}")

    def save_shift_to_netcdf(self, filepath: Path, result: dict):
        """
        Сохраняет сдвиг в атрибуты NetCDF файла
        """
        import xarray as xr
        from datetime import datetime

        # Открываем файл для записи
        ds = xr.open_dataset(filepath, engine='netcdf4')

        # Добавляем атрибуты
        ds.attrs['shift_samples'] = result['shift_samples']
        ds.attrs['shift_seconds'] = result['shift_seconds']
        ds.attrs['shift_std'] = float(result['shift_std'])
        ds.attrs['shift_correlation'] = result['correlation']
        ds.attrs['shift_method'] = 'cross_correlation'
        ds.attrs['shift_frequencies'] = '8600/9000,8700/8900,8750/8850'
        ds.attrs['shift_calculated'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        ds.attrs['shift_polarization'] = result['polarization']

        # Сохраняем обратно (создаём новый файл с теми же данными)
        new_filepath = filepath.with_suffix('.nc.tmp')
        ds.to_netcdf(new_filepath)
        ds.close()

        # Заменяем исходный файл
        new_filepath.replace(filepath)

        print(f"✅ Сдвиг сохранён в атрибуты файла: {filepath.name}")

    def get_shift_from_netcdf(self, filepath: Path, polarization: str = None) -> dict:
        """
        Считывает сдвиг из атрибутов NetCDF файла

        Параметры:
        ----------
        filepath : Path
            Путь к файлу
        polarization : str, optional
            Если указана, проверяет соответствие

        Returns:
        --------
        dict или None
            Словарь с параметрами сдвига или None если атрибуты отсутствуют
        """
        import xarray as xr

        ds = xr.open_dataset(filepath, engine='netcdf4')

        if 'shift_samples' not in ds.attrs:
            ds.close()
            return None

        result = {
            'shift_samples': ds.attrs.get('shift_samples'),
            'shift_seconds': ds.attrs.get('shift_seconds'),
            'shift_std': ds.attrs.get('shift_std'),
            'shift_correlation': ds.attrs.get('shift_correlation'),
            'shift_method': ds.attrs.get('shift_method'),
            'shift_frequencies': ds.attrs.get('shift_frequencies'),
            'shift_calculated': ds.attrs.get('shift_calculated'),
            'shift_polarization': ds.attrs.get('shift_polarization')
        }

        ds.close()

        # Проверяем соответствие поляризации
        if polarization and result['shift_polarization'] != polarization:
            print(
                f"⚠️  Внимание: сдвиг в файле рассчитан для {result['shift_polarization']}, а запрошен {polarization}")

        return result

    def has_shift_in_metadata(self, filepath: Path, polarization: str = None) -> bool:
        """
        Проверяет, есть ли уже вычисленный сдвиг в метаданных файла

        Параметры:
        ----------
        filepath : Path
            Путь к файлу
        polarization : str, optional
            Если указана, проверяет, что сдвиг рассчитан для этой поляризации

        Returns:
        --------
        bool
            True если сдвиг есть в метаданных
        """
        import xarray as xr

        try:
            ds = xr.open_dataset(filepath, engine='netcdf4')
            has_shift = 'shift_samples' in ds.attrs
            if has_shift and polarization:
                has_shift = ds.attrs.get('shift_polarization') == polarization
            ds.close()
            return has_shift
        except:
            return False


if __name__ == "__main__":
    measure_kind = 'sun'
    primary_file = '2026-03-22_07+00'
    date = primary_file[:10].replace("-", "_", 2)

    data_path = Path(f"G:/Fast_acquisition_3_18/2026/Converted_data_3_18/{date}{measure_kind}_conv/{primary_file}.nc")

    print(f"📁 Файл: {data_path.name}")
    print(f"📡 Тип наблюдения: {measure_kind}")

    azimuth = data_path.stem[-3:]
    print(f"📡 Азимут: {azimuth}")

    calculator = ShiftCalculator()

    # Проверяем, есть ли уже сдвиг в метаданных
    if calculator.has_shift_in_metadata(data_path):
        print(f"\n✅ В метаданных файла уже есть вычисленный сдвиг")
        shift_info = calculator.get_shift_from_netcdf(data_path)
        if shift_info:
            print(f"   Сдвиг: {shift_info['shift_samples']} отсч. ({shift_info['shift_seconds']:.3f} сек)")
            print(f"   Поляризация: {shift_info['shift_polarization']}")
            print(f"   Корреляция: {shift_info['shift_correlation']:.4f}")
            print(f"   Вычислен: {shift_info['shift_calculated']}")
        skip = input("\n📡 Пересчитать сдвиг? (y/n) [n]: ").strip().lower()
        if skip != 'y':
            print("   Используем существующий сдвиг")
            sys.exit(0)

    # Загружаем данные для проверки наличия валидных данных
    loader = DataLoader(memory_limit_gb=12)
    ds = loader.load(data_path)

    valid_pols = []
    for pol in ['left', 'right']:
        pol_idx = 0 if pol == 'left' else 1
        sample = ds.power.isel(polarization=pol_idx, band=2, time=slice(0, 100), bin=slice(0, 100))
        if not np.all(np.isnan(sample.values)):
            valid_pols.append(pol)
            print(f"✅ Поляризация {pol}: есть данные")
        else:
            print(f"⚠️  Поляризация {pol}: нет данных (все NaN)")

    ds.close()

    # Вычисляем и сохраняем для поляризаций с валидными данными
    for pol in valid_pols:
        print("\n" + "=" * 60)
        print(f"ВЫЧИСЛЕНИЕ ДЛЯ {pol.upper()} ПОЛЯРИЗАЦИИ")
        print("=" * 60)
        result = calculator.compute_shift(data_path, polarization=pol)
        if result:
            calculator.print_summary(result)
            calculator.save_shift_to_file(result, data_path, f"{azimuth}_{pol}")

            # Сохраняем сдвиг в атрибуты NetCDF
            save_to_nc = input(f"\n💾 Сохранить сдвиг для {pol} в метаданные файла? (y/n) [y]: ").strip().lower()
            if save_to_nc != 'n':
                calculator.save_shift_to_netcdf(data_path, result)
