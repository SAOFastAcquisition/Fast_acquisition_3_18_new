"""
calibrated_loader.py - загрузка данных с опциональной калибровкой и вычитанием фона
"""
from pathlib import Path
import numpy as np
import xarray as xr
from processing_and_visualization.visualisation.data_loader import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from calibration.common.calibration_provider import CalibrationProvider


class CalibratedDataLoader:
    """
    Загрузчик данных с поддержкой калибровки через CalibrationProvider
    и вычитанием фона
    """

    def __init__(self, calibration_storage_path: Path, subtract_bg: bool = True):
        self.provider = CalibrationProvider(calibration_storage_path)
        self.loader = DataLoader()
        self.subtract_bg = subtract_bg

    def load(self, filepath: Path,
             calibrate: bool = None,
             calibration_method: str = None,
             calibration_date: str = None,
             calibration_azimuth: str = None,
             subtract_bg: bool = None,
             interactive: bool = True) -> xr.Dataset:

        print(f"\n📂 Загрузка файла: {filepath.name}")

        ds = self.loader.load(filepath)

        if calibrate is None and interactive:
            calibrate = self._ask_calibrate()

        if not calibrate:
            ds.attrs['calibrated'] = False
            print("ℹ️  Калибровка не применена")
            return ds

        if calibration_method is None and interactive:
            calibration_method = self._ask_method()

        if calibration_date is None and interactive:
            # Передаём метод для получения доступных дат
            calibration_date = self._ask_date(filepath, calibration_method)

        # Для метода moon сначала ГШ, потом Луна
        if calibration_method == 'moon':
            # Запрашиваем азимут
            if calibration_azimuth is None and interactive:
                calibration_azimuth = self._ask_azimuth(filepath)

            # Шаг 1: Калибровка по ГШ (с той же датой)
            print(f"\n📡 Шаг 1: Калибровка по ГШ (дата {calibration_date})")
            ds = self._apply_calibration(ds, 'noise_gen', calibration_date)

            # Шаг 2: Калибровка по Луне
            print(f"\n📡 Шаг 2: Калибровка по Луне (азимут {calibration_azimuth})")
            ds = self._apply_moon_calibration(ds, calibration_date, calibration_azimuth)
        else:
            ds = self._apply_calibration(ds, calibration_method, calibration_date)

        # Вычитание фона (после калибровки)
        if subtract_bg is None:
            subtract_bg = self.subtract_bg

        if subtract_bg:
            ds = self._subtract_background(ds)

        return ds

    def _ask_calibrate(self) -> bool:
        answer = input("\n🔧 Применить калибровку? (y/n) [n]: ").strip().lower()
        return answer == 'y'

    def _ask_method(self) -> str:
        method = input("📡 Метод калибровки (noise_gen/moon/black_body) [noise_gen]: ").strip()
        return method if method else 'noise_gen'

    def _ask_azimuth(self, filepath: Path) -> str:
        filename = filepath.stem
        suggested_azimuth = filename[-3:] if len(filename) >= 3 else "+00"
        azimuth = input(f"📡 Азимут [{suggested_azimuth}]: ").strip()
        return azimuth if azimuth else suggested_azimuth

    def _ask_date(self, filepath: Path, method: str = None) -> str:
        """
        Запрашивает дату калибровки с выбором из доступных
        """
        if method is None:
            method = 'noise_gen'

        available_dates = self._get_available_dates(method)

        if not available_dates:
            print(f"\n⚠️  Нет доступных калибровок для метода {method}")
            print("   Возможные причины:")
            print("   - Файл калибровок не найден")
            print("   - База калибровок пуста")
            date = input("\n📅 Введите дату калибровки (ГГГГ-ММ-ДД): ").strip()
            return date

        # Дата наблюдения из имени файла (для справки)
        filename = filepath.stem
        obs_date = filename[:10]

        print(f"\n📋 Доступные даты калибровок ({method}):")
        for i, d in enumerate(available_dates, 1):
            marker = " ← дата наблюдения" if d == obs_date else ""
            print(f"   {i:2}. {d}{marker}")
        print(f"   0. Ввести другую дату")

        while True:
            try:
                choice = input(f"\nВыберите дату (1-{len(available_dates)}) или 0 [1]: ").strip()

                if choice == "" or choice == "1":
                    selected_date = available_dates[0]
                    break
                elif choice == "0":
                    selected_date = input("Введите дату (ГГГГ-ММ-ДД): ").strip()
                    break
                else:
                    idx = int(choice)
                    if 1 <= idx <= len(available_dates):
                        selected_date = available_dates[idx - 1]
                        break
                    else:
                        print(f"❌ Введите число от 0 до {len(available_dates)}")
            except ValueError:
                print("❌ Введите число")

        # Проверяем, существует ли введённая дата в базе (если не из списка)
        if choice == "0" and selected_date not in available_dates:
            print(f"   ⚠️  Внимание: калибровка за {selected_date} не найдена в базе")
            confirm = input("   Продолжить с этой датой? (y/n) [n]: ").strip().lower()
            if confirm != 'y':
                return self._ask_date(filepath, method)  # повторный запрос

        return selected_date

    def _apply_calibration(self, ds: xr.Dataset, method: str, date: str) -> xr.Dataset:
        print(f"\n🔧 Применение калибровки: {method}, дата {date}")

        attenuators = self._extract_attenuators(ds)
        n_aver = ds.attrs.get('n_aver', 32)

        response = self.provider.get_calibration(
            method=method,
            date=date,
            n_aver=n_aver,
            attenuators=attenuators,
            polarizations=['left', 'right'],
            channels=[2, 3, 4, 5, 6, 7]
        )

        if response['status'] != 'success':
            print(f"❌ Ошибка калибровки: {response.get('message')}")
            ds.attrs['calibrated'] = False
            return ds

        # ДИАГНОСТИКА: структура response
        print(f"\n   ДИАГНОСТИКА response:")
        print(f"   calibration keys: {list(response['calibration'].keys())}")
        for pol in response['calibration']:
            print(f"   {pol}: {list(response['calibration'][pol].keys())}")
            for ch in list(response['calibration'][pol].keys())[:2]:
                inv_k = response['calibration'][pol][ch]['inv_k']
                print(f"      {ch}: inv_k length={len(inv_k)}, first 5={inv_k[:5]}")

        # ДИАГНОСТИКА: исходные данные
        print(f"\n   ДИАГНОСТИКА исходных данных:")
        for band in [2, 3, 4, 5, 6, 7]:
            band_idx = list(ds.band.values).index(band)
            power_raw = ds.power.values[band_idx, 0, :100, :5]  # небольшой срез
            print(f"   band {band}: power_raw min={np.nanmin(power_raw):.2e}, max={np.nanmax(power_raw):.2e}")

        calibrated_power = self._calibrate_power(ds, response)

        # ДИАГНОСТИКА: результат
        print(f"\n   ДИАГНОСТИКА результата:")
        print(f"   calibrated_power min={np.nanmin(calibrated_power):.2e}, max={np.nanmax(calibrated_power):.2e}")
        print(f"   calibrated_power NaN count={np.isnan(calibrated_power).sum()}")

        ds['power'] = (('band', 'polarization', 'time', 'bin'), calibrated_power)

        ds.attrs['calibrated'] = True
        ds.attrs['calibration_method'] = method
        ds.attrs['calibration_date'] = date
        ds.attrs['calibration_n_aver'] = n_aver
        ds.attrs['calibration_attenuators'] = str(attenuators)

        print(f"✅ Калибровка {method} применена успешно")
        return ds

    def apply_calibration_to_existing(self, ds: xr.Dataset, method: str, date: str,
                                      azimuth: str = None, subtract_bg: bool = None) -> xr.Dataset:
        """
        Применяет калибровку к уже загруженному Dataset (без перезагрузки файла)
        """
        if subtract_bg is None:
            subtract_bg = self.subtract_bg

        # Применяем калибровку в зависимости от метода
        if method == 'moon':
            # Сначала ГШ, потом Луна
            ds = self._apply_calibration(ds, 'noise_gen', date)
            ds = self._apply_moon_calibration(ds, date, azimuth)
        elif method == 'noise_gen':
            ds = self._apply_calibration(ds, method, date)
        else:
            print(f"❌ Неизвестный метод калибровки: {method}")
            return ds

        # Вычитание фона
        if subtract_bg:
            ds = self._subtract_background(ds)

        return ds

    def _apply_moon_calibration(self, ds: xr.Dataset, date: str, azimuth: str) -> xr.Dataset:
        print(f"\n🔧 Применение калибровки по Луне: дата {date}, азимут {azimuth}")

        response = self.provider.get_calibration(
            method='moon',
            date=date,
            azimuth=azimuth,
            n_aver=ds.attrs.get('n_aver', 32),
            attenuators={},
            polarizations=['left', 'right'],
            channels=[2, 3, 4, 5, 6, 7]
        )

        if response['status'] != 'success':
            print(f"❌ Ошибка калибровки по Луне: {response.get('message')}")
            return ds

        # ДИАГНОСТИКА: структура response для Луны
        print(f"\n   ДИАГНОСТИКА response (Луна):")
        print(f"   calibration keys: {list(response['calibration'].keys())}")
        for pol in response['calibration']:
            print(f"   {pol}: {list(response['calibration'][pol].keys())}")
            for ch in list(response['calibration'][pol].keys())[:2]:
                inv_k = response['calibration'][pol][ch]['inv_k']
                print(f"      {ch}: inv_k length={len(inv_k)}, first 5={inv_k[:5]}")

        # ДИАГНОСТИКА: данные до применения Луны
        print(f"\n   ДИАГНОСТИКА данных ДО калибровки по Луне:")
        for band in [2, 3, 4, 5, 6, 7]:
            band_idx = list(ds.band.values).index(band)
            power_sample = ds.power.values[band_idx, 0, :100, :5]
            print(f"   band {band}: power min={np.nanmin(power_sample):.2e}, max={np.nanmax(power_sample):.2e}")

        calibrated_power = self._apply_moon_to_data(ds, response)

        # ДИАГНОСТИКА: результат
        print(f"\n   ДИАГНОСТИКА результата после Луны:")
        print(f"   calibrated_power min={np.nanmin(calibrated_power):.2e}, max={np.nanmax(calibrated_power):.2e}")
        print(f"   calibrated_power NaN count={np.isnan(calibrated_power).sum()}")

        ds['power'] = (('band', 'polarization', 'time', 'bin'), calibrated_power)

        ds.attrs['calibrated'] = True
        ds.attrs['calibration_method'] = 'moon'
        ds.attrs['calibration_date'] = date
        ds.attrs['calibration_azimuth'] = azimuth

        print(f"✅ Калибровка по Луне применена успешно")
        return ds

    def _apply_moon_to_data(self, ds: xr.Dataset, calibration: dict) -> np.ndarray:
        print(f"\n   _apply_moon_to_data: начало")

        n_bands = ds.dims['band']
        n_pol = ds.dims['polarization']
        n_time = ds.dims['time']
        n_bins = ds.dims['bin']

        result = np.full((n_bands, n_pol, n_time, n_bins), np.nan, dtype=np.float32)
        bands_list = list(ds.band.values)
        pol_list = list(ds.polarization.values)

        for band in [2, 3, 4, 5, 6, 7]:
            if band not in bands_list:
                continue

            band_idx = bands_list.index(band)
            channel_key = f'channel{band}'

            for pol_idx, pol_name in enumerate(pol_list):
                if pol_name not in calibration['calibration']:
                    print(f"   {pol_name} отсутствует в calibration (Луна)")
                    continue
                if channel_key not in calibration['calibration'][pol_name]:
                    print(f"   {channel_key} отсутствует в calibration[{pol_name}] (Луна)")
                    continue

                inv_k = np.array(calibration['calibration'][pol_name][channel_key]['inv_k'], dtype=np.float64)
                power_raw = ds.power.values[band_idx, pol_idx, :, :]

                # ДИАГНОСТИКА
                print(f"   band={band}, pol={pol_name} (Луна):")
                print(f"      inv_k: min={np.nanmin(inv_k):.3e}, max={np.nanmax(inv_k):.3e}, shape={inv_k.shape}")
                print(f"      power_raw: min={np.nanmin(power_raw):.3e}, max={np.nanmax(power_raw):.3e}")

                result_part = power_raw * inv_k
                print(
                    f"      result: min={np.nanmin(result_part):.3e}, max={np.nanmax(result_part):.3e}, NaN={np.isnan(result_part).sum()}")

                result[band_idx, pol_idx, :, :] = result_part

        return result

    def _calibrate_power(self, ds: xr.Dataset, calibration: dict) -> np.ndarray:
        """
        Применяет калибровку T_a = power × inv_k - tsys
        С учётом прореживания или интерполяции калибровочных коэффициентов
        """
        n_bands = ds.dims['band']
        n_pol = ds.dims['polarization']
        n_time = ds.dims['time']
        n_bins = ds.dims['bin']  # разрешение данных после усреднения (kf)

        calibrated = np.full((n_bands, n_pol, n_time, n_bins), np.nan, dtype=np.float32)
        bands_list = list(ds.band.values)
        pol_list = list(ds.polarization.values)

        # Разрешение калибровки
        n_aver_cal = ds.attrs.get('calibration_n_aver', 32)
        n_bins_cal = 32768 // n_aver_cal  # 1024 при n_aver_cal=32

        for band in [2, 3, 4, 5, 6, 7]:
            if band not in bands_list:
                continue

            band_idx = bands_list.index(band)
            channel_key = f'channel{band}'

            for pol_idx, pol_name in enumerate(pol_list):
                if pol_name not in calibration['calibration']:
                    continue
                if channel_key not in calibration['calibration'][pol_name]:
                    continue

                # Получаем коэффициенты калибровки (размер n_bins_cal)
                inv_k_cal = np.array(calibration['calibration'][pol_name][channel_key]['inv_k'], dtype=np.float64)
                tsys_cal = np.array(calibration['calibration'][pol_name][channel_key]['tsys'], dtype=np.float64)

                # Приводим к размерности данных (n_bins)
                if n_bins_cal == n_bins:
                    # Размерности совпадают
                    inv_k = inv_k_cal
                    tsys = tsys_cal
                elif n_bins_cal > n_bins:
                    # Прореживание (усреднение по блокам)
                    ratio = n_bins_cal // n_bins
                    inv_k = inv_k_cal.reshape(n_bins, ratio).mean(axis=1)
                    tsys = tsys_cal.reshape(n_bins, ratio).mean(axis=1)
                    print(f"   Прореживание: {n_bins_cal} -> {n_bins} (ratio={ratio})")
                else:
                    # Интерполяция (увеличение разрешения)
                    inv_k = np.interp(np.linspace(0, n_bins_cal - 1, n_bins),
                                      np.arange(n_bins_cal), inv_k_cal)
                    tsys = np.interp(np.linspace(0, n_bins_cal - 1, n_bins),
                                     np.arange(n_bins_cal), tsys_cal)
                    print(f"   Интерполяция: {n_bins_cal} -> {n_bins}")

                power_raw = ds.power.values[band_idx, pol_idx, :, :]

                # Применяем формулу
                calibrated[band_idx, pol_idx, :, :] = power_raw * inv_k - tsys

        return calibrated

    def _subtract_background(self, ds: xr.Dataset) -> xr.Dataset:
        """
        Вычитает фон для каждого частотного бина
        """
        print(f"\n   _subtract_background: начало")

        times = ds.time.values
        t_max = times[-1]

        # Определяем тип источника
        source_type = ds.attrs.get('observation_type', 'unknown').lower()
        source_file = ds.attrs.get('source_file', '').lower()

        if source_type in ['moon', 'луна']:
            bg_sec = 100
            source_name = 'Луна'
        elif source_type in ['sun', 'солнце']:
            bg_sec = 10
            source_name = 'Солнце'
        elif 'moon' in source_file:
            bg_sec = 100
            source_name = 'Луна (по имени файла)'
        elif 'sun' in source_file:
            bg_sec = 10
            source_name = 'Солнце (по имени файла)'
        else:
            bg_sec = 50
            source_name = 'Неизвестный'

        bg_mask1 = times <= bg_sec
        bg_mask2 = times >= (t_max - bg_sec)

        print(f"   times: {len(times)} точек, t_max={t_max:.1f} сек")
        print(f"   bg_mask1: {np.sum(bg_mask1)} точек (первые {bg_sec} сек)")
        print(f"   bg_mask2: {np.sum(bg_mask2)} точек (последние {bg_sec} сек)")

        power = ds.power.values

        print(
            f"   power ДО вычитания: min={np.nanmin(power):.2e}, max={np.nanmax(power):.2e}, NaN={np.isnan(power).sum()}")

        # Используем nanmean для игнорирования NaN
        # axis=2 — временная ось
        bg1 = np.nanmean(power[:, :, bg_mask1, :], axis=2, keepdims=True)
        bg2 = np.nanmean(power[:, :, bg_mask2, :], axis=2, keepdims=True)

        # Заменяем NaN на 0 (если все значения в маске были NaN)
        bg1 = np.nan_to_num(bg1, nan=0.0)
        bg2 = np.nan_to_num(bg2, nan=0.0)

        bg_level = (bg1 + bg2) / 2

        print(f"   bg1: min={np.nanmin(bg1):.2e}, max={np.nanmax(bg1):.2e}")
        print(f"   bg2: min={np.nanmin(bg2):.2e}, max={np.nanmax(bg2):.2e}")

        power_clean = power - bg_level
        power_clean = np.maximum(power_clean, 0)

        print(
            f"   power ПОСЛЕ вычитания: min={np.nanmin(power_clean):.2e}, max={np.nanmax(power_clean):.2e}, NaN={np.isnan(power_clean).sum()}")

        ds['power'] = (('band', 'polarization', 'time', 'bin'), power_clean)
        ds.attrs['subtract_bg'] = True
        ds.attrs['bg_seconds'] = bg_sec
        ds.attrs['source_type'] = source_name

        print(f"   ✅ Фон вычтен: {source_name}, {bg_sec} сек, отрицательные обнулены")

        return ds

    def _get_available_dates(self, method: str) -> list:
        """
        Возвращает список доступных дат калибровок для указанного метода

        Параметры:
        ----------
        method : str
            'noise_gen' или 'moon'

        Returns:
        --------
        list
            Список дат в формате 'YYYY-MM-DD'
        """
        import json

        if method == 'noise_gen':
            db_file = self.provider.db_file
        elif method == 'moon':
            cal_root = self.provider.storage_path.parent
            db_file = cal_root / "Moon_calibration" / "moon_calibrations_db.json"
        else:
            return []

        if not db_file.exists():
            print(f"   ⚠️  Файл калибровок не найден: {db_file}")
            return []

        try:
            with open(db_file, 'r', encoding='utf-8') as f:
                db = json.load(f)

            dates = []
            for key in db.get('calibrations', {}).keys():
                if method == 'moon' and key.startswith('moon_'):
                    # ключ: 'moon_2026-03-19' → '2026-03-19'
                    date = key[5:]
                    dates.append(date)
                elif method == 'noise_gen' and '-' in key and len(key) == 10:
                    # ключ: '2026-03-19'
                    dates.append(key)

            return sorted(dates, reverse=True)  # сортируем от новых к старым
        except Exception as e:
            print(f"   ⚠️  Ошибка чтения калибровок: {e}")
            return []

    def _check_calibration_exists(self, method: str, date: str, azimuth: str = None, polarization: str = None) -> bool:
        """
        Проверяет, существует ли калибровка для заданных параметров

        Параметры:
        ----------
        method : str
            'noise_gen' или 'moon'
        date : str
            Дата калибровки
        azimuth : str, optional
            Азимут (для Луны)
        polarization : str, optional
            Поляризация ('left' или 'right')

        Returns:
        --------
        bool
            True если калибровка существует, False иначе
        """
        import json

        if method == 'noise_gen':
            db_file = self.provider.db_file
            if not db_file.exists():
                return False

            try:
                with open(db_file, 'r', encoding='utf-8') as f:
                    db = json.load(f)
                return date in db.get('calibrations', {})
            except:
                return False

        elif method == 'moon':
            cal_root = self.provider.storage_path.parent
            db_file = cal_root / "Moon_calibration" / "moon_calibrations_db.json"

            if not db_file.exists():
                return False

            try:
                with open(db_file, 'r', encoding='utf-8') as f:
                    db = json.load(f)

                key = f"moon_{date}"
                if key not in db.get('calibrations', {}):
                    return False

                cal_data = db['calibrations'][key]
                azimuths = cal_data.get('azimuths', {})

                if azimuth not in azimuths:
                    return False

                if polarization and polarization not in azimuths[azimuth]:
                    return False

                return True
            except:
                return False

        return False

    def _extract_attenuators(self, ds: xr.Dataset) -> dict:
        # TODO: реализовать извлечение из metadata.txt
        return {}


# Для тестирования
if __name__ == "__main__":
    from pathlib import Path

    cal_storage = Path("G:/Fast_acquisition_3_18/2026/Calibration/Noise_gen")
    data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_03_23sun_conv/2026-03-23_01+24.nc")

    loader = CalibratedDataLoader(cal_storage, subtract_bg=True)
    ds = loader.load(data_path, interactive=True)

    print(f"\n📊 Итог:")
    print(f"   calibrated: {ds.attrs.get('calibrated', False)}")
    print(f"   method: {ds.attrs.get('calibration_method', '?')}")
    print(f"   power: min={np.nanmin(ds.power.values):.2f}, max={np.nanmax(ds.power.values):.2f}")
