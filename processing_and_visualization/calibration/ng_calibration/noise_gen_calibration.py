"""
calibration/noise_gen_calibration.py - калибровка радиометра по ГШ
"""
import sys
from pathlib import Path
import numpy as np
import xarray as xr
import json
import matplotlib.pyplot as plt
from dataclasses import dataclass, asdict
from datetime import datetime

# Добавляем путь к родительской папке для импортов
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Прямые импорты
from visualisation.data_loader import DataLoader
from visualisation.frequency_calculator import BAND_TABLE, FrequencyCalculator


@dataclass
class CalibrationResult:
    """Результат калибровки для одной поляризации (новая структура)"""
    polarization: str
    date: str
    n_aver_cal: int
    n_bins: int
    channel_data: dict  # {channel: {'inv_k': np.ndarray, 'tsys': np.ndarray}}
    attenuators: dict
    timestamp: str


class NoiseDiodeCalibrator:
    """
    Калибровка радиометра по генератору шума (ГШ)
    """

    # Коэффициенты полинома для ГШ18М20 (частота в МГц)
    P_MICRAN = np.array([
        -2.78857741310575e-47, 3.98303007063983e-42, -2.55380403392665e-37,
        9.70890488375315e-33, -2.43536014210393e-28, 4.24401902373152e-24,
        -5.26955007762236e-20, 4.70356119358611e-16, -3.00626389147470e-12,
        1.35279947687400e-08, -4.14500319114131e-05, 0.0814909373232192,
        -92.2671161500078, 55437.7294204890
    ])

    def __init__(self, data_paths: dict, time_intervals: dict,
                 observation_date: str = None, forbidden_config_dir: Path = None):
        self.data_paths = data_paths
        self.time_intervals = time_intervals
        self.results = {}
        self.power_data = {}
        self.n_aver_cal = None
        self.n_bins = None
        self.forbidden = None

        # Инициализация запрещённых интервалов
        if forbidden_config_dir is not None:
            try:
                from calibration.ng_calibration.forbidden_intervals import ForbiddenIntervals
                self.forbidden = ForbiddenIntervals(
                    config_dir=forbidden_config_dir,
                    observation_date=observation_date
                )
            except ImportError as e:
                print(f"⚠️  Модуль forbidden_intervals не найден: {e}")
            except Exception as e:
                print(f"⚠️  Ошибка инициализации forbidden_intervals: {e}")

    def _load_data(self, filepath: Path, polarization: str,
                   time_range: tuple) -> xr.Dataset:
        """Загружает данные из файла и выбирает временной интервал"""
        if filepath is None:
            raise ValueError(f"Путь к файлу не указан для {polarization}")

        loader = DataLoader(memory_limit_gb=12)
        ds = loader.load(filepath)

        t_start, t_stop = time_range
        time_mask = (ds.time.values >= t_start) & (ds.time.values <= t_stop)
        time_indices = np.where(time_mask)[0]

        if len(time_indices) == 0:
            raise ValueError(f"Нет данных в интервале {t_start}-{t_stop} сек")

        time_slice = slice(time_indices[0], time_indices[-1] + 1)
        return ds.isel(time=time_slice)

    def _get_power_for_band_nyquist(self, ds: xr.Dataset, polarization: str,
                                     channel: int) -> tuple:
        """
        Получает усреднённую мощность для ВСЕЙ зоны Найквиста канала

        Returns:
        --------
        freqs : np.ndarray
            Частоты для всей зоны Найквиста (n_bins точек)
        power_avg : np.ndarray
            Мощность, усреднённая по времени (n_bins точек)
        """
        pol_idx = 0 if polarization == 'left' else 1
        power = ds.power.isel(polarization=pol_idx).values  # (band, time, bin)
        power_avg = np.nanmean(power, axis=1)  # (band, bin)

        freq_calc = FrequencyCalculator(ds)

        # Получаем частоты для всей зоны Найквиста (не только полезной полосы)
        freqs = freq_calc.get_nyquist_frequencies(channel)

        # Берём мощность для этого канала (все бины)
        power_channel = power_avg[channel]

        return freqs, power_channel

    def _get_tsys_micran(self, frequencies: np.ndarray) -> np.ndarray:
        """Рассчитывает шумовую температуру ГШ для частот в МГц"""
        return np.polyval(self.P_MICRAN, frequencies)

    def calibrate_channel(self, polarization: str, channel: int,
                          band_type: str, freq_range: tuple) -> tuple:
        """
        Калибрует один канал для одной поляризации для ВСЕЙ зоны Найквиста

        Returns:
        --------
        freqs : np.ndarray
            Частоты для всей зоны Найквиста
        inv_k : np.ndarray
            Калибровочный коэффициент для всей зоны
        tsys : np.ndarray
            Температура шумов для всей зоны
        """
        intervals = self.time_intervals[polarization][band_type]

        # Загружаем и усредняем данные для ГШ (A)
        ds_A = self._load_data(self.data_paths[polarization][band_type],
                               polarization, intervals['A'])
        freqs, power_A = self._get_power_for_band_nyquist(ds_A, polarization, channel)

        # Загружаем и усредняем данные для нагрузки (B)
        ds_B = self._load_data(self.data_paths[polarization][band_type],
                               polarization, intervals['B'])
        freqs_B, power_B = self._get_power_for_band_nyquist(ds_B, polarization, channel)

        # Сохраняем данные для визуализации спектров
        if polarization not in self.power_data:
            self.power_data[polarization] = {}

        # Сохраняем для каждого канала
        if channel not in self.power_data[polarization]:
            self.power_data[polarization][channel] = {}

        self.power_data[polarization][channel]['freqs'] = freqs
        self.power_data[polarization][channel]['power_A'] = power_A
        self.power_data[polarization][channel]['power_B'] = power_B

        # Проверка совпадения частотных сеток
        if not np.allclose(freqs, freqs_B):
            raise ValueError("Частотные сетки A и B не совпадают!")

        # Рассчитываем T_гш для каждой частоты
        T_micran = self._get_tsys_micran(freqs)
        T_room = 290.0

        # Отношение сигналов
        ratio = power_A / power_B

        # Проверка на корректность данных
        valid_mask = ratio > 1
        if not np.all(valid_mask):
            print(f"    ⚠️  Канал {channel}: ratio <= 1 для {np.sum(~valid_mask)} точек")
            if not np.any(valid_mask):
                raise ValueError(f"Нет точек с ratio > 1 для канала {channel}")

        # Расчёт T_сш (формула 1)
        tsys = np.full(len(freqs), np.nan)
        tsys[valid_mask] = (T_micran[valid_mask] - T_room * ratio[valid_mask]) / (ratio[valid_mask] - 1)

        # Расчёт k (формула 2)
        k = np.full(len(freqs), np.nan)
        k[valid_mask] = (power_A[valid_mask] - power_B[valid_mask]) / (T_micran[valid_mask] - T_room)
        inv_k = np.full(len(freqs), np.nan)
        inv_k[valid_mask] = 1 / k[valid_mask]

        # ПРИМЕНЯЕМ МАСКИРОВАНИЕ ЗАПРЕЩЁННЫХ ИНТЕРВАЛОВ
        if self.forbidden and self.forbidden.intervals:
            inv_k = self.forbidden.mask_forbidden(freqs, inv_k)
            tsys = self.forbidden.mask_forbidden(freqs, tsys)

        return freqs, inv_k, tsys

    def calibrate_all(self, date_str: str = None, save_plots: bool = True) -> dict:
        """Выполняет полную калибровку для обеих поляризаций"""
        if date_str is None:
            date_str = datetime.now().strftime('%Y-%m-%d')

        # Каналы для калибровки (1-7, канал 0 пропускаем)
        channels_to_calibrate = [1, 2, 3, 4, 5, 6, 7]

        # Для high и low диапазонов используются разные наборы каналов
        band_channels = {
            'low': [1, 2, 3],
            'high': [4, 5, 6, 7]
        }

        results = {}

        # Для извлечения метаданных используем первый загруженный файл
        attenuators = {}
        n_aver_cal = None

        for polarization in ['left', 'right']:
            print(f"\n{'=' * 60}")
            print(f"КАЛИБРОВКА {polarization.upper()} ПОЛЯРИЗАЦИИ")
            print(f"{'=' * 60}")

            # Проверяем наличие файлов
            if self.data_paths[polarization]['low'] is None and \
                    self.data_paths[polarization]['high'] is None:
                print(f"⚠️  Нет данных для {polarization} поляризации, пропускаем")
                continue

            # Инициализируем структуру для хранения данных по каналам
            channel_data = {ch: {'inv_k': None, 'tsys': None, 'freqs': None}
                           for ch in range(8)}  # 0-7

            for band_type, channels in band_channels.items():
                if self.data_paths[polarization][band_type] is None:
                    print(f"\nДиапазон {band_type.upper()}: нет файла, пропускаем")
                    continue

                print(f"\nДиапазон {band_type.upper()}:")

                # Извлекаем метаданные при первой загрузке
                if n_aver_cal is None:
                    nc_filepath = self.data_paths[polarization][band_type]
                    ds_temp = self._load_data(
                        nc_filepath,
                        polarization,
                        self.time_intervals[polarization][band_type]['A']
                    )
                    n_aver_cal = ds_temp.attrs.get('n_aver', 32)
                    self.n_aver_cal = n_aver_cal
                    self.n_bins = 32768 // n_aver_cal
                    print(f"    n_aver_cal = {n_aver_cal}, n_bins = {self.n_bins}")
                    ds_temp.close()

                    # Извлекаем аттенюаторы
                    attenuators = self._extract_attenuators_from_metadata(nc_filepath)
                    if attenuators:
                        print(f"    ✅ Найдены аттенюаторы для каналов: {list(attenuators.keys())}")

                    # Добавить информацию о запрещённых интервалах
                    if self.forbidden and self.forbidden.version_info:
                        print(f"    🚫 Запрещённые интервалы: версия {self.forbidden.version_info['version']}")

                # Калибруем каждый канал в диапазоне
                for channel in channels:
                    print(f"    Канал {channel}...", end=" ")
                    try:
                        freqs, inv_k, tsys = self.calibrate_channel(
                            polarization, channel, band_type, None  # freq_range не нужен
                        )
                        channel_data[channel] = {
                            'inv_k': inv_k,
                            'tsys': tsys,
                            'freqs': freqs
                        }
                        print(f"✅ ({len(freqs)} точек)")
                    except Exception as e:
                        print(f"❌ {e}")

            # Собираем результаты только для каналов, которые удалось откалибровать
            valid_channel_data = {}
            for ch in channels_to_calibrate:
                if channel_data[ch]['inv_k'] is not None:
                    valid_channel_data[f'channel{ch}'] = {
                        'inv_k': channel_data[ch]['inv_k'].tolist(),
                        'tsys': channel_data[ch]['tsys'].tolist()
                    }

            if valid_channel_data:
                results[polarization] = CalibrationResult(
                    polarization=polarization,
                    date=date_str,
                    n_aver_cal=n_aver_cal,
                    n_bins=self.n_bins,
                    channel_data=valid_channel_data,
                    attenuators=attenuators,
                    timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                )
                print(f"\n✅ Калибровка {polarization} завершена")

        self.results = results
        self.attenuators = attenuators
        self.n_aver_cal = n_aver_cal

        return results

    def _extract_attenuators_from_metadata(self, nc_filepath: Path) -> dict:
        """Извлекает значения аттенюаторов из файла метаданных"""
        metadata_path = nc_filepath.parent / f"{nc_filepath.stem}_metadata.txt"

        if not metadata_path.exists():
            print(f"  ⚠️  Файл метаданных не найден: {metadata_path}")
            return {}

        attenuators = {}

        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                content = f.read()

            import re

            # Добавляем канал 0 и 1 (заглушки)
            attenuators['channel0'] = {'att1': 0, 'att2': 0, 'att3': 0}
            attenuators['channel1'] = {'att1': 0, 'att2': 0, 'att3': 0}

            for channel in range(2, 8):
                pattern = rf"Канал {channel} \(.*?\):.*?Аттенюаторы \(первые 5\):(.*?)(?=\n\n|\Z)"
                match = re.search(pattern, content, re.DOTALL)

                if match:
                    att_block = match.group(1)
                    att_pattern = r"att1=(\d+), att2=(\d+), att3=(\d+)"
                    att_match = re.search(att_pattern, att_block)

                    if att_match:
                        attenuators[f'channel{channel}'] = {
                            'att1': int(att_match.group(1)),
                            'att2': int(att_match.group(2)),
                            'att3': int(att_match.group(3))
                        }
        except Exception as e:
            print(f"  ⚠️  Ошибка чтения метаданных: {e}")
            return {}

        return attenuators

    def save_to_storage(self, storage, date: str, comment: str = "", force: bool = False):
        """Сохраняет результаты калибровки в хранилище"""
        results = {}
        n_aver_cal = None
        n_bins = None

        for polarization, result in self.results.items():
            results[polarization] = {
                'channel_data': result.channel_data,
                'n_aver_cal': result.n_aver_cal,
                'n_bins': result.n_bins
            }
            n_aver_cal = result.n_aver_cal
            n_bins = result.n_bins

        # ПРЕОБРАЗУЕМ numpy типы в стандартные Python типы
        if n_aver_cal is not None:
            if hasattr(n_aver_cal, 'item'):
                n_aver_cal = n_aver_cal.item()
            elif isinstance(n_aver_cal, (np.integer, np.floating)):
                n_aver_cal = int(n_aver_cal)

        if n_bins is not None:
            if hasattr(n_bins, 'item'):
                n_bins = n_bins.item()
            elif isinstance(n_bins, (np.integer, np.floating)):
                n_bins = int(n_bins)

        # Информация о запрещённых интервалах
        forbidden_info = {}
        if self.forbidden and self.forbidden.intervals:
            forbidden_info = {
                'version': self.forbidden.version_info['version'] if self.forbidden.version_info else None,
                'valid_from': self.forbidden.version_info['valid_from'] if self.forbidden.version_info else None,
                'intervals': self.forbidden.intervals
            }

        metadata = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'attenuators': getattr(self, 'attenuators', {}),
            'forbidden_intervals': forbidden_info,
            'n_aver_cal': n_aver_cal,
            'n_bins': n_bins
        }

        source = {
            'data_paths': self._serialize_paths(self.data_paths),
            'time_intervals': self.time_intervals,
            'observation_date': date
        }

        storage.add_calibration(date, results, metadata, source, comment, force)

    def _serialize_paths(self, paths: dict) -> dict:
        """Рекурсивно преобразует Path объекты и numpy типы в стандартные Python типы"""
        result = {}
        for key, value in paths.items():
            if value is None:
                result[key] = None
            elif isinstance(value, dict):
                result[key] = self._serialize_paths(value)
            elif isinstance(value, Path):
                result[key] = str(value)
            elif hasattr(value, 'item'):  # numpy scalar
                result[key] = value.item()
            elif isinstance(value, (np.integer, np.floating)):
                result[key] = int(value)
            else:
                result[key] = value
        return result


def plot_calibration_results_with_nyquist(results: dict, calibrator,
                                          power_data: dict = None,
                                          save_dir: Path = None):
    """
    Визуализация калибровочных коэффициентов с отображением всей зоны Найквиста
    Серым цветом показаны защитные интервалы (вне полезной полосы)
    """
    from visualisation.frequency_calculator import BAND_TABLE

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    colors = {'left': 'blue', 'right': 'red'}

    # Определяем общий диапазон частот для T_гш
    all_freqs_for_tmicran = []
    for polarization, result in results.items():
        for channel_key, channel_data in result.channel_data.items():
            channel = int(channel_key.replace('channel', ''))
            info = BAND_TABLE[channel]
            n_bins = len(channel_data['inv_k'])
            delta_f = (info.nyquist_max - info.nyquist_min) / n_bins
            freqs = info.nyquist_min + (np.arange(n_bins) + 0.5) * delta_f
            all_freqs_for_tmicran.extend(freqs)

    if all_freqs_for_tmicran:
        all_freqs_for_tmicran = np.array(all_freqs_for_tmicran)
        freq_min = np.min(all_freqs_for_tmicran)
        freq_max = np.max(all_freqs_for_tmicran)
        freq_grid = np.linspace(freq_min, freq_max, 2000)
        t_micran_full = calibrator._get_tsys_micran(freq_grid)

    # График 1: 1/k
    ax1 = axes[0, 0]
    # График 2: T_сш
    ax2 = axes[0, 1]

    for polarization, result in results.items():
        color = colors.get(polarization, 'black')

        for channel_key, channel_data in result.channel_data.items():
            channel = int(channel_key.replace('channel', ''))
            info = BAND_TABLE[channel]

            n_bins = len(channel_data['inv_k'])
            delta_f = (info.nyquist_max - info.nyquist_min) / n_bins
            freqs = info.nyquist_min + (np.arange(n_bins) + 0.5) * delta_f

            useful_mask = (freqs >= info.freq_min) & (freqs <= info.freq_max)

            inv_k = np.array(channel_data['inv_k'])
            tsys = np.array(channel_data['tsys'])

            # Защитные интервалы - серым
            ax1.plot(freqs[~useful_mask] / 1000, inv_k[~useful_mask],
                     '.', color='lightgray', markersize=1, alpha=0.5)
            ax2.plot(freqs[~useful_mask] / 1000, tsys[~useful_mask],
                     '.', color='lightgray', markersize=1, alpha=0.5)

            # Полезная полоса - цветным
            ax1.plot(freqs[useful_mask] / 1000, inv_k[useful_mask],
                     '-', color=color, linewidth=1.5,
                     label=f'{polarization} (канал {channel})')
            ax2.plot(freqs[useful_mask] / 1000, tsys[useful_mask],
                     '-', color=color, linewidth=1.5)

    ax1.set_xlabel('Частота (ГГц)', fontsize=12)
    ax1.set_ylabel('1/k', fontsize=12)
    ax1.set_title('Калибровочный коэффициент (вся зона Найквиста)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='best', fontsize=8)

    ax2.set_xlabel('Частота (ГГц)', fontsize=12)
    ax2.set_ylabel('T_сш (K)', fontsize=12)
    ax2.set_title('Температура собственных шумов (вся зона Найквиста)', fontsize=12)
    ax2.grid(True, alpha=0.3)

    # График 3: T_micran
    ax3 = axes[1, 0]
    if 'freq_grid' in locals():
        ax3.plot(freq_grid / 1000, t_micran_full, 'purple', linewidth=1.5)
        ax3.set_xlabel('Частота (ГГц)', fontsize=12)
        ax3.set_ylabel('T_гш (K)', fontsize=12)
        ax3.set_title('Шумовая температура генератора шума (ГШ)', fontsize=12)
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'Нет данных для расчёта T_гш',
                 ha='center', va='center', transform=ax3.transAxes)

    # График 4: Спектры ГШ и нагрузки (ТОЛЬКО ТОЧКИ, ГШ и НАГРУЗКА РАЗНЫМИ ЦВЕТАМИ)
    ax4 = axes[1, 1]
    if power_data is not None and power_data:
        for polarization, data in power_data.items():
            freqs = data.get('frequencies')
            power_A = data.get('power_A')
            power_B = data.get('power_B')

            if freqs is not None and len(freqs) > 0:
                # ГШ - синие точки (для левой) или красные (для правой)
                color_A = 'blue' if polarization == 'left' else 'red'
                # Нагрузка - зелёные точки (для левой) или оранжевые (для правой)
                color_B = 'green' if polarization == 'left' else 'orange'

                ax4.plot(freqs / 1000, power_A, '.', color=color_A,
                         markersize=1, alpha=0.5, label=f'{polarization} (ГШ)')
                ax4.plot(freqs / 1000, power_B, '.', color=color_B,
                         markersize=1, alpha=0.5, label=f'{polarization} (нагрузка)')

        ax4.set_xlabel('Частота (ГГц)', fontsize=12)
        ax4.set_ylabel('Мощность', fontsize=12)
        ax4.set_title('Спектры: ГШ и нагрузка (точечный график)', fontsize=12)
        ax4.set_yscale('log')
        ax4.grid(True, alpha=0.3)
        ax4.legend(fontsize=8, markerscale=3)
    else:
        ax4.text(0.5, 0.5, 'Нет данных для отображения спектров',
                 ha='center', va='center', transform=ax4.transAxes)

    # Добавляем вертикальные линии для границ полезных полос
    for ax in [axes[0, 0], axes[0, 1], axes[1, 0]]:
        for channel in range(2, 8):
            info = BAND_TABLE[channel]
            ax.axvline(info.freq_min / 1000, color='green', linestyle=':', alpha=0.5, linewidth=0.8)
            ax.axvline(info.freq_max / 1000, color='green', linestyle=':', alpha=0.5, linewidth=0.8)

    plt.suptitle('Результаты калибровки радиометра (вся зона Найквиста)', fontsize=14)
    plt.tight_layout()

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / 'calibration_results_nyquist.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n✅ График сохранён: {save_path}")

    plt.show()


# Для тестирования
if __name__ == "__main__":
    # Пути к файлам данных
    data_paths = {
        'right': {'low': None, 'high': None},
        'left': {
            'low': Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_03_19moon_conv/2026-03-19_01.nc"),
            'high': Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_03_19moon_conv/2026-03-19_02.nc")
        }
    }

    time_intervals = {
        'left': {
            'low': {'A': (1, 55), 'B': (61, 117)},
            'high': {'A': (1, 55), 'B': (61, 117)}
        },
        'right': {
            'low': {'A': (1, 55), 'B': (61, 117)},
            'high': {'A': (1, 55), 'B': (61, 117)}
        }
    }

    # Извлекаем дату из имени файла
    observation_date = data_paths['left']['low'].stem.split('_')[0]
    print(f"📅 Дата наблюдения: {observation_date}")

    # Путь к конфигурации запрещённых интервалов
    forbidden_config_dir = Path(__file__).parent / "config" / "forbidden_intervals"

    # Создаём калибратор
    calibrator = NoiseDiodeCalibrator(
        data_paths,
        time_intervals,
        observation_date=observation_date,
        forbidden_config_dir=forbidden_config_dir
    )

    # Выполняем калибровку
    results = calibrator.calibrate_all(date_str=observation_date)

    # Выводим сводку
    for pol, result in results.items():
        print(f"\n{pol.upper()}:")
        print(f"  n_aver_cal = {result.n_aver_cal}, n_bins = {result.n_bins}")
        for ch, data in result.channel_data.items():
            print(f"  {ch}: inv_k shape = {len(data['inv_k'])}, tsys shape = {len(data['tsys'])}")

    # Визуализация результатов
    if results:
        # СОБИРАЕМ power_data из calibrator.power_data для визуализации спектров
        power_data_for_plot = {}

        for polarization, channels_data in calibrator.power_data.items():
            power_data_for_plot[polarization] = {
                'frequencies': [],
                'power_A': [],
                'power_B': []
            }

            # Собираем данные по всем каналам для этой поляризации
            for channel, data in channels_data.items():
                freqs = data.get('freqs')
                power_A = data.get('power_A')
                power_B = data.get('power_B')

                if freqs is not None and len(freqs) > 0:
                    power_data_for_plot[polarization]['frequencies'].extend(freqs)
                    power_data_for_plot[polarization]['power_A'].extend(power_A)
                    power_data_for_plot[polarization]['power_B'].extend(power_B)

            # Сортируем по частоте
            if power_data_for_plot[polarization]['frequencies']:
                sort_idx = np.argsort(power_data_for_plot[polarization]['frequencies'])
                power_data_for_plot[polarization]['frequencies'] = \
                np.array(power_data_for_plot[polarization]['frequencies'])[sort_idx]
                power_data_for_plot[polarization]['power_A'] = np.array(power_data_for_plot[polarization]['power_A'])[
                    sort_idx]
                power_data_for_plot[polarization]['power_B'] = np.array(power_data_for_plot[polarization]['power_B'])[
                    sort_idx]

        # Вызываем визуализацию с передачей power_data
        plot_calibration_results_with_nyquist(
            results,
            calibrator,
            power_data=power_data_for_plot,  # Теперь передаём данные!
            save_dir=Path("G:/Fast_acquisition_3_18/2026/Calibration/Noise_gen/2026-03-19")
        )

        # ============================================================
        # СОХРАНЕНИЕ В ХРАНИЛИЩЕ
        # ============================================================
        try:
            from calibration_storage import CalibrationStorage

            # Путь к хранилищу
            storage_path = Path("G:/Fast_acquisition_3_18/2026/Calibration/Noise_gen")
            storage = CalibrationStorage(storage_path)

            # Сохраняем результаты в базу
            calibrator.save_to_storage(
                storage,
                date=observation_date,
                comment="Калибровка после замены ГШ, данные с Луны",
                force=False  # при повторном запуске спросит подтверждение
            )

            # Показать историю калибровок
            storage.print_summary()

        except Exception as e:
            print(f"⚠️  Ошибка при сохранении в хранилище: {e}")

