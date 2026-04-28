"""
visualizer.py - визуализация спектров и сканов с интерактивным вводом параметров
"""
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field
from pathlib import Path

from data_loader import DataLoader
from slice_extractor import SliceExtractor
from frequency_calculator import BAND_TABLE
from calibrated_loader import CalibratedDataLoader


@dataclass
class VisualizationConfig:
    """Конфигурация визуализации"""

    kf: int = 1
    kt: int = 1
    polarization: str = 'both'

    time_mask: List[float] = field(default_factory=list)
    freq_mask: List[float] = field(default_factory=list)

    dt: float = 0.0
    df: float = 10.546875
    t_min: float = 0.0
    t_max: float = 0.0

    # Параметры калибровки
    calibrate: bool = False
    calibration_method: str = 'noise_gen'
    calibration_date: str = None

    # Параметр вычитания фона
    subtract_bg: bool = True

    @classmethod
    def from_dataset(cls, dataset):
        dt = float(dataset.time.values[1] - dataset.time.values[0])
        t_min = float(dataset.time.values[0])
        t_max = float(dataset.time.values[-1])

        return cls(
            dt=dt,
            t_min=t_min,
            t_max=t_max
        )

    @property
    def dt_kt(self) -> float:
        return self.dt * self.kt

    @property
    def dt_kt_ms(self) -> float:
        return self.dt * self.kt * 1000

    @property
    def df_kf(self) -> float:
        return self.df * self.kf

    @property
    def resolution_str(self) -> str:
        base = f"Разрешение: {self.dt_kt_ms:.1f} мс × {self.df_kf:.2f} МГц (kt={self.kt}, kf={self.kf})"
        if self.calibrate:
            if self.calibration_method == 'moon':
                base += f"\nКалибровка: по Луне ({self.calibration_date})"
            elif self.calibration_method == 'noise_gen':
                base += f"\nКалибровка: по ГШ ({self.calibration_date})"
            else:
                base += f"\nКалибровка: {self.calibration_method}, {self.calibration_date}"
        if self.subtract_bg:
            base += f"\nФон вычтен"
        return base

    def print_info(self):
        print("\n" + "="*60)
        print("ТЕКУЩАЯ КОНФИГУРАЦИЯ")
        print("="*60)
        print(f"kt = {self.kt} -> dt = {self.dt*1000:.3f} мс → {self.dt_kt_ms:.1f} мс")
        print(f"kf = {self.kf} -> df = {self.df:.3f} МГц → {self.df_kf:.2f} МГц")
        print(f"Поляризация: {self.polarization}")
        print(f"Калибровка: {'вкл' if self.calibrate else 'выкл'} ({self.calibration_method}, {self.calibration_date})")
        print(f"Временная маска: {self.time_mask_str}")
        print(f"Частотная маска: {self.freq_mask_str}")
        print("="*60)

    @property
    def time_mask_str(self) -> str:
        if not self.time_mask:
            return "не задана"
        return f"{len(self.time_mask)} точек: [{self.time_mask[0]:.1f} - {self.time_mask[-1]:.1f}] сек"

    @property
    def freq_mask_str(self) -> str:
        if not self.freq_mask:
            return "не задана"
        return f"{len(self.freq_mask)} точек: [{self.freq_mask[0]:.0f} - {self.freq_mask[-1]:.0f}] МГц"


def get_user_input(config: VisualizationConfig) -> VisualizationConfig:
    """
    Интерактивный ввод параметров обработки
    """
    print("\n" + "="*60)
    print("ВВОД ПАРАМЕТРОВ ОБРАБОТКИ")
    print("="*60)
    print("(Нажмите Enter, чтобы оставить значение по умолчанию)")

    # Ввод kt
    while True:
        try:
            val = input(f"\nkt (усреднение по времени) [1]: ").strip()
            if val == "":
                config.kt = 1
                break
            kt = int(val)
            if kt > 0 and (kt & (kt - 1)) == 0:
                config.kt = kt
                break
            else:
                print("❌ kt должно быть степенью двойки (1,2,4,8,16,32,...)")
        except ValueError:
            print("❌ Введите целое число")

    print(f"   → dt = {config.dt*1000:.3f} мс, после усреднения: {config.dt_kt_ms:.1f} мс")

    # Ввод kf
    while True:
        try:
            val = input(f"\nkf (усреднение по частоте) [1]: ").strip()
            if val == "":
                config.kf = 1
                break
            kf = int(val)
            if kf > 0 and (kf & (kf - 1)) == 0:
                config.kf = kf
                break
            else:
                print("❌ kf должно быть степенью двойки (1,2,4,8,16,32,...)")
        except ValueError:
            print("❌ Введите целое число")

    print(f"   → df = {config.df:.3f} МГц, после усреднения: {config.df_kf:.2f} МГц")

    # Ввод поляризации
    while True:
        val = input(f"\nПоляризация (left/right/both) [both]: ").strip().lower()
        if val == "":
            config.polarization = 'both'
            break
        if val in ['left', 'right', 'both']:
            config.polarization = val
            break
        print("❌ Введите 'left', 'right' или 'both'")

    # Ввод калибровки
    # val = input(f"\nПрименить калибровку? (y/n) [n]: ").strip().lower()
    # if val == 'y':
    #     config.calibrate = True
    #     method = input("Метод (noise_gen/moon/black_body) [noise_gen]: ").strip()
    #     config.calibration_method = method if method else 'noise_gen'
    #     date = input("Дата калибровки (ГГГГ-ММ-ДД) []: ").strip()
    #     config.calibration_date = date if date else None

    # Ввод временной маски
    print("\n" + "-"*40)
    print("ВРЕМЕННАЯ МАСКА")
    print("-"*40)
    print("Варианты:")
    print("  1 - автоматическая (9 точек: t_max/10, 2t_max/10, ... , 9t_max/10)")
    print("  2 - ручной ввод списка")
    print("  3 - не использовать (спектры не строятся)")

    while True:
        choice = input("Выберите вариант (1/2/3) [1]: ").strip()
        if choice == "":
            choice = "1"

        if choice == "1":
            n_points = input("Количество точек [9]: ").strip()
            n = int(n_points) if n_points else 9
            config.time_mask = [config.t_max * j / 10 for j in range(1, n + 1)]
            print(f"✅ Установлена автоматическая маска: {config.time_mask_str}")
            break

        elif choice == "2":
            print("Введите времена через пробел (в секундах):")
            times_str = input().strip()
            try:
                times = [float(t) for t in times_str.split()]
                config.time_mask = sorted(times)
                print(f"✅ Установлена пользовательская маска: {config.time_mask_str}")
                break
            except:
                print("❌ Ошибка ввода. Используется автоматическая маска")
                config.time_mask = [config.t_max * j / 10 for j in range(1, 10)]
                break

        elif choice == "3":
            config.time_mask = []
            print("✅ Временная маска не используется")
            break
        else:
            print("❌ Введите 1, 2 или 3")

    # Ввод частотной маски
    print("\n" + "-"*40)
    print("ЧАСТОТНАЯ МАСКА")
    print("-"*40)
    print("Варианты:")
    print("  1 - стандартная [3000,5000,7000,9000,11000,13000,15000,17000] МГц")
    print("  2 - диапазон с шагом")
    print("  3 - ручной ввод списка")
    print("  4 - не использовать (сканы не строятся)")

    while True:
        choice = input("Выберите вариант (1/2/3/4) [1]: ").strip()
        if choice == "":
            choice = "1"

        if choice == "1":
            config.freq_mask = [3000, 5000, 7000, 9000, 11000, 13000, 15000, 17000]
            print(f"✅ Установлена стандартная маска: {config.freq_mask_str}")
            break

        elif choice == "2":
            try:
                f_min = float(input("Минимальная частота (МГц) [3000]: ") or "3000")
                f_max = float(input("Максимальная частота (МГц) [17000]: ") or "17000")
                step = float(input("Шаг (МГц) [2000]: ") or "2000")

                f_mask = []
                f = f_min
                while f <= f_max:
                    f_mask.append(f)
                    f += step
                config.freq_mask = f_mask
                print(f"✅ Установлена маска: {config.freq_mask_str}")
                break
            except:
                print("❌ Ошибка ввода. Используется стандартная маска")
                config.freq_mask = [3000, 5000, 7000, 9000, 11000, 13000, 15000, 17000]
                break

        elif choice == "3":
            print("Введите частоты через пробел (в МГц):")
            freqs_str = input().strip()
            try:
                freqs = [float(f) for f in freqs_str.split()]
                config.freq_mask = sorted(freqs)
                print(f"✅ Установлена пользовательская маска: {config.freq_mask_str}")
                break
            except:
                print("❌ Ошибка ввода. Используется стандартная маска")
                config.freq_mask = [3000, 5000, 7000, 9000, 11000, 13000, 15000, 17000]
                break

        elif choice == "4":
            config.freq_mask = []
            print("✅ Частотная маска не используется")
            break
        else:
            print("❌ Введите 1, 2, 3 или 4")

    return config


class RadioVisualizer:

    def __init__(self, dataset, config: VisualizationConfig):
        self.ds = dataset
        self.extractor = SliceExtractor(dataset)
        self.config = config

        if self.config.calibrate:
            if self.config.calibration_method == 'moon':
                print(f"\n🌙 Данные калиброваны по Луне: {self.config.calibration_date}")
            elif self.config.calibration_method == 'noise_gen':
                print(f"\n🔧 Данные калиброваны по ГШ: {self.config.calibration_date}")
            else:
                print(f"\n🔧 Данные калиброваны: {self.config.calibration_method}, {self.config.calibration_date}")
        else:
            print("\n⚠️  Данные НЕ калиброваны (сырые мощности)")

    def plot_spectra(self, save_path: Optional[str] = None):
        if not self.config.time_mask:
            print("ℹ️ Временная маска не задана, спектры не строятся")
            return

        print(f"\n📊 Построение спектров...")
        print(self.config.resolution_str)

        # ДИАГНОСТИКА
        print(f"\n   ДИАГНОСТИКА:")
        print(f"   ds.power shape: {self.ds.power.shape}")
        print(f"   ds.power min/max: {np.nanmin(self.ds.power.values):.2e} / {np.nanmax(self.ds.power.values):.2e}")
        print(f"   ds.time values: {self.ds.time.values[:5]}...")
        print(f"   Временная маска: {self.config.time_mask}")
        print(f"   Поляризация: {self.config.polarization}")

        fig, ax = plt.subplots(figsize=(18, 10))

        colors = plt.cm.viridis(np.linspace(0, 1, len(self.config.time_mask)))

        pols = [('left', '-', 'левая'), ('right', '--', 'правая')] \
               if self.config.polarization == 'both' \
               else [(self.config.polarization, '-', self.config.polarization)]

        legend_elements = []
        legend_labels = []

        for band in [1, 2, 3, 4, 5, 6, 7]:
            for i, t in enumerate(self.config.time_mask):
                for pol_name, line_style, pol_label in pols:
                    try:
                        spectrum = self.extractor.get_spectrum(
                            time_sec=t,
                            band=band,
                            polarization=pol_name,
                            use_useful_band=True,
                            kf=self.config.kf
                        )

                        if spectrum['n_valid'] > 0:
                            ax.plot(spectrum['frequencies'], spectrum['power'],
                                  color=colors[i],
                                  linestyle=line_style,
                                  linewidth=0.8,
                                  alpha=0.6)

                            label = f't={spectrum["time"]:.1f}с, {pol_label}'
                            if label not in legend_labels:
                                legend_labels.append(label)
                                legend_elements.append(
                                    plt.Line2D([0], [0],
                                             color=colors[i],
                                             linestyle=line_style,
                                             linewidth=2,
                                             label=label)
                                )
                    except Exception as e:
                        pass

        ax.set_xlabel('Частота (МГц)', fontsize=12)
        # ax.set_ylabel('Антенная температура (K)' if self.config.calibrate else 'Мощность', fontsize=12)
        # ax.set_title('Спектры всех каналов' + (' (калиброванные)' if self.config.calibrate else ' (сырые)'), fontsize=14)

        # Определяем подпись оси Y в зависимости от метода калибровки
        if self.config.calibrate:
            if self.config.calibration_method == 'moon':
                y_label = 'Яркостная температура (K)'
            elif self.config.calibration_method == 'noise_gen':
                y_label = 'Антенная температура (K)'
            else:
                y_label = 'Температура (K)'
        else:
            y_label = 'Мощность'

        ax.set_ylabel(y_label, fontsize=12)
        ax.set_title(f'Спектры всех каналов' + (' (калиброванные)' if self.config.calibrate else ' (сырые)'),
                     fontsize=14)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim(2900, 18000)

        ax.text(0.98, 0.98, self.config.resolution_str,
                transform=ax.transAxes, fontsize=10,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        for band in [1, 2, 3, 4, 5, 6, 7]:
            info = BAND_TABLE[band]
            ax.axvline(x=info.freq_min, color='gray', linestyle=':', alpha=0.3)
            ax.axvline(x=info.freq_max, color='gray', linestyle=':', alpha=0.3)

        if legend_elements:
            ax.legend(handles=legend_elements, loc='center left',
                     bbox_to_anchor=(1.02, 0.5), fontsize=9,
                     frameon=True, fancybox=True, shadow=True)

        plt.tight_layout()
        plt.subplots_adjust(right=0.75)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_scans(self, save_path: Optional[str] = None):
        if not self.config.freq_mask:
            print("ℹ️ Частотная маска не задана, сканы не строятся")
            return

        print(f"\n📈 Построение сканов...")
        print(self.config.resolution_str)

        fig, ax = plt.subplots(figsize=(18, 10))

        colors = plt.cm.plasma(np.linspace(0, 1, len(self.config.freq_mask)))

        pols = [('left', '-', 'левая'), ('right', '--', 'правая')] \
               if self.config.polarization == 'both' \
               else [(self.config.polarization, '-', self.config.polarization)]

        legend_elements = []
        legend_labels = []

        for i, freq in enumerate(self.config.freq_mask):
            target_band = None
            for band in [1, 2, 3, 4, 5, 6, 7]:
                info = BAND_TABLE[band]
                if info.freq_min <= freq <= info.freq_max:
                    target_band = band
                    break

            if target_band is None:
                print(f"  ⚠️  Частота {freq} МГц не попадает ни в один канал")
                continue

            for pol_name, line_style, pol_label in pols:
                try:
                    scan = self.extractor.get_scan(
                        frequency_mhz=freq,
                        band=target_band,
                        polarization=pol_name,
                        kt=self.config.kt
                    )

                    if scan['n_valid'] > 0:
                        ax.plot(scan['time'], scan['power'],
                              color=colors[i],
                              linestyle=line_style,
                              linewidth=1.0,
                              alpha=0.7)

                        label = f'{freq} МГц, {pol_label}'
                        if label not in legend_labels:
                            legend_labels.append(label)
                            legend_elements.append(
                                plt.Line2D([0], [0],
                                         color=colors[i],
                                         linestyle=line_style,
                                         linewidth=2,
                                         label=label)
                            )
                except Exception as e:
                    print(f"  ⚠️  Ошибка для частоты {freq}, {pol_name}: {e}")

        ax.set_xlabel('Время (сек)', fontsize=12)

        # Определяем подпись оси Y
        if self.config.calibrate:
            if self.config.calibration_method == 'moon':
                y_label = 'Яркостная температура (K)'
            elif self.config.calibration_method == 'noise_gen':
                y_label = 'Антенная температура (K)'
            else:
                y_label = 'Температура (K)'
        else:
            y_label = 'Мощность'

        ax.set_ylabel(y_label, fontsize=12)
        ax.set_title(f'Сканы для фиксированных частот' + (' (калиброванные)' if self.config.calibrate else ' (сырые)'),
                     fontsize=14)
        # ax.set_ylabel('Антенная температура (K)' if self.config.calibrate else 'Мощность', fontsize=12)
        # ax.set_title('Сканы для фиксированных частот' + (' (калиброванные)' if self.config.calibrate else ' (сырые)'), fontsize=14)
        # ax.set_yscale('log')
        ax.grid(True, alpha=0.3, linestyle='--')

        ax.text(0.98, 0.98, self.config.resolution_str,
                transform=ax.transAxes, fontsize=10,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        if legend_elements:
            ax.legend(handles=legend_elements, loc='center left',
                     bbox_to_anchor=(1.02, 0.5), fontsize=9,
                     frameon=True, fancybox=True, shadow=True)

        plt.tight_layout()
        plt.subplots_adjust(right=0.75)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_dynamic(self, band: int = 6, save_path: Optional[str] = None):
        """Строит динамический спектр"""
        print(f"\n🎨 Построение динамического спектра...")

        from region_selector import RegionSelector, FreqRange, TimeRange
        selector = RegionSelector(self.ds)

        region = selector.select_region(
            freq_range=FreqRange(2900, 18000),
            time_range=TimeRange(self.config.t_min, self.config.t_max),
            bands=[band],
            polarization=self.config.polarization if self.config.polarization != 'both' else 'left'
        )

        if not region['bin_slices']:
            print("❌ Нет данных")
            return

        start_bin, end_bin = region['bin_slices'][band]
        time_slice = region['time_slice']
        pol_idx = region['polarization'] or 0

        data = self.ds.power.isel(
            band=band,
            polarization=pol_idx,
            time=time_slice,
            bin=slice(start_bin, end_bin+1)
        )

        freqs = self.extractor.freq_calc.get_nyquist_frequencies(band)[start_bin:end_bin+1]
        times = self.ds.time.values[time_slice]

        fig, ax = plt.subplots(figsize=(14, 8))

        im = ax.pcolormesh(times, freqs, data.T.values,
                          shading='auto', cmap='viridis')

        ax.set_xlabel('Время (сек)', fontsize=12)
        ax.set_ylabel('Частота (МГц)', fontsize=12)

        # Определяем подпись colorbar
        if self.config.calibrate:
            if self.config.calibration_method == 'moon':
                cbar_label = 'Яркостная температура (K)'
            elif self.config.calibration_method == 'noise_gen':
                cbar_label = 'Антенная температура (K)'
            else:
                cbar_label = 'Температура (K)'
        else:
            cbar_label = 'Мощность'

        plt.colorbar(im, ax=ax, label=cbar_label)
        # ax.set_title(f'Динамический спектр, канал {band}' + (' (калиброванный)' if self.config.calibrate else ' (сырой)'), fontsize=14)
        #
        # plt.colorbar(im, ax=ax, label='Антенная температура (K)' if self.config.calibrate else 'Мощность')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_all(self, prefix: str = "viz"):
        """Строит спектры и сканы (динамический спектр только по запросу)"""
        self.config.print_info()

        if self.config.time_mask:
            self.plot_spectra(save_path=f"{prefix}_spectra.png")

        if self.config.freq_mask:
            self.plot_scans(save_path=f"{prefix}_scans.png")

        print("\n💡 Для построения динамического спектра используйте:")
        print("   viz.plot_dynamic(band=6)")


def main():
    measure_kind = '_3C84'
    primary_file = '2026-03-22_07+00'
    date = primary_file[:10].replace("-", "_", 2)
    data_path = Path(f"G:/Fast_acquisition_3_18/2026/Converted_data_3_18/{date}{measure_kind}_conv/{primary_file}.nc")

    calibration_storage = Path("G:/Fast_acquisition_3_18/2026/Calibration/Noise_gen")

    # ========== ШАГ 1: ПРОВЕРКА/ВЫЧИСЛЕНИЕ СДВИГА (без загрузки данных) ==========
    from compute_shift import ShiftCalculator
    shift_calc = ShiftCalculator()

    # Проверяем/вычисляем сдвиг, НЕ загружая основной датасет
    shift_info = shift_calc.ensure_shift_in_metadata(data_path, polarization='left')

    if shift_info and shift_info['shift_samples'] != 0:
        print(
            f"📡 Обнаружен сдвиг low диапазона: {shift_info['shift_samples']} отсч. ({shift_info['shift_seconds']:.3f} сек)")
        shift_samples = shift_info['shift_samples']
    else:
        shift_samples = 0
    # ========================================================================

    # ========== ШАГ 2: ЗАГРУЗКА ДАННЫХ С КАЛИБРОВКОЙ ==========
    loader = CalibratedDataLoader(calibration_storage, subtract_bg=True)
    ds = loader.load(data_path, interactive=True)
    # ============================================================

    # Сохраняем информацию о сдвиге в атрибуты ds
    if shift_samples != 0:
        ds.attrs['shift_samples'] = shift_samples
        ds.attrs['shift_seconds'] = shift_info['shift_seconds']

    # ... ДИАЛОГ КАЛИБРОВКИ И ПАРАМЕТРОВ ВИЗУАЛИЗАЦИИ ...
    config = VisualizationConfig.from_dataset(ds)
    config.calibrate = ds.attrs.get('calibrated', False)
    config.calibration_method = ds.attrs.get('calibration_method', 'noise_gen')
    config.calibration_date = ds.attrs.get('calibration_date', None)
    config.subtract_bg = ds.attrs.get('subtract_bg', True)

    config = get_user_input(config)

    # ========== ШАГ 3: ПРИМЕНЕНИЕ СДВИГА ПЕРЕД ВИЗУАЛИЗАЦИЕЙ ==========
    if shift_samples != 0:
        ds = shift_calc.apply_shift_to_dataset(ds, shift_samples)
    # ==================================================================

    viz = RadioVisualizer(ds, config)
    viz.plot_all(prefix="user_defined")

    answer = input("\nПостроить динамический спектр? (y/n) [n]: ").strip().lower()
    if answer == 'y':
        band = input("Номер канала (0-7) [6]: ").strip()
        band = int(band) if band else 6
        viz.plot_dynamic(band=band, save_path="user_defined_dynamic.png")


if __name__ == "__main__":
    main()
