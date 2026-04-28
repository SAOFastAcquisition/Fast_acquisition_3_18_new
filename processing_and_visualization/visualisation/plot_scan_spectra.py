"""
plot_scan_spectra_interactive.py - интерактивные спектры и сканы с кэшированием графиков
Поддерживает калибровку по ГШ и по Луне
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

from data_loader import DataLoader
from frequency_calculator import BAND_TABLE
from slice_extractor import SliceExtractor
from calibrated_loader import CalibratedDataLoader


class SpectraScannerInteractive:
    """
    Интерактивный построитель спектров и сканов с кэшированием графиков
    Поддерживает калибровку по ГШ и по Луне
    """

    def __init__(self, data_path, calibration_storage_path=None, subtract_bg=True):
        """
        Параметры:
        ----------
        data_path : str или Path
            Путь к исходному файлу данных
        calibration_storage_path : Path, optional
            Путь к директории с calibrations_db.json (для калибровки)
        subtract_bg : bool
            Вычитать фон после калибровки
        """
        self.data_path = Path(data_path)
        self.calibration_storage_path = Path(calibration_storage_path) if calibration_storage_path else None
        self.subtract_bg = subtract_bg
        self.ds = None
        self.extractor = None
        self.n_aver = None
        self.bands = [1, 2, 3, 4, 5, 6, 7]
        self.calibration_method = None
        self.calibration_date = None

        # Параметры обработки
        self.kf = 4
        self.kt = 16
        self.polarization = 'right'

        # Маски (будут загружены)
        self.freq_mask = None
        self.time_mask = None

        # Исходные границы
        self.original_freq_range = (2900, 18000)
        self.original_time_range = None
        self.t_mask = None

        # Кэш для последнего построенного графика
        self.last_plot = {
            'type': None,
            'freq_range': None,
            'time_range': None,
            'fig': None,
            'ax': None
        }

        # Формируем путь для сохранения рисунков
        self.save_dir = self._create_save_directory()
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Счётчики для инкремента
        self.spectra_counter = 0
        self.scans_counter = 0

        print(f"\n📁 Рисунки будут сохраняться в:\n   {self.save_dir}")

    def _create_save_directory(self):
        """Создаёт путь для сохранения"""
        file_stem = self.data_path.stem
        parts = list(self.data_path.parts[:-1])

        new_parts = []
        for part in parts:
            if part == 'Converted_data_3_18':
                new_parts.append('Data_treatment_3_18')
            elif part.endswith('_conv'):
                new_parts.append(part.replace('_conv', '_treat'))
            else:
                new_parts.append(part)

        new_parts.append(file_stem)
        return Path(*new_parts)

    def _get_next_spectra_filename(self, freq_range):
        """Генерирует следующее имя для спектра"""
        f_str = f"{int(freq_range[0])}-{int(freq_range[1])}"
        base_name = f"spectra_{f_str}"

        existing = []
        for f in self.save_dir.glob(f"{base_name}_*.png"):
            if f.stem.startswith(base_name):
                try:
                    num = int(f.stem.split('_')[-1])
                    existing.append(num)
                except:
                    pass

        next_num = max(existing) + 1 if existing else 1
        self.spectra_counter = next_num
        return self.save_dir / f"{base_name}_{next_num:03d}.png"

    def _get_next_scans_filename(self, time_range):
        """Генерирует следующее имя для скана"""
        t_str = f"{int(time_range[0])}-{int(time_range[1])}"
        base_name = f"scans_{t_str}"

        existing = []
        for f in self.save_dir.glob(f"{base_name}_*.png"):
            if f.stem.startswith(base_name):
                try:
                    num = int(f.stem.split('_')[-1])
                    existing.append(num)
                except:
                    pass

        next_num = max(existing) + 1 if existing else 1
        self.scans_counter = next_num
        return self.save_dir / f"{base_name}_{next_num:03d}.png"

    def calculate_own_frequencies(self, band, kf=None):
        """Строит собственную частотную шкалу для канала"""
        if kf is None:
            kf = self.kf

        info = BAND_TABLE[band]

        f_min = info.freq_min
        fs = info.fs

        df = fs / 65536
        delta_f = df * self.n_aver * kf

        bandwidth = info.freq_max - info.freq_min
        n_bins = int(round(bandwidth / delta_f))

        j = np.arange(n_bins)
        freqs = f_min + (j + 0.5) * delta_f

        return freqs

    def get_spectrum_with_own_freqs(self, time_sec, band, polarization, kf=None):
        """Получает спектр с собственной частотной шкалой"""
        if kf is None:
            kf = self.kf

        spectrum = self.extractor.get_spectrum(
            time_sec=time_sec,
            band=band,
            polarization=polarization,
            use_useful_band=True,
            kf=kf
        )

        our_freqs = self.calculate_own_frequencies(band, kf)

        if len(our_freqs) != spectrum['n_bins']:
            min_bins = min(len(our_freqs), spectrum['n_bins'])
            our_freqs = our_freqs[:min_bins]
            spectrum['power'] = spectrum['power'][:min_bins]
            spectrum['n_bins'] = min_bins

        spectrum['frequencies'] = our_freqs
        return spectrum

    def _get_available_dates(self, method: str) -> list:
        """Возвращает список доступных дат калибровок"""
        if method == 'noise_gen':
            db_file = self.calibration_storage_path / "calibrations_db.json"
        elif method == 'moon':
            cal_root = self.calibration_storage_path.parent
            db_file = cal_root / "Moon_calibration" / "moon_calibrations_db.json"
        else:
            return []

        if not db_file.exists():
            return []

        try:
            with open(db_file, 'r', encoding='utf-8') as f:
                db = json.load(f)

            dates = []
            for key in db.get('calibrations', {}).keys():
                if method == 'moon' and key.startswith('moon_'):
                    date = key[5:]
                    dates.append(date)
                elif method == 'noise_gen' and '-' in key and len(key) == 10:
                    dates.append(key)

            return sorted(dates, reverse=True)
        except:
            return []

    def _ask_calibration_params(self, default_polarization='right'):
        """Запрашивает параметры калибровки у пользователя"""
        print("\n" + "="*60)
        print("ПАРАМЕТРЫ КАЛИБРОВКИ")
        print("="*60)

        calibrate = input("🔧 Применить калибровку? (y/n) [n]: ").strip().lower() == 'y'

        if not calibrate:
            return None, None, None, None

        while True:
            method = input("📡 Метод калибровки (noise_gen/moon) [noise_gen]: ").strip() or 'noise_gen'

            available_dates = self._get_available_dates(method)

            if not available_dates:
                print(f"❌ Нет доступных калибровок для метода {method}")
                retry = input("   Выбрать другой метод? (y/n) [y]: ").strip().lower()
                if retry != 'n':
                    continue
                else:
                    return None, None, None, None

            print(f"\n📋 Доступные даты калибровок ({method}):")
            for i, d in enumerate(available_dates, 1):
                print(f"   {i:2}. {d}")
            print(f"   0. Ввести другую дату")

            while True:
                try:
                    choice = input(f"\nВыберите дату (1-{len(available_dates)}) или 0 [1]: ").strip()

                    if choice == "" or choice == "1":
                        date = available_dates[0]
                        break
                    elif choice == "0":
                        date = input("Введите дату (ГГГГ-ММ-ДД): ").strip()
                        break
                    else:
                        idx = int(choice)
                        if 1 <= idx <= len(available_dates):
                            date = available_dates[idx - 1]
                            break
                        else:
                            print(f"❌ Введите число от 0 до {len(available_dates)}")
                except ValueError:
                    print("❌ Введите число")

            if method == 'moon':
                default_azimuth = self.data_path.stem[-3:] if len(self.data_path.stem) >= 3 else "+00"
                azimuth = input(f"📡 Азимут [{default_azimuth}]: ").strip()
                azimuth = azimuth if azimuth else default_azimuth
            else:
                azimuth = None

            pol_options = ['left', 'right', 'both']
            pol_display = f"поляризация (left/right/both) [{default_polarization}]"
            polarization = input(f"📡 {pol_display}: ").strip().lower()
            if not polarization:
                polarization = default_polarization
            if polarization not in pol_options:
                print(f"❌ Поляризация должна быть 'left', 'right' или 'both'")
                continue

            return method, date, azimuth, polarization

    def load_and_process(self, kt=16, kf=4, polarization=None):
        """
        Загружает данные (без калибровки) и устанавливает параметры
        """
        self.kt = kt
        self.kf = kf
        self.polarization = polarization

        # ========== ПРОВЕРКА/ВЫЧИСЛЕНИЕ СДВИГА ==========
        from compute_shift import ShiftCalculator
        shift_calc = ShiftCalculator()

        shift_info = shift_calc.ensure_shift_in_metadata(self.data_path, polarization='left')
        self.shift_samples = shift_info['shift_samples'] if shift_info else 0

        if self.shift_samples != 0:
            print(
                f"📡 Обнаружен сдвиг low диапазона: {self.shift_samples} отсч. ({shift_info['shift_seconds']:.3f} сек)")
        # =================================================

        # Загружаем сырые данные (без калибровки)
        loader = DataLoader(memory_limit_gb=12)
        self.ds = loader.load(self.data_path)
        self.n_aver = self.ds.attrs.get('n_aver', 128)
        self.extractor = SliceExtractor(self.ds)

        t_max = float(self.ds.time.values[-1])
        self.original_time_range = (0, t_max)

        self.t_mask = [t_max * j / 10 for j in range(1, 10)]

        print(f"\n{'=' * 60}")
        print(f"ЗАГРУЗКА И ОБРАБОТКА ДАННЫХ")
        print(f"{'=' * 60}")
        print(f"n_aver = {self.n_aver}")
        print(f"Усреднение: kt={kt}, kf={kf}")
        print(f"⚠️  Данные загружены без калибровки")

    def apply_calibration_to_data(self, method, date, azimuth=None, polarization=None):
        """Применяет калибровку к уже загруженным данным"""
        loader = CalibratedDataLoader(self.calibration_storage_path, subtract_bg=self.subtract_bg)

        self.ds = loader.apply_calibration_to_existing(
            self.ds,
            method=method,
            date=date,
            azimuth=azimuth,
            subtract_bg=self.subtract_bg
        )

        # ========== ПРИМЕНЕНИЕ СДВИГА ПОСЛЕ КАЛИБРОВКИ ==========
        if hasattr(self, 'shift_samples') and self.shift_samples != 0:
            from compute_shift import ShiftCalculator
            shift_calc = ShiftCalculator()
            self.ds = shift_calc.apply_shift_to_dataset(self.ds, self.shift_samples)
            print(f"   ✅ Применён сдвиг low диапазона: {self.shift_samples} отсч.")
        # =========================================================

        self.extractor = SliceExtractor(self.ds)

        print(f"\n{'=' * 60}")
        print(f"КАЛИБРОВКА ПРИМЕНЕНА")
        print(f"{'=' * 60}")
        if method == 'moon':
            print(f"Калибровка: по Луне ({date}), азимут {azimuth}")
            print(f"⚠️  Данные калиброваны (яркостная температура в K)")
        else:
            print(f"Калибровка: по ГШ ({date})")
            print(f"⚠️  Данные калиброваны (антенная температура в K)")

    def _create_spectra_plot(self, freq_range):
        """Создаёт график спектров (внутренний метод)"""
        dt = float(self.ds.time.values[1] - self.ds.time.values[0])
        sample_freqs = self.calculate_own_frequencies(6)
        df_kf = sample_freqs[1] - sample_freqs[0]

        is_calibrated = self.ds.attrs.get('calibrated', False)
        cal_method = self.ds.attrs.get('calibration_method', 'noise_gen')

        print(f"\n   _create_spectra_plot: начало")
        print(f"   t_mask: {self.t_mask}")
        print(f"   bands: {self.bands}")
        print(f"   polarization: {self.polarization}")

        fig, ax = plt.subplots(figsize=(18, 10))

        colors = plt.cm.viridis(np.linspace(0, 1, len(self.t_mask)))

        pol_styles = {
            'left': ('-', 'левая'),
            'right': ('--', 'правая')
        }

        legend_elements = []
        legend_labels = []
        trace_count = 0

        for band in self.bands:
            for i, t in enumerate(self.t_mask):
                for pol_name, (line_style, pol_label) in pol_styles.items():
                    if self.polarization != 'both' and pol_name != self.polarization:
                        continue

                    try:
                        spectrum = self.get_spectrum_with_own_freqs(t, band, pol_name)

                        print(f"      band={band}, t={t:.1f}, pol={pol_name}: n_valid={spectrum['n_valid']}")

                        if spectrum['n_valid'] > 0:
                            freq_mask = (spectrum['frequencies'] >= freq_range[0]) & \
                                        (spectrum['frequencies'] <= freq_range[1])

                            if np.any(freq_mask):
                                freqs_plot = spectrum['frequencies'][freq_mask]
                                power_plot = spectrum['power'][freq_mask]

                                print(f"         freqs_plot shape: {freqs_plot.shape}, min={np.nanmin(power_plot):.2e}")

                                ax.plot(freqs_plot, power_plot,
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
                                trace_count += 1
                    except Exception as e:
                        print(f"      Ошибка: {e}")

        print(f"   Всего добавлено трасс: {trace_count}")

        if trace_count == 0:
            print("   ⚠️ Нет данных для отображения!")
            ax.text(0.5, 0.5, 'Нет данных для отображения спектров',
                    ha='center', va='center', transform=ax.transAxes, fontsize=14)


        ax.set_xlabel('Частота (МГц)', fontsize=12)
        ax.set_ylabel("Мощность", fontsize=12)
        title_suffix = " (калиброванные)" if is_calibrated else " (сырые)"
        ax.set_title(f'Спектры всех каналов, {self.polarization} поляризация{title_suffix}', fontsize=14)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim(freq_range[0], freq_range[1])

        info_text = f'Разрешение: {dt*self.kt*1000:.1f} мс × {df_kf:.2f} МГц\nkt={self.kt}, kf={self.kf}, n_aver={self.n_aver}'
        if is_calibrated:
            if cal_method == 'moon':
                info_text += f'\nКалибровка: по Луне ({self.ds.attrs.get("calibration_date", "?")})'
            else:
                info_text += f'\nКалибровка: по ГШ ({self.ds.attrs.get("calibration_date", "?")})'

        ax.text(0.98, 0.98, info_text,
                transform=ax.transAxes,
                fontsize=10,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        for band in self.bands:
            info = BAND_TABLE[band]
            if info.freq_min >= freq_range[0] and info.freq_min <= freq_range[1]:
                ax.axvline(x=info.freq_min, color='gray', linestyle=':', alpha=0.3)
            if info.freq_max >= freq_range[0] and info.freq_max <= freq_range[1]:
                ax.axvline(x=info.freq_max, color='gray', linestyle=':', alpha=0.3)

        if legend_elements:
            ax.legend(handles=legend_elements, loc='center left',
                     bbox_to_anchor=(1.02, 0.5),
                     fontsize=9, frameon=True, fancybox=True, shadow=True)

        plt.tight_layout()
        plt.subplots_adjust(right=0.75)

        return fig, ax

    def _create_scans_plot(self, time_range):
        """Создаёт график сканов (внутренний метод)"""
        dt = float(self.ds.time.values[1] - self.ds.time.values[0])
        sample_freqs = self.calculate_own_frequencies(6)
        df_kf = sample_freqs[1] - sample_freqs[0]

        is_calibrated = self.ds.attrs.get('calibrated', False)
        cal_method = self.ds.attrs.get('calibration_method', 'noise_gen')

        if is_calibrated:
            if cal_method == 'moon':
                y_label = 'Яркостная температура (K)'
            else:
                y_label = 'Антенная температура (K)'
        else:
            y_label = 'Мощность'

        f_mask = self.freq_mask

        fig, ax = plt.subplots(figsize=(18, 10))

        colors = plt.cm.plasma(np.linspace(0, 1, len(f_mask)))

        pol_styles = {
            'left': ('-', 'левая'),
            'right': ('--', 'правая')
        }

        legend_elements = []
        legend_labels = []

        for i, freq in enumerate(f_mask):
            target_band = None
            for band in self.bands:
                info = BAND_TABLE[band]
                if info.freq_min <= freq <= info.freq_max:
                    target_band = band
                    break

            if target_band is None:
                print(f"  ⚠️  Частота {freq} МГц не попадает ни в один канал")
                continue

            for pol_name, (line_style, pol_label) in pol_styles.items():
                if self.polarization != 'both' and pol_name != self.polarization:
                    continue

                try:
                    scan = self.extractor.get_scan(
                        frequency_mhz=freq,
                        band=target_band,
                        polarization=pol_name,
                        kt=self.kt
                    )

                    if scan['n_valid'] > 0:
                        time_mask = (scan['time'] >= time_range[0]) & \
                                   (scan['time'] <= time_range[1])

                        if np.any(time_mask):
                            time_plot = scan['time'][time_mask]
                            power_plot = scan['power'][time_mask]

                            ax.plot(time_plot, power_plot,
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
        ax.set_ylabel(y_label, fontsize=12)
        title_suffix = " (калиброванные)" if is_calibrated else " (сырые)"
        ax.set_title(f'Сканы для фиксированных частот, {self.polarization} поляризация{title_suffix}', fontsize=14)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim(time_range[0], time_range[1])

        info_text = f'Разрешение: {dt*self.kt*1000:.1f} мс × {df_kf:.2f} МГц\nkt={self.kt}, kf={self.kf}, n_aver={self.n_aver}'
        if is_calibrated:
            if cal_method == 'moon':
                info_text += f'\nКалибровка: по Луне ({self.ds.attrs.get("calibration_date", "?")})'
            else:
                info_text += f'\nКалибровка: по ГШ ({self.ds.attrs.get("calibration_date", "?")})'

        ax.text(0.98, 0.98, info_text,
                transform=ax.transAxes,
                fontsize=10,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        if legend_elements:
            ax.legend(handles=legend_elements, loc='center left',
                     bbox_to_anchor=(1.02, 0.5),
                     fontsize=9, frameon=True, fancybox=True, shadow=True)

        plt.tight_layout()
        plt.subplots_adjust(right=0.75)

        return fig, ax

    def plot_spectra(self, freq_range=None, show_plot=True):
        """
        Публичный метод для построения спектров
        """
        if freq_range is None:
            freq_range = self.original_freq_range

        print(f"\n📊 ПОСТРОЕНИЕ СПЕКТРОВ")
        print(f"   Частотный диапазон: {freq_range[0]:.0f} - {freq_range[1]:.0f} МГц")

        # Создаём график
        fig, ax = self._create_spectra_plot(freq_range)

        # Сохраняем в кэш
        if self.last_plot['fig'] is not None:
            plt.close(self.last_plot['fig'])

        self.last_plot = {
            'type': 'spectra',
            'freq_range': freq_range,
            'time_range': None,
            'fig': fig,
            'ax': ax
        }

        if show_plot:
            plt.show()
        else:
            plt.close(fig)

        return fig, ax

    def plot_scans(self, time_range=None, show_plot=True):
        """Публичный метод для построения сканов"""
        if time_range is None:
            time_range = self.original_time_range

        print(f"\n📈 ПОСТРОЕНИЕ СКАНОВ")
        print(f"   Временной диапазон: {time_range[0]:.1f} - {time_range[1]:.1f} сек")
        print(f"   Частотная маска: {len(self.freq_mask)} частот")

        fig, ax = self._create_scans_plot(time_range)

        if self.last_plot['fig'] is not None:
            plt.close(self.last_plot['fig'])

        self.last_plot = {
            'type': 'scans',
            'freq_range': None,
            'time_range': time_range,
            'fig': fig,
            'ax': ax
        }

        if show_plot:
            plt.show()
        else:
            plt.close(fig)

        return fig, ax

    def save_last_plot(self):
        """Сохраняет последний построенный график"""
        if self.last_plot['fig'] is None:
            print("❌ Нет графика для сохранения")
            return None

        if self.last_plot['type'] == 'spectra':
            save_path = self._get_next_spectra_filename(self.last_plot['freq_range'])
            self.last_plot['fig'].savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"   ✅ Спектр сохранён: {save_path.name}")
            return save_path

        elif self.last_plot['type'] == 'scans':
            save_path = self._get_next_scans_filename(self.last_plot['time_range'])
            self.last_plot['fig'].savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"   ✅ Скан сохранён: {save_path.name}")
            return save_path

    def interactive_session(self):
        """Интерактивная сессия с сохранением"""
        print("\n" + "=" * 60)
        print("ИНТЕРАКТИВНАЯ СЕССИЯ - СПЕКТРЫ И СКАНЫ")
        print("=" * 60)
        print(f"Исходный файл: {self.data_path}")
        print(f"Папка для рисунков: {self.save_dir}")

        # Загружаем маски
        masks_path = Path(__file__).parent / "masks.json"
        try:
            with open(masks_path, 'r', encoding='utf-8') as f:
                masks = json.load(f)
            print(f"✅ Маски загружены из {masks_path.name}")
        except FileNotFoundError:
            print(f"❌ Файл {masks_path} не найден. Используются маски по умолчанию.")
            masks = {
                'freq_masks': {'0': {'values': [3000, 5000, 7000, 9000, 11000, 13000, 15000, 17000]}},
                'time_masks': {'0': {'values': [104.5, 209.0, 313.4, 417.9, 522.4, 626.9, 731.4, 835.8, 940.3]}}
            }

        # Выбор частотной маски
        print("\n📋 ДОСТУПНЫЕ ЧАСТОТНЫЕ МАСКИ:")
        freq_keys = sorted(masks['freq_masks'].keys(), key=int)
        for idx in freq_keys:
            data = masks['freq_masks'][idx]
            if 'values' in data:
                values = data[
                    'values'] if 'values' in data else f"range: {data['start']}-{data['stop']} step={data['step']}"
            else:
                values = f"range: {data['start']}-{data['stop']} step={data['step']}"
            comment = data.get('comment', '')
            print(f"  {idx}: {values}")
            if comment:
                print(f"     └─ {comment}")

        freq_choice = input("\nВыберите номер частотной маски [5]: ").strip() or "5"
        freq_data = masks['freq_masks'][freq_choice]

        if 'values' in freq_data:
            self.freq_mask = freq_data['values']
        elif freq_data.get('type') == 'range':
            self.freq_mask = list(range(freq_data['start'], freq_data['stop'], freq_data['step']))

        print(f"✅ Выбрана частотная маска: {len(self.freq_mask)} частот")
        print(f"   {self.freq_mask}")

        # Выбор временной маски
        print("\n📋 ДОСТУПНЫЕ ВРЕМЕННЫЕ МАСКИ:")
        time_keys = sorted(masks['time_masks'].keys(), key=int)
        for idx in time_keys:
            data = masks['time_masks'][idx]
            if 'values' in data:
                values = data['values']
            elif data.get('type') == 'linear':
                params = data['params']
                values = f"linear: {params}"
            else:
                values = "неизвестный формат"
            comment = data.get('comment', '')
            print(f"  {idx}: {values}")
            if comment:
                print(f"     └─ {comment}")

        time_choice = input("\nВыберите номер временной маски [0]: ").strip() or "0"
        time_data = masks['time_masks'][time_choice]

        t_max = 1044  # временно, будет обновлено после загрузки

        if 'values' in time_data:
            self.time_mask = time_data['values']
        elif time_data.get('type') == 'linear':
            params = time_data['params']
            if 'offset' in params:
                self.time_mask = [t_max * (i + params['offset']) / params['n_points']
                                  for i in range(params['n_points'])]
            elif 'start' in params:
                self.time_mask = [params['start'] + i * params['step']
                                  for i in range(params['n_points'])]
        else:
            self.time_mask = [t_max * j / 10 for j in range(1, 10)]

        print(f"✅ Выбрана временная маска: {len(self.time_mask)} моментов")
        print(f"   {[f'{t:.1f}' for t in self.time_mask]}")

        # Запрашиваем параметры обработки
        print("\n⚙️ ПАРАМЕТРЫ ОБРАБОТКИ")
        print("(Enter - значение по умолчанию)")

        kt = input("kt (степень двойки) [16]: ").strip()
        kt = int(kt) if kt else 16

        kf = input("kf (степень двойки) [4]: ").strip()
        kf = int(kf) if kf else 4

        # Загружаем данные без калибровки
        self.load_and_process(kt=kt, kf=kf, polarization=None)

        # Определяем доступные поляризации из загруженных данных
        available_pols = list(self.ds.polarization.values)
        default_pol = available_pols[0] if available_pols else 'right'

        pol_options = []
        if 'left' in available_pols:
            pol_options.append('left')
        if 'right' in available_pols:
            pol_options.append('right')
        if len(pol_options) == 2:
            pol_options.append('both')

        pol_prompt = f"поляризация ({'/'.join(pol_options)}) [{default_pol}]"
        pol = input(f"{pol_prompt}: ").strip().lower()
        if not pol:
            pol = default_pol
        if pol not in pol_options:
            print(f"❌ Поляризация должна быть из {pol_options}, используется {default_pol}")
            pol = default_pol

        self.polarization = pol

        # Запрашиваем параметры калибровки
        method, date, azimuth, cal_pol = self._ask_calibration_params(self.polarization)

        if method is not None:
            self.apply_calibration_to_data(method, date, azimuth, cal_pol)
            self.polarization = cal_pol if cal_pol else self.polarization

        # Обновляем временную маску с реальным t_max
        if self.ds is not None:
            t_max_real = float(self.ds.time.values[-1])
            if time_choice == '0' and 'values' not in time_data:
                self.time_mask = [t_max_real * j / 10 for j in range(1, 10)]
                print(f"✅ Временная маска обновлена с учётом реального t_max={t_max_real:.1f} сек")

        # Устанавливаем временную маску для спектров
        self.t_mask = self.time_mask
        print(f"✅ Временная маска для спектров обновлена")

        # Текущие границы
        current_freq_range = self.original_freq_range
        current_time_range = self.original_time_range

        spectra_saved = 0
        scans_saved = 0
        auto_save = False

        while True:
            print(f"\n{'=' * 60}")
            print(f"ТЕКУЩИЕ ГРАНИЦЫ")
            print(f"{'=' * 60}")
            print(f"Спектры: частота {current_freq_range[0]:.0f} - {current_freq_range[1]:.0f} МГц")
            print(f"Сканы:   время {current_time_range[0]:.1f} - {current_time_range[1]:.1f} сек")
            print(f"Автосохранение: {'вкл' if auto_save else 'выкл'}")
            print(f"Сохранено спектров: {spectra_saved}, сканов: {scans_saved}")

            print("\nДЕЙСТВИЯ:")
            print("  1 - построить спектры")
            print("  2 - построить сканы")
            print("  3 - изменить границы")
            print("  4 - переключить автосохранение")
            print("  5 - вернуться к полному диапазону")
            print("  s - сохранить последний график")
            print("  0 - выход")

            choice = input("Ваш выбор [1]: ").strip()

            if choice == '0':
                break

            elif choice == '2':
                # Построение сканов
                self.plot_scans(time_range=current_time_range, show_plot=True)
                if auto_save:
                    self.save_last_plot()
                    scans_saved += 1

            elif choice == '3':
                # Изменение границ
                print("\nВведите новые границы (0 - полный диапазон, Enter - оставить текущее):")

                new_f_min = input(f"Частота min [{current_freq_range[0]:.0f}]: ").strip()
                if new_f_min == '0':
                    new_f_min = self.original_freq_range[0]
                elif new_f_min:
                    new_f_min = float(new_f_min)
                else:
                    new_f_min = current_freq_range[0]

                new_f_max = input(f"Частота max [{current_freq_range[1]:.0f}]: ").strip()
                if new_f_max == '0':
                    new_f_max = self.original_freq_range[1]
                elif new_f_max:
                    new_f_max = float(new_f_max)
                else:
                    new_f_max = current_freq_range[1]

                new_t_min = input(f"Время min [{current_time_range[0]:.1f}]: ").strip()
                if new_t_min == '0':
                    new_t_min = self.original_time_range[0]
                elif new_t_min:
                    new_t_min = float(new_t_min)
                else:
                    new_t_min = current_time_range[0]

                new_t_max = input(f"Время max [{current_time_range[1]:.1f}]: ").strip()
                if new_t_max == '0':
                    new_t_max = self.original_time_range[1]
                elif new_t_max:
                    new_t_max = float(new_t_max)
                else:
                    new_t_max = current_time_range[1]

                if new_f_min < new_f_max and new_t_min < new_t_max:
                    current_freq_range = (new_f_min, new_f_max)
                    current_time_range = (new_t_min, new_t_max)
                    print("✅ Границы обновлены")
                else:
                    print("❌ Некорректные границы")

            elif choice == '4':
                auto_save = not auto_save
                print(f"✅ Автосохранение {'включено' if auto_save else 'выключено'}")

            elif choice == '5':
                current_freq_range = self.original_freq_range
                current_time_range = self.original_time_range
                print("✅ Возврат к полному диапазону")

            elif choice == 's':
                # Сохранение последнего графика
                if self.last_plot['fig'] is not None:
                    self.save_last_plot()
                    if self.last_plot['type'] == 'spectra':
                        spectra_saved += 1
                    else:
                        scans_saved += 1
                else:
                    print("❌ Сначала постройте график")

            else:  # '1' или любой другой ввод
                # Построение спектров
                self.plot_spectra(freq_range=current_freq_range, show_plot=True)
                if auto_save:
                    self.save_last_plot()
                    spectra_saved += 1

        # Итоговая информация
        print(f"\n{'=' * 60}")
        print(f"СЕССИЯ ЗАВЕРШЕНА")
        print(f"{'=' * 60}")
        print(f"Сохранено спектров: {spectra_saved}")
        print(f"Сохранено сканов: {scans_saved}")
        print(f"Файлы сохранены в:\n{self.save_dir}")
        print(f"{'=' * 60}")


if __name__ == "__main__":
    measure_kind = 'sun'
    primary_file = '2026-03-22_02+20'
    date = primary_file[:10].replace("-", "_", 2)
    # Загружаем данные
    data_path = Path(f"G:/Fast_acquisition_3_18/2026/Converted_data_3_18/{date}{measure_kind}_conv/{primary_file}.nc")

    calibration_storage = Path("G:/Fast_acquisition_3_18/2026/Calibration/Noise_gen")
    session = SpectraScannerInteractive(data_path, calibration_storage_path=calibration_storage, subtract_bg=True)
    session.interactive_session()

