"""
plotly_scan_spectra.py - интерактивные спектры и сканы в HTML формате (Plotly)
Поддерживает калибровку по ГШ и по Луне
"""
import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from pathlib import Path
import json

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from visualisation.data_loader import DataLoader
from visualisation.frequency_calculator import BAND_TABLE
from visualisation.slice_extractor import SliceExtractor
from visualisation.calibrated_loader import CalibratedDataLoader


class PlotlySpectraScanner:
    """
    Интерактивный построитель спектров и сканов с выводом в HTML (Plotly)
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

        # Формируем путь для сохранения рисунков
        self.save_dir = self._create_save_directory()
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Счётчики для инкремента
        self.spectra_counter = 0
        self.scans_counter = 0

        print(f"\n📁 HTML файлы будут сохраняться в:\n   {self.save_dir}")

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
        """Генерирует следующее имя для спектра (HTML)"""
        f_str = f"{int(freq_range[0])}-{int(freq_range[1])}"
        base_name = f"spectra_{f_str}"

        existing = []
        for f in self.save_dir.glob(f"{base_name}_*.html"):
            if f.stem.startswith(base_name):
                try:
                    num = int(f.stem.split('_')[-1])
                    existing.append(num)
                except:
                    pass

        next_num = max(existing) + 1 if existing else 1
        self.spectra_counter = next_num
        return self.save_dir / f"{base_name}_{next_num:03d}.html"

    def _get_next_scans_filename(self, time_range):
        """Генерирует следующее имя для скана (HTML)"""
        t_str = f"{int(time_range[0])}-{int(time_range[1])}"
        base_name = f"scans_{t_str}"

        existing = []
        for f in self.save_dir.glob(f"{base_name}_*.html"):
            if f.stem.startswith(base_name):
                try:
                    num = int(f.stem.split('_')[-1])
                    existing.append(num)
                except:
                    pass

        next_num = max(existing) + 1 if existing else 1
        self.scans_counter = next_num
        return self.save_dir / f"{base_name}_{next_num:03d}.html"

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

    def _ask_calibration_params(self, default_polarization='right'):
        """
        Запрашивает параметры калибровки у пользователя

        Параметры:
        ----------
        default_polarization : str
            Поляризация по умолчанию (из метаданных наблюдения)

        Returns:
        --------
        tuple
            (method, date, azimuth, polarization) или (None, None, None, None) если калибровка не выбрана
        """
        print("\n" + "=" * 60)
        print("ПАРАМЕТРЫ КАЛИБРОВКИ")
        print("=" * 60)

        calibrate = input("🔧 Применить калибровку? (y/n) [n]: ").strip().lower() == 'y'

        if not calibrate:
            return None, None, None, None

        while True:
            method = input("📡 Метод калибровки (noise_gen/moon) [noise_gen]: ").strip() or 'noise_gen'

            # Получаем доступные даты
            available_dates = self._get_available_dates(method)

            if not available_dates:
                print(f"❌ Нет доступных калибровок для метода {method}")
                retry = input("   Выбрать другой метод? (y/n) [y]: ").strip().lower()
                if retry != 'n':
                    continue
                else:
                    return None, None, None, None

            # Выбор даты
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

            # Для Луны запрашиваем азимут
            if method == 'moon':
                # Азимут по умолчанию из имени файла
                default_azimuth = self.data_path.stem[-3:] if len(self.data_path.stem) >= 3 else "+00"
                azimuth = input(f"📡 Азимут [{default_azimuth}]: ").strip()
                azimuth = azimuth if azimuth else default_azimuth
            else:
                azimuth = None

            # Поляризация по умолчанию из параметра
            pol_choices = ['left', 'right', 'both']
            pol_display = f"поляризация (left/right/both) [{default_polarization}]"
            polarization = input(f"📡 {pol_display}: ").strip().lower()
            if not polarization:
                polarization = default_polarization
            if polarization not in pol_choices:
                print(f"❌ Поляризация должна быть 'left', 'right' или 'both'")
                continue

            # Проверяем существование калибровки
            if self._check_calibration_exists(method, date, azimuth, polarization):
                return method, date, azimuth, polarization
            else:
                print(f"\n❌ Калибровка не найдена:")
                print(f"   Метод: {method}")
                print(f"   Дата: {date}")
                if azimuth:
                    print(f"   Азимут: {azimuth}")
                print(f"   Поляризация: {polarization}")

                retry = input("\n   Выбрать другие параметры? (y/n) [y]: ").strip().lower()
                if retry == 'n':
                    print("   Завершение работы...")
                    sys.exit(0)
                # иначе продолжаем цикл заново

    def _get_available_dates(self, method: str) -> list:
        """Возвращает список доступных дат калибровок"""
        import json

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


    def _check_calibration_exists(self, method: str, date: str, azimuth: str = None, polarization: str = None) -> bool:
        """
        Проверяет, существует ли калибровка для заданных параметров
        """
        import json

        if method == 'noise_gen':
            db_file = self.calibration_storage_path / "calibrations_db.json"
            if not db_file.exists():
                return False

            try:
                with open(db_file, 'r', encoding='utf-8') as f:
                    db = json.load(f)
                return date in db.get('calibrations', {})
            except:
                return False

        elif method == 'moon':
            cal_root = self.calibration_storage_path.parent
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

        # Загружаем данные БЕЗ калибровки, чтобы узнать структуру
        loader = DataLoader(memory_limit_gb=12)
        self.ds = loader.load(self.data_path)

        self.n_aver = self.ds.attrs.get('n_aver', 128)
        self.extractor = SliceExtractor(self.ds)

        t_max = float(self.ds.time.values[-1])
        self.original_time_range = (0, t_max)

        print(f"\n{'=' * 60}")
        print(f"ЗАГРУЗКА И ОБРАБОТКА ДАННЫХ")
        print(f"{'=' * 60}")
        print(f"n_aver = {self.n_aver}")
        print(f"Усреднение: kt={kt}, kf={kf}")
        print(f"⚠️  Данные загружены без калибровки")

    def plot_spectra_plotly(self, freq_range=None, show_fig=True):
        """Строит спектры в Plotly"""
        if freq_range is None:
            freq_range = self.original_freq_range

        is_calibrated = self.ds.attrs.get('calibrated', False)
        cal_method = self.ds.attrs.get('calibration_method', 'noise_gen')

        if is_calibrated:
            if cal_method == 'moon':
                y_label = 'Яркостная температура (K)'
            else:
                y_label = 'Антенная температура (K)'
        else:
            y_label = 'Мощность'

        print(f"\n📊 ПОСТРОЕНИЕ СПЕКТРОВ (Plotly)")
        print(f"   Частотный диапазон: {freq_range[0]:.0f} - {freq_range[1]:.0f} МГц")
        print(f"   Моментов времени: {len(self.time_mask)}")

        dt = float(self.ds.time.values[1] - self.ds.time.values[0])
        sample_freqs = self.calculate_own_frequencies(6)
        df_kf = sample_freqs[1] - sample_freqs[0]

        fig = go.Figure()

        colors = plt.cm.viridis(np.linspace(0, 1, len(self.time_mask)))
        colors_hex = [f'rgb({int(c[0] * 255)},{int(c[1] * 255)},{int(c[2] * 255)})' for c in colors]

        pol_styles = {
            'left': {'dash': 'solid', 'name': 'левая'},
            'right': {'dash': 'dash', 'name': 'правая'}
        }

        trace_count = 0

        for i, t in enumerate(self.time_mask):
            for pol_name, style in pol_styles.items():
                if self.polarization != 'both' and pol_name != self.polarization:
                    continue

                all_freqs = []
                all_power = []

                for band in self.bands:
                    try:
                        spectrum = self.get_spectrum_with_own_freqs(t, band, pol_name)

                        if spectrum['n_valid'] > 0:
                            freq_mask = (spectrum['frequencies'] >= freq_range[0]) & \
                                        (spectrum['frequencies'] <= freq_range[1])

                            if np.any(freq_mask):
                                all_freqs.extend(spectrum['frequencies'][freq_mask])
                                all_power.extend(spectrum['power'][freq_mask])
                    except Exception:
                        pass

                if all_freqs:
                    sort_idx = np.argsort(all_freqs)
                    freqs_plot = np.array(all_freqs)[sort_idx]
                    power_plot = np.array(all_power)[sort_idx]

                    fig.add_trace(go.Scatter(
                        x=freqs_plot,
                        y=power_plot,
                        mode='lines',
                        name=f't={spectrum["time"]:.1f}с, {style["name"]}',
                        line=dict(color=colors_hex[i], dash=style['dash'], width=1.5),
                        hovertemplate='<b>%{text}</b><br>Частота: %{x:.1f} МГц<br>' + y_label + ': %{y:.2e}<extra></extra>',
                        text=[f't={spectrum["time"]:.1f}с'] * len(freqs_plot)
                    ))
                    trace_count += 1

        print(f"   Добавлено трасс: {trace_count}")

        info_text = (f"Разрешение: {dt * self.kt * 1000:.1f} мс × {df_kf:.2f} МГц<br>"
                     f"kt={self.kt}, kf={self.kf}, n_aver={self.n_aver}")
        if is_calibrated:
            if cal_method == 'moon':
                info_text += f"<br>Калибровка: по Луне ({self.ds.attrs.get('calibration_date', '?')})"
            else:
                info_text += f"<br>Калибровка: по ГШ ({self.ds.attrs.get('calibration_date', '?')})"

        title_suffix = " (калиброванные)" if is_calibrated else " (сырые)"
        fig.update_layout(
            title={
                'text': f'Спектры всех каналов, {self.polarization} поляризация{title_suffix}',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 16}
            },
            xaxis_title='Частота (МГц)',
            yaxis_title=y_label,
            hovermode='x unified',
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=1.05,
                font=dict(size=10),
                bgcolor='rgba(255,255,255,0.8)',
                bordercolor='black',
                borderwidth=1
            ),
            annotations=[
                dict(
                    text=info_text,
                    xref="paper",
                    yref="paper",
                    x=0.98,
                    y=0.98,
                    showarrow=False,
                    font=dict(size=10),
                    bgcolor='rgba(255,255,255,0.8)',
                    bordercolor='black',
                    borderwidth=1,
                    align='left'
                )
            ],
            width=1200,
            height=700,
            margin=dict(l=80, r=200, t=100, b=80)
        )

        fig.update_xaxes(
            range=[freq_range[0], freq_range[1]],
            showline=True,
            linewidth=1.5,
            linecolor='black',
            mirror=True,
            gridcolor='lightgray',
            gridwidth=0.5,
            ticks="inside",
            ticklen=5,
            title_font=dict(size=14),
            tickfont=dict(size=11)
        )

        fig.update_yaxes(
            type='log',
            showline=True,
            linewidth=1.5,
            linecolor='black',
            mirror=True,
            gridcolor='lightgray',
            gridwidth=0.5,
            ticks="inside",
            ticklen=5,
            title_font=dict(size=14),
            tickfont=dict(size=11)
        )

        for band in self.bands:
            info = BAND_TABLE[band]
            if info.freq_min >= freq_range[0] and info.freq_min <= freq_range[1]:
                fig.add_vline(
                    x=info.freq_min,
                    line_dash="dot",
                    line_color="gray",
                    opacity=0.5,
                    line_width=1
                )
            if info.freq_max >= freq_range[0] and info.freq_max <= freq_range[1]:
                fig.add_vline(
                    x=info.freq_max,
                    line_dash="dot",
                    line_color="gray",
                    opacity=0.5,
                    line_width=1
                )

        if show_fig:
            fig.show()
        return fig

    def plot_scans_plotly(self, time_range=None, show_fig=True):
        """Строит сканы в Plotly"""
        if time_range is None:
            time_range = self.original_time_range

        is_calibrated = self.ds.attrs.get('calibrated', False)
        cal_method = self.ds.attrs.get('calibration_method', 'noise_gen')

        if is_calibrated:
            if cal_method == 'moon':
                y_label = 'Яркостная температура (K)'
            else:
                y_label = 'Антенная температура (K)'
        else:
            y_label = 'Мощность'

        print(f"\n📈 ПОСТРОЕНИЕ СКАНОВ (Plotly)")
        print(f"   Временной диапазон: {time_range[0]:.1f} - {time_range[1]:.1f} сек")
        print(f"   Частот в маске: {len(self.freq_mask)}")

        dt = float(self.ds.time.values[1] - self.ds.time.values[0])
        sample_freqs = self.calculate_own_frequencies(6)
        df_kf = sample_freqs[1] - sample_freqs[0]

        fig = go.Figure()

        colors = plt.cm.plasma(np.linspace(0, 1, len(self.freq_mask)))
        colors_hex = [f'rgb({int(c[0] * 255)},{int(c[1] * 255)},{int(c[2] * 255)})' for c in colors]

        pol_styles = {
            'left': {'dash': 'solid', 'name': 'левая'},
            'right': {'dash': 'dash', 'name': 'правая'}
        }

        trace_count = 0

        for i, freq in enumerate(self.freq_mask):
            target_band = None
            for band in self.bands:
                info = BAND_TABLE[band]
                if info.freq_min <= freq <= info.freq_max:
                    target_band = band
                    break

            if target_band is None:
                print(f"  ⚠️  Частота {freq} МГц не попадает ни в один канал")
                continue

            for pol_name, style in pol_styles.items():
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

                            fig.add_trace(go.Scatter(
                                x=time_plot,
                                y=power_plot,
                                mode='lines',
                                name=f'{freq} МГц, {style["name"]}',
                                line=dict(color=colors_hex[i], dash=style['dash'], width=1.5),
                                hovertemplate='<b>%{text}</b><br>Время: %{x:.2f} сек<br>' + y_label + ': %{y:.2e}<extra></extra>',
                                text=[f'{freq} МГц'] * len(time_plot)
                            ))
                            trace_count += 1
                except Exception as e:
                    pass

        print(f"   Добавлено трасс: {trace_count}")

        info_text = (f"Разрешение: {dt * self.kt * 1000:.1f} мс × {df_kf:.2f} МГц<br>"
                     f"kt={self.kt}, kf={self.kf}, n_aver={self.n_aver}")
        if is_calibrated:
            if cal_method == 'moon':
                info_text += f"<br>Калибровка: по Луне ({self.ds.attrs.get('calibration_date', '?')})"
            else:
                info_text += f"<br>Калибровка: по ГШ ({self.ds.attrs.get('calibration_date', '?')})"

        title_suffix = " (калиброванные)" if is_calibrated else " (сырые)"
        fig.update_layout(
            title={
                'text': f'Сканы для фиксированных частот, {self.polarization} поляризация{title_suffix}',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 16}
            },
            xaxis_title='Время (сек)',
            yaxis_title=y_label,
            hovermode='x unified',
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=1.05,
                font=dict(size=10),
                bgcolor='rgba(255,255,255,0.8)',
                bordercolor='black',
                borderwidth=1
            ),
            annotations=[
                dict(
                    text=info_text,
                    xref="paper",
                    yref="paper",
                    x=0.98,
                    y=0.98,
                    showarrow=False,
                    font=dict(size=10),
                    bgcolor='rgba(255,255,255,0.8)',
                    bordercolor='black',
                    borderwidth=1,
                    align='left'
                )
            ],
            width=1200,
            height=700,
            paper_bgcolor='rgba(165,225,225,0.5)',
            plot_bgcolor='rgba(90,150,60,0.25)',
            margin=dict(l=80, r=200, t=100, b=80)
        )

        fig.update_xaxes(
            range=[time_range[0], time_range[1]],
            showline=True,
            linewidth=1.5,
            linecolor='black',
            mirror=True,
            gridcolor='lightgray',
            gridwidth=0.5,
            ticks="inside",
            ticklen=5,
            title_font=dict(size=14),
            tickfont=dict(size=11)
        )

        fig.update_yaxes(
            # type='log',
            showline=True,
            linewidth=1.5,
            linecolor='black',
            mirror=True,
            gridcolor='lightgray',
            gridwidth=0.5,
            ticks="inside",
            ticklen=5,
            title_font=dict(size=14),
            tickfont=dict(size=11)
        )

        if show_fig:
            fig.show()
        return fig

    def interactive_session(self):
        """
        Интерактивная сессия с выбором масок и построением графиков
        """
        print("\n" + "=" * 60)
        print("ИНТЕРАКТИВНАЯ СЕССИЯ - СПЕКТРЫ И СКАНЫ (PLOTLY)")
        print("=" * 60)
        print(f"Исходный файл: {self.data_path}")
        print(f"Папка для HTML файлов: {self.save_dir}")

        # ============================================================
        # ШАГ 1: Загружаем маски (без загрузки данных)
        # ============================================================
        masks_path = Path(__file__).parent / "masks.json"
        try:
            with open(masks_path, 'r', encoding='utf-8') as f:
                masks = json.load(f)
            print(f"✅ Маски загружены из {masks_path.name}")
        except FileNotFoundError:
            print(f"❌ Файл {masks_path} не найден. Используются маски по умолчанию.")
            masks = {
                'freq_masks': {
                    '0': {
                        'values': [3000, 5000, 7000, 9000, 11000, 13000, 15000, 17000],
                        'comment': 'Стандартная маска через 2000 МГц'
                    }
                },
                'time_masks': {
                    '0': {
                        'values': [104.5, 209.0, 313.4, 417.9, 522.4, 626.9, 731.4, 835.8, 940.3],
                        'comment': 'Стандартная временная маска (9 точек)'
                    }
                }
            }

        # Выбор частотной маски
        print("\n📋 ДОСТУПНЫЕ ЧАСТОТНЫЕ МАСКИ:")
        freq_keys = sorted(masks['freq_masks'].keys(), key=int)
        for idx in freq_keys:
            data = masks['freq_masks'][idx]
            if 'values' in data:
                values_preview = str(data['values'][:5])[:-1] + ", ...]" if len(data['values']) > 5 else str(
                    data['values'])
                print(f"  {idx}: {values_preview}")
            elif data.get('type') == 'range':
                print(f"  {idx}: range {data['start']}-{data['stop']} step={data['step']}")
            comment = data.get('comment', '')
            if comment:
                print(f"     └─ {comment}")

        freq_choice = input("\nВыберите номер частотной маски [5]: ").strip() or "5"
        freq_data = masks['freq_masks'][freq_choice]

        if 'values' in freq_data:
            self.freq_mask = freq_data['values']
        elif freq_data.get('type') == 'range':
            self.freq_mask = list(range(freq_data['start'], freq_data['stop'], freq_data['step']))
        else:
            self.freq_mask = [3000, 5000, 7000, 9000, 11000, 13000, 15000, 17000]

        print(f"✅ Выбрана частотная маска: {len(self.freq_mask)} частот")
        print(f"   {self.freq_mask}")

        # Выбор временной маски
        print("\n📋 ДОСТУПНЫЕ ВРЕМЕННЫЕ МАСКИ:")
        time_keys = sorted(masks['time_masks'].keys(), key=int)
        for idx in time_keys:
            data = masks['time_masks'][idx]
            if 'values' in data:
                values_preview = str(data['values'][:5])[:-1] + ", ...]" if len(data['values']) > 5 else str(
                    data['values'])
                print(f"  {idx}: {values_preview}")
            elif data.get('type') == 'linear':
                params = data['params']
                print(f"  {idx}: linear {params}")
            comment = data.get('comment', '')
            if comment:
                print(f"     └─ {comment}")

        time_choice = input("\nВыберите номер временной маски [0]: ").strip() or "0"
        time_data = masks['time_masks'][time_choice]

        if 'values' in time_data:
            self.time_mask = time_data['values']
        elif time_data.get('type') == 'linear':
            params = time_data['params']
            t_max = 1044  # временно, будет обновлено после загрузки
            if 'offset' in params:
                self.time_mask = [t_max * (i + params['offset']) / params['n_points']
                                  for i in range(params['n_points'])]
            elif 'start' in params:
                self.time_mask = [params['start'] + i * params['step']
                                  for i in range(params['n_points'])]
        else:
            t_max = 1044
            self.time_mask = [t_max * j / 10 for j in range(1, 10)]

        print(f"✅ Выбрана временная маска: {len(self.time_mask)} моментов")
        print(f"   {[f'{t:.1f}' for t in self.time_mask]}")

        # ============================================================
        # ШАГ 2: Запрашиваем параметры обработки (kt, kf)
        # ============================================================
        print("\n⚙️ ПАРАМЕТРЫ ОБРАБОТКИ")
        print("(Enter - значение по умолчанию)")

        kt = input("kt (степень двойки) [16]: ").strip()
        kt = int(kt) if kt else 16

        kf = input("kf (степень двойки) [4]: ").strip()
        kf = int(kf) if kf else 4

        # ============================================================
        # ШАГ 3: Загружаем данные и определяем доступные поляризации
        # ============================================================
        self.load_and_process(kt=kt, kf=kf, polarization=None)

        # Определяем доступные поляризации из загруженных данных
        available_pols = list(self.ds.polarization.values)
        default_pol = available_pols[0] if available_pols else 'right'

        # Формируем строку с вариантами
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

        # ============================================================
        # ШАГ 4: Запрашиваем параметры калибровки
        # ============================================================
        method, date, azimuth, cal_pol = self._ask_calibration_params(self.polarization)

        if method is not None:
            self.apply_calibration_to_data(method, date, azimuth, cal_pol)
            self.polarization = cal_pol if cal_pol else self.polarization

        # Если выбрана калибровка с другой поляризацией, обновляем
        if cal_pol and cal_pol != self.polarization:
            self.polarization = cal_pol

        # Обновляем временную маску с реальным t_max
        if self.ds is not None:
            t_max_real = float(self.ds.time.values[-1])
            if time_choice == '0' and 'values' not in time_data:
                self.time_mask = [t_max_real * j / 10 for j in range(1, 10)]
                print(f"✅ Временная маска обновлена с учётом реального t_max={t_max_real:.1f} сек")

        # ============================================================
        # ШАГ 5: Интерактивный цикл построения графиков
        # ============================================================
        current_freq_range = self.original_freq_range
        current_time_range = self.original_time_range

        spectra_saved = 0
        scans_saved = 0

        while True:
            print(f"\n{'=' * 60}")
            print(f"ТЕКУЩИЕ ГРАНИЦЫ")
            print(f"{'=' * 60}")
            print(f"Спектры: частота {current_freq_range[0]:.0f} - {current_freq_range[1]:.0f} МГц")
            print(f"Сканы:   время {current_time_range[0]:.1f} - {current_time_range[1]:.1f} сек")
            print(f"Сохранено спектров: {spectra_saved}, сканов: {scans_saved}")

            print("\nДЕЙСТВИЯ:")
            print("  1 - построить спектры")
            print("  2 - построить сканы")
            print("  3 - изменить границы")
            print("  4 - вернуться к полному диапазону")
            print("  0 - выход")

            choice = input("Ваш выбор [1]: ").strip()

            if choice == '0':
                break

            elif choice == '2':
                # Построение сканов (показываем сразу)
                fig = self.plot_scans_plotly(time_range=current_time_range, show_fig=True)

                # Запрос на сохранение
                save_choice = input("\nСохранить этот график? (y/n) [n]: ").strip().lower()
                if save_choice == 'y':
                    save_path = self._get_next_scans_filename(current_time_range)
                    fig.write_html(str(save_path))
                    print(f"   ✅ Скан сохранён: {save_path.name}")
                    scans_saved += 1
                # else: ничего не делаем, график уже показан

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
                current_freq_range = self.original_freq_range
                current_time_range = self.original_time_range
                print("✅ Возврат к полному диапазону")

            else:  # choice == '1' или любой другой ввод
                # Построение спектров (показываем сразу)
                fig = self.plot_spectra_plotly(freq_range=current_freq_range, show_fig=True)

                # Запрос на сохранение
                save_choice = input("\nСохранить этот график? (y/n) [n]: ").strip().lower()
                if save_choice == 'y':
                    save_path = self._get_next_spectra_filename(current_freq_range)
                    fig.write_html(str(save_path))
                    print(f"   ✅ Спектр сохранён: {save_path.name}")
                    spectra_saved += 1
                # else: ничего не делаем, график уже показан

        # Итоговая информация
        print(f"\n{'=' * 60}")
        print(f"СЕССИЯ ЗАВЕРШЕНА")
        print(f"{'=' * 60}")
        print(f"Сохранено спектров: {spectra_saved}")
        print(f"Сохранено сканов: {scans_saved}")
        print(f"HTML файлы сохранены в:\n{self.save_dir}")
        print(f"{'=' * 60}")


if __name__ == "__main__":
    measure_kind = '_3C84'
    primary_file = '2026-03-22_05+08'
    date = primary_file[:10].replace("-", "_", 2)

    data_path = Path(f"G:/Fast_acquisition_3_18/2026/Converted_data_3_18/{date}{measure_kind}_conv/{primary_file}.nc")

    calibration_storage = Path("G:/Fast_acquisition_3_18/2026/Calibration/Noise_gen")
    session = PlotlySpectraScanner(data_path, calibration_storage_path=calibration_storage, subtract_bg=True)
    session.interactive_session()
