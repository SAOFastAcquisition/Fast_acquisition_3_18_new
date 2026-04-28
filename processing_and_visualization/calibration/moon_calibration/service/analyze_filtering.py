"""
analyze_filtering.py - анализ влияния фильтрации на сканы Луны
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import savgol_filter, filtfilt
from scipy.ndimage import median_filter

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "visualisation"))

from data_loader import DataLoader
from slice_extractor import SliceExtractor
from frequency_calculator import BAND_TABLE


class MafFilter:
    """
    Moving Average Filter (рекурсивный)
    """
    def __init__(self, x):
        self.x = x

    def maf_iir(self, m=2):
        """
        Рекурсивный MAF фильтр
        Параметры:
        m : int
            окно усреднения
        """
        # Рекурсивная форма: y[n] = y[n-1] + (x[n] - x[n-m])/m
        a = [1, -1]
        b = np.zeros(m)
        b[0] = 1
        b[-1] = -1
        # Применяем filtfilt для двусторонней фильтрации
        return filtfilt(b, a, self.x) / m


class MoonScanAnalyzer:
    """Анализ сканов Луны с различными фильтрами"""

    def __init__(self, data_path: Path):
        self.data_path = data_path
        self.ds = None
        self.extractor = None
        self.band = 2  # канал 2 (5200-6500 МГц)
        self.info = BAND_TABLE[self.band]

        # Частоты для анализа
        self.freqs = list(range(5250, 6451, 100))

        print(f"\n{'='*60}")
        print(f"АНАЛИЗ СКАНОВ ЛУНЫ")
        print(f"{'='*60}")
        print(f"Файл: {data_path.name}")
        print(f"Канал {self.band}: {self.info.name}")
        print(f"Частоты: {self.freqs[0]} - {self.freqs[-1]} МГц, {len(self.freqs)} шт")

    def load_data(self):
        """Загружает данные"""
        loader = DataLoader(memory_limit_gb=12)
        self.ds = loader.load(self.data_path)
        self.extractor = SliceExtractor(self.ds)
        print(f"✅ Данные загружены, n_aver={self.ds.attrs.get('n_aver', 128)}")

    def get_scan(self, freq_mhz: float, polarization: str = 'left', kt: int = 32):
        """Получает скан для заданной частоты с усреднением по времени"""
        if not (self.info.freq_min <= freq_mhz <= self.info.freq_max):
            return None

        return self.extractor.get_scan(
            frequency_mhz=freq_mhz,
            band=self.band,
            polarization=polarization,
            kt=kt
        )

    def apply_filters(self, data: np.ndarray) -> dict:
        """Применяет различные фильтры к данным"""
        from scipy.signal import savgol_filter, filtfilt

        results = {}

        data_clean = data.copy()
        data_clean = np.nan_to_num(data_clean, nan=0.0)

        results['original'] = data_clean.copy()

        # 1. Медианный фильтр
        for window in [5, 11, 21, 31]:
            if window < len(data_clean):
                results[f'median_{window}'] = median_filter(data_clean, size=window)

        # 2. Savitzky-Golay
        savgol_params = [(11, 3), (21, 3), (31, 3)]
        for wl, order in savgol_params:
            if wl < len(data_clean) and wl % 2 == 1:
                try:
                    results[f'savgol_{wl}_{order}'] = savgol_filter(data_clean, window_length=wl, polyorder=order)
                except:
                    pass

        # 3. Скользящее среднее (FIR через filtfilt)
        for m in [5, 11, 21, 31, 51, 71, 81, 101]:
            if m < len(data_clean):
                b = np.ones(m) / m
                try:
                    results[f'ma_{m}'] = filtfilt(b, [1.0], data_clean)
                except:
                    pass

        # 4. MAF IIR (рекурсивный)
        def maf_iir_simple(d, m):
            y = np.zeros_like(d)
            for i in range(len(d)):
                if i == 0:
                    y[i] = d[i] / m
                elif i < m:
                    y[i] = y[i - 1] + d[i] / m
                else:
                    y[i] = y[i - 1] + (d[i] - d[i - m]) / m
            return y

        def maf_iir_filtfilt(d, m):
            y_forward = maf_iir_simple(d, m)
            y_backward = maf_iir_simple(d[::-1], m)[::-1]
            return (y_forward + y_backward) / 2

        for m in [81]:
            if m < len(data_clean):
                try:
                    results[f'maf_iir_{m}'] = maf_iir_filtfilt(data_clean, m)
                except Exception as e:
                    print(f"    Ошибка MAF IIR (m={m}): {e}")

        return results

    class MafFilter:
        """
        Moving Average Filter (рекурсивный)
        """

        def __init__(self, x):
            self.x = x

        def maf_iir(self, m=2):
            """
            Рекурсивный MAF фильтр (односторонний)
            y[n] = y[n-1] + (x[n] - x[n-m])/m
            """
            y = np.zeros_like(self.x)
            for i in range(len(self.x)):
                if i == 0:
                    y[i] = self.x[i] / m
                elif i < m:
                    y[i] = y[i - 1] + self.x[i] / m
                else:
                    y[i] = y[i - 1] + (self.x[i] - self.x[i - m]) / m
            return y

        def maf_iir_filtfilt(self, m=2):
            """
            Рекурсивный MAF фильтр с двусторонним применением
            """
            y_forward = self.maf_iir(m)
            y_backward = self.maf_iir(m)[::-1]
            return (y_forward + y_backward) / 2

    def find_response_features(self, time: np.ndarray, data: np.ndarray) -> dict:
        """Находит характеристики отклика"""
        n = len(data)
        bg_start = np.median(data[:int(n*0.2)])
        bg_end = np.median(data[-int(n*0.2):])
        bg_level = (bg_start + bg_end) / 2

        data_bg_subtracted = data - bg_level
        max_idx = np.argmax(data_bg_subtracted)
        max_value = data_bg_subtracted[max_idx]
        max_time = time[max_idx]

        # Полуширина на половине максимума
        half_max = max_value / 2
        above_half = data_bg_subtracted >= half_max
        if np.any(above_half):
            indices = np.where(above_half)[0]
            half_width = (time[indices[-1]] - time[indices[0]]) / 2
        else:
            half_width = 0

        # SNR
        noise_std = np.std(data[:int(n*0.2)])
        snr = max_value / noise_std if noise_std > 0 else 0

        return {
            'bg_level': bg_level,
            'max_value': max_value,
            'max_time': max_time,
            'half_width': half_width,
            'snr': snr
        }

    def analyze_all(self, polarization: str = 'left', kt: int = 32):
        """Анализирует все частоты с усреднением по времени"""
        self.load_data()

        print(f"\n📊 Анализ для поляризации: {polarization}, kt={kt}")
        print(f"{'=' * 60}")

        # Показываем несколько частот для сравнения
        freqs_to_plot = self.freqs[:6]

        n_cols = 2
        n_rows = (len(freqs_to_plot) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes]

        all_features = {}

        dt = float(self.ds.time.values[1] - self.ds.time.values[0])
        print(f"  Исходное разрешение: {dt * 1000:.3f} мс")
        print(f"  После усреднения (kt={kt}): {dt * kt * 1000:.1f} мс")

        for idx, freq in enumerate(freqs_to_plot):
            print(f"  Частота {freq} МГц...")

            scan = self.get_scan(freq, polarization, kt=kt)
            if scan is None:
                axes[idx].text(0.5, 0.5, f'{freq} МГц\n(вне диапазона)',
                               ha='center', va='center')
                axes[idx].set_xlabel('Время (сек)')
                axes[idx].set_ylabel('Мощность')
                continue

            time = scan['time']
            power = scan['power']

            if np.any(~np.isfinite(power)):
                power = np.nan_to_num(power, nan=0.0)

            filtered = self.apply_filters(power)

            ax = axes[idx]

            # Исходный сигнал
            ax.plot(time, filtered['original'], 'b-', linewidth=0.5, alpha=0.3, label='Исходный')

            # # Медианный фильтр (окно 11, для сравнения)
            # if 'median_11' in filtered:
            #     ax.plot(time, filtered['median_11'], 'g-', linewidth=1.0, alpha=0.5, label='Медианный (11)')

            # MAF IIR (81)
            if 'maf_iir_81' in filtered:
                ax.plot(time, filtered['maf_iir_81'], 'r-', linewidth=1.8, label='MAF IIR (81)')

            # MA FIR (81) для сравнения
            if 'ma_81' in filtered:
                ax.plot(time, filtered['ma_81'], 'b--', linewidth=1.5, alpha=0.7, label='MA FIR (81)')

            # # MAF (скользящее среднее) - окно 81
            # if 'ma_81' in filtered:
            #     ax.plot(time, filtered['ma_81'], 'r-', linewidth=1.8, label='MA (81)')
            # elif 'ma_71' in filtered:
            #     ax.plot(time, filtered['ma_71'], 'r-', linewidth=1.8, label='MA (71)')
            # elif 'ma_101' in filtered:
            #     ax.plot(time, filtered['ma_101'], 'r-', linewidth=1.8, label='MA (101)')

            features = self.find_response_features(time, filtered['original'])
            all_features[freq] = features

            ax.axhline(y=features['bg_level'], color='gray', linestyle='--', alpha=0.5)
            ax.axvline(x=features['max_time'], color='gray', linestyle=':', alpha=0.5)

            ax.set_title(f'{freq} МГц\nSNR={features["snr"]:.1f}')
            ax.set_xlabel('Время (сек)')
            ax.set_ylabel('Мощность')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8, loc='upper right')

        for idx in range(len(freqs_to_plot), len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()
        save_path = self.data_path.parent / f"filter_compare_{polarization}_kt{kt}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        print(f"\n✅ График сохранён: {save_path}")

        # Сводка
        print(f"\n{'=' * 60}")
        print(f"СВОДКА ДЛЯ {polarization.upper()}, kt={kt}")
        print(f"{'=' * 60}")
        print(f"{'Частота':>8} | {'SNR':>8} | {'Пик':>12} | {'Ширина':>8} | {'Время пика':>10}")
        print("-" * 55)
        for freq, feat in all_features.items():
            print(
                f"{freq:8} | {feat['snr']:8.1f} | {feat['max_value']:12.2e} | {feat['half_width']:8.1f} | {feat['max_time']:10.1f}")

        return all_features


if __name__ == "__main__":
    data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_03_19moon_conv/2026-03-19+00.nc")
    analyzer = MoonScanAnalyzer(data_path)

    # Анализ с kt=32
    features_left = analyzer.analyze_all(polarization='left', kt=32)
