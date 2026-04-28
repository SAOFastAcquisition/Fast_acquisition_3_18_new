"""
visualize_moon_response.py - визуализация отклика Луны после калибровки по ГШ и фильтрации
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import filtfilt

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "visualisation"))

# Теперь импортируем из visualisation
from calibrated_loader import CalibratedDataLoader


class MoonResponseVisualizer:
    def __init__(self, data_path: Path, cal_storage_path: Path):
        self.data_path = data_path
        self.cal_storage_path = cal_storage_path
        self.ds = None
        self.bands = [2, 3, 4, 5, 6, 7]
        self.filter_window = 81

    def load_data(self):
        """Загружает данные с калибровкой по ГШ"""
        loader = CalibratedDataLoader(self.cal_storage_path)

        # Явно указываем метод и дату калибровки
        self.ds = loader.load(
            self.data_path,
            calibrate=True,
            calibration_method='noise_gen',
            calibration_date='2026-03-19',  # дата калибровки
            interactive=False
        )
        print(f"✅ Данные загружены и откалиброваны по ГШ")
        print(f"   Форма power: {self.ds.power.shape}")
        print(
            f"   Калибровка: {self.ds.attrs.get('calibration_method', '?')}, {self.ds.attrs.get('calibration_date', '?')}")

    def maf_fir(self, data: np.ndarray, window: int = 81) -> np.ndarray:
        """MAF FIR фильтр с двусторонней фильтрацией"""
        b = np.ones(window) / window
        return filtfilt(b, [1.0], data)

    def extract_moon_response(self, polarization: str = 'left'):
        """Извлекает отклик Луны для заданной поляризации"""
        pol_idx = 0 if polarization == 'left' else 1

        # Определяем интервалы фона
        times = self.ds.time.values
        t_max = times[-1]

        # Фон: первые 100 сек и последние 100 сек
        bg_mask1 = times <= 100
        bg_mask2 = times >= (t_max - 100)

        results = {}

        for band in self.bands:
            band_idx = list(self.ds.band.values).index(band)

            # Берём данные для канала (вся зона Найквиста)
            power = self.ds.power.values[band_idx, pol_idx, :, :]  # (time, bin)

            # Усредняем по всем бинам для получения скана (или оставляем как есть?)
            # Для начала усредним по бинам, чтобы получить один скан на канал
            power_avg = np.nanmean(power, axis=1)  # (time,)

            # Заменяем NaN на 0
            power_avg = np.nan_to_num(power_avg, nan=0.0)

            # Применяем фильтр
            power_filtered = self.maf_fir(power_avg, self.filter_window)

            # Вычисляем фон
            bg1 = np.mean(power_avg[bg_mask1])
            bg2 = np.mean(power_avg[bg_mask2])
            bg_level = (bg1 + bg2) / 2

            # Вычитаем фон
            moon_response = power_filtered - bg_level

            results[band] = {
                'time': times,
                'response': moon_response,
                'bg_level': bg_level,
                'max_value': np.max(moon_response),
                'max_time': times[np.argmax(moon_response)]
            }

            print(f"  Канал {band}: макс={results[band]['max_value']:.2f} K, время={results[band]['max_time']:.1f} с")

        return results

    def plot_all(self, polarization: str = 'left'):
        """Строит графики отклика Луны для всех каналов"""
        self.load_data()

        print(f"\n📊 Извлечение отклика Луны для {polarization} поляризации")
        results = self.extract_moon_response(polarization)

        # Создаём график
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()

        colors = plt.cm.plasma(np.linspace(0, 1, len(self.bands)))

        for idx, band in enumerate(self.bands):
            ax = axes[idx]
            data = results[band]

            ax.plot(data['time'], data['response'], 'b-', linewidth=1.5)
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax.axvline(x=data['max_time'], color='red', linestyle=':', alpha=0.7)
            ax.set_title(f'Канал {band} (макс={data["max_value"]:.1f} K)')
            ax.set_xlabel('Время (сек)')
            ax.set_ylabel('ΔT (K)')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, data['time'][-1])

        plt.suptitle(f'Отклик Луны после калибровки по ГШ и фильтрации (MAF FIR {self.filter_window})\n'
                     f'{polarization} поляризация')
        plt.tight_layout()

        save_path = self.data_path.parent / f'moon_response_{polarization}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        print(f"\n✅ График сохранён: {save_path}")

        return results


if __name__ == "__main__":
    data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_03_19moon_conv/2026-03-19+04.nc")
    cal_storage_path = Path("G:/Fast_acquisition_3_18/2026/Calibration/Noise_gen")

    visualizer = MoonResponseVisualizer(data_path, cal_storage_path)

    # Для левой поляризации
    results_left = visualizer.plot_all(polarization='left')

    # Для правой (если есть данные)
    # results_right = visualizer.plot_all(polarization='right')