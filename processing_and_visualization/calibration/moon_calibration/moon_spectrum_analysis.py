"""
moon_spectrum_analysis.py - анализ отклика Луны по частоте для каждого канала
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import filtfilt
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "visualisation"))

from calibrated_loader import CalibratedDataLoader
from frequency_calculator import BAND_TABLE


class MoonSpectrumAnalyzer:
    def __init__(self, data_path: Path, cal_storage_path: Path):
        self.data_path = data_path
        self.cal_storage_path = cal_storage_path
        self.ds = None
        self.bands = [2, 3, 4, 5, 6, 7]
        self.filter_window = 81
        self.sigma1 = 2.0
        self.sigma2 = 3.0

    def load_data(self):
        """Загружает данные с калибровкой по ГШ"""
        loader = CalibratedDataLoader(self.cal_storage_path)
        self.ds = loader.load(
            self.data_path,
            calibrate=True,
            calibration_method='noise_gen',
            calibration_date='2026-03-19',
            interactive=False
        )
        print(f"✅ Данные загружены и откалиброваны по ГШ")
        print(f"   Форма power: {self.ds.power.shape}")

    def maf_fir(self, data: np.ndarray, window: int = 81) -> np.ndarray:
        """MAF FIR фильтр с двусторонней фильтрацией"""
        b = np.ones(window) / window
        return filtfilt(b, [1.0], data)

    def extract_max_response_for_freq(self, time_series: np.ndarray, times: np.ndarray) -> float:
        """Извлекает максимальный отклик для одного частотного бина"""
        filtered = self.maf_fir(time_series, self.filter_window)

        t_max = times[-1]
        bg_mask1 = times <= 100
        bg_mask2 = times >= (t_max - 100)

        bg1 = np.mean(filtered[bg_mask1])
        bg2 = np.mean(filtered[bg_mask2])
        bg_level = (bg1 + bg2) / 2

        response = filtered - bg_level
        return np.max(response)

    def create_mask(self, responses: np.ndarray) -> np.ndarray:
        """
        Двухпроходное маскирование выбросов:
        1-й проход: удаляем выбросы > sigma1 (2σ)
        2-й проход: на оставшихся данных удаляем выбросы > sigma2 (3σ)
        """
        if len(responses) == 0:
            return np.array([], dtype=bool)

        mask = np.ones(len(responses), dtype=bool)

        # Первый проход (грубые выбросы)
        mean1 = np.nanmean(responses)
        std1 = np.nanstd(responses)

        if std1 > 0:
            mask1 = np.abs(responses - mean1) <= self.sigma1 * std1
            mask &= mask1

        # Второй проход (на оставшихся данных)
        responses_clean = responses[mask]

        if len(responses_clean) > 0:
            mean2 = np.nanmean(responses_clean)
            std2 = np.nanstd(responses_clean)

            if std2 > 0:
                mask2 = np.abs(responses - mean2) <= self.sigma2 * std2
                mask &= mask2

        return mask

    def t_moon_model(self, freq_mhz: np.ndarray) -> np.ndarray:
        """Модель яркостной температуры Луны"""
        f_ghz = freq_mhz / 1000
        return 220 * (f_ghz ** -0.2)

    def analyze_channel_full(self, band: int, polarization: str = 'left') -> dict:
        """
        Анализирует отклик Луны для ВСЕЙ зоны Найквиста (1024 бина)
        """
        pol_idx = 0 if polarization == 'left' else 1
        band_idx = list(self.ds.band.values).index(band)
        info = BAND_TABLE[band]

        power = self.ds.power.values[band_idx, pol_idx, :, :]  # (time, bin)
        times = self.ds.time.values

        # Все частоты (1024 бина)
        n_bins_total = power.shape[1]
        delta_f = (info.nyquist_max - info.nyquist_min) / n_bins_total
        freqs_all = info.nyquist_min + (np.arange(n_bins_total) + 0.5) * delta_f

        # Маска полезной полосы
        useful_mask = (freqs_all >= info.freq_min) & (freqs_all <= info.freq_max)
        freqs_useful = freqs_all[useful_mask]

        print(f"\n  Анализ канала {band} ({info.name})...")
        print(f"    Всего бинов: {n_bins_total}")
        print(f"    Полезных бинов: {np.sum(useful_mask)}")

        # Извлекаем отклик только для полезных бинов (для экономии времени)
        responses_useful = []
        bin_indices = np.where(useful_mask)[0]

        for bin_idx in tqdm(bin_indices, desc=f"    Канал {band}"):
            time_series = power[:, bin_idx]
            time_series = np.nan_to_num(time_series, nan=0.0)
            max_response = self.extract_max_response_for_freq(time_series, times)
            responses_useful.append(max_response)

        responses_useful = np.array(responses_useful)

        # Маскирование выбросов на полезных бинах
        mask_useful = self.create_mask(responses_useful)

        # Вычисляем калибровочный коэффициент для полезных бинов
        t_model_useful = self.t_moon_model(freqs_useful)
        k_useful = np.full(len(freqs_useful), np.nan)
        k_useful[mask_useful] = t_model_useful[mask_useful] / responses_useful[mask_useful]

        # Создаём полные массивы для всей зоны (1024 бина)
        k_full = np.full(n_bins_total, np.nan)
        k_full[useful_mask] = k_useful

        # Для защитных бинов оставляем NaN
        mask_full = np.zeros(n_bins_total, dtype=bool)
        mask_full[useful_mask] = mask_useful

        print(
            f"    Маскирование: оставлено {np.sum(mask_useful)}/{len(freqs_useful)} полезных бинов ({100 * np.sum(mask_useful) / len(freqs_useful):.1f}%)")

        return {
            'band': band,
            'frequencies': freqs_all,  # все 1024 частоты
            'k': k_full,  # все 1024 значения k(f)
            'useful_mask': useful_mask,  # маска полезной полосы
            'good_mask': mask_full,  # маска хороших точек (после маскирования)
            'band_name': info.name,
            'mean_k': np.nanmean(k_useful[mask_useful]) if np.any(mask_useful) else np.nan,
            'std_k': np.nanstd(k_useful[mask_useful]) if np.any(mask_useful) else np.nan
        }

    def analyze_all(self, polarization: str = 'left'):
        """Анализирует все каналы для полной зоны Найквиста"""
        self.load_data()

        print(f"\n📊 Анализ отклика Луны по частоте для {polarization} поляризации")

        results = {}
        for band in self.bands:
            results[band] = self.analyze_channel_full(band, polarization)

        return results

    def plot_results(self, results: dict, polarization: str = 'left'):
        """Строит графики для полной зоны Найквиста"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        for idx, band in enumerate(self.bands):
            ax = axes[idx]
            data = results[band]

            freqs_ghz = data['frequencies'] / 1000
            k = data['k']
            good_mask = data['good_mask']

            # Все точки (полупрозрачно)
            ax.plot(freqs_ghz, k, 'b.', markersize=2, alpha=0.3, label='k(f)')

            # Хорошие точки (после маскирования)
            if np.any(good_mask):
                ax.plot(freqs_ghz[good_mask], k[good_mask], 'go', markersize=3, alpha=0.8, label='Хорошие')

            # Среднее значение
            mean_k = data['mean_k']
            if not np.isnan(mean_k):
                ax.axhline(y=mean_k, color='r', linestyle='--', linewidth=1.5,
                           label=f'Среднее k = {mean_k:.3e}')

            # Отмечаем границы полезной полосы
            info = BAND_TABLE[band]
            ax.axvline(x=info.freq_min / 1000, color='green', linestyle=':', alpha=0.5, linewidth=1)
            ax.axvline(x=info.freq_max / 1000, color='green', linestyle=':', alpha=0.5, linewidth=1)

            ax.set_xlabel('Частота (ГГц)')
            ax.set_ylabel('Калибровочный коэффициент k')
            ax.set_title(f'Канал {band}: {data["band_name"]}')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

            # Статистика
            ax.text(0.05, 0.95,
                    f'k = {data["mean_k"]:.3e} ± {data["std_k"]:.3e}',
                    transform=ax.transAxes, fontsize=9,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.suptitle(f'Калибровочный коэффициент k(f) для всей зоны Найквиста\n'
                     f'{polarization} поляризация (зелёные линии — границы полезной полосы)')
        plt.tight_layout()

        save_path = self.data_path.parent / f'moon_calibration_k_full_{polarization}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

        print(f"\n✅ График сохранён: {save_path}")

        return results


def get_azimuth_from_filename(filepath: Path) -> str:
        """Извлекает азимут из имени файла (последние 3 символа перед .nc)"""
        stem = filepath.stem  # "2026-03-19+00"
        # Ищем последние 3 символа, которые могут быть азимутом
        # Форматы: +00, -90, 180 и т.д.
        azimuth = stem[-3:] if len(stem) >= 3 else stem
        return azimuth


def save_moon_calibration_to_db(results: dict, polarization: str,
                                filepath: Path, cal_storage_path: Path,
                                comment: str = ""):
    """
    Сохраняет калибровку по Луне в отдельный файл moon_calibrations_db.json
    """
    import json
    from datetime import datetime

    azimuth = get_azimuth_from_filename(filepath)
    date = filepath.stem[:10]  # "2026-03-19"
    key = f"moon_{date}"

    moon_cal_dir = cal_storage_path / "Moon_calibration"
    moon_cal_dir.mkdir(parents=True, exist_ok=True)
    db_file = moon_cal_dir / "moon_calibrations_db.json"

    # Загружаем существующую базу
    if db_file.exists():
        with open(db_file, 'r', encoding='utf-8') as f:
            db = json.load(f)
    else:
        db = {"calibrations": {}, "last_updated": None}

    # Если калибровка для этой даты ещё не существует, создаём шапку
    if key not in db["calibrations"]:
        db["calibrations"][key] = {
            "type": "moon",
            "date": date,
            "temperature_model": "T = 220 * f_GHz^{-0.2}",
            "filter_params": {
                "type": "MAF_FIR",
                "window": 81,
                "kt": 32
            },
            "outlier_masking": {
                "sigma1": 2.0,
                "sigma2": 3.0
            },
            "bg_interval": [0, 100, -100, 0],
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "azimuths": {}
        }
        if comment:
            db["calibrations"][key]["comment"] = comment

    # Подготавливаем калибровочные данные для этого азимута и поляризации
    cal_data = {}
    for band, data in results.items():
        channel_key = f'channel{band}'
        cal_data[channel_key] = {
            'inv_k': data['k'].tolist(),
            'tsys': [np.nan] * len(data['k'])
        }

    # Сохраняем в структуру azimuths -> polarization
    azimuths_dict = db["calibrations"][key]["azimuths"]

    if azimuth not in azimuths_dict:
        azimuths_dict[azimuth] = {}

    azimuths_dict[azimuth][polarization] = cal_data

    # Обновляем timestamp
    db["calibrations"][key]["timestamp"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    db["last_updated"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    with open(db_file, 'w', encoding='utf-8') as f:
        json.dump(db, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Калибровка по Луне сохранена: {db_file}")
    print(f"   Ключ: {key}")
    print(f"   Азимут: {azimuth}")
    print(f"   Поляризация: {polarization}")


if __name__ == "__main__":
    data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_03_19moon_conv/2026-03-19+04.nc")
    cal_storage_path = Path("G:/Fast_acquisition_3_18/2026/Calibration")

    analyzer = MoonSpectrumAnalyzer(data_path, cal_storage_path / "Noise_gen")

    results_left = analyzer.analyze_all(polarization='left')
    analyzer.plot_results(results_left, polarization='left')

    save_moon_calibration_to_db(
        results_left,
        polarization='left',
        filepath=data_path,
        cal_storage_path=cal_storage_path,
        comment="Калибровка по Луне, новолуние"
    )
