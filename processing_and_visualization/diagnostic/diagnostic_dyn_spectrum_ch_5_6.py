"""
diagnose_channels_5_6.py - диагностика каналов 5 и 6
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from data_loader import DataLoader
from slice_extractor import SliceExtractor
from frequency_calculator import BAND_TABLE


def diagnose_channels_5_6():
    """
    Сравнительная диагностика каналов 5 и 6
    """
    data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc")
    loader = DataLoader(memory_limit_gb=12)
    ds = loader.load(data_path)

    extractor = SliceExtractor(ds)

    print("\n" + "=" * 70)
    print("ДИАГНОСТИКА КАНАЛОВ 5 И 6")
    print("=" * 70)

    # Берём один момент времени
    time_idx = 10000

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    for idx, band in enumerate([4, 5, 6, 7]):
        row, col = idx // 2, idx % 2
        ax = axes[row, col]

        info = BAND_TABLE[band]

        # Получаем данные
        power_left = ds.power.isel(band=band, polarization=0, time=time_idx).values
        power_right = ds.power.isel(band=band, polarization=1, time=time_idx).values
        freqs = extractor.freq_calc.get_nyquist_frequencies(band)

        # Статистика
        print(f"\nКанал {band} ({info.name}):")
        print(f"  freq_min = {info.freq_min}")
        print(f"  freq_max = {info.freq_max}")
        print(f"  nyquist_min = {info.nyquist_min}")
        print(f"  nyquist_max = {info.nyquist_max}")
        print(f"  inverted = {info.inverted}")
        print(f"  шаг = {freqs[1] - freqs[0]:.3f} МГц")

        # Проверяем данные
        n_nan_left = np.isnan(power_left).sum()
        n_nan_right = np.isnan(power_right).sum()
        print(f"  NaN left: {n_nan_left}/256")
        print(f"  NaN right: {n_nan_right}/256")

        # График
        ax.plot(freqs, power_left, 'b-', linewidth=1, alpha=0.7, label='left')
        ax.plot(freqs, power_right, 'r-', linewidth=1, alpha=0.7, label='right')
        ax.axvline(x=info.freq_min, color='g', linestyle='--', alpha=0.5)
        ax.axvline(x=info.freq_max, color='g', linestyle='--', alpha=0.5)
        ax.axvline(x=info.nyquist_min, color='gray', linestyle=':', alpha=0.3)
        ax.axvline(x=info.nyquist_max, color='gray', linestyle=':', alpha=0.3)
        ax.set_title(f'Канал {band}: {info.name}')
        ax.set_xlabel('Частота (МГц)')
        ax.set_ylabel('Мощность')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig('channels_4_7_comparison.png', dpi=150)
    plt.show()

    # Детальный анализ каналов 5 и 6
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

    # Канал 5
    band = 5
    info5 = BAND_TABLE[band]
    power5 = ds.power.isel(band=band, polarization=1, time=time_idx).values
    freqs5 = extractor.freq_calc.get_nyquist_frequencies(band)

    ax1.plot(freqs5, power5, 'b-', linewidth=1)
    ax1.axvline(x=info5.freq_min, color='r', linestyle='--', linewidth=2, label='freq_min/max')
    ax1.axvline(x=info5.freq_max, color='r', linestyle='--', linewidth=2)
    ax1.axvline(x=info5.nyquist_min, color='gray', linestyle=':', linewidth=1, alpha=0.5, label='nyquist_min/max')
    ax1.axvline(x=info5.nyquist_max, color='gray', linestyle=':', linewidth=1, alpha=0.5)
    ax1.set_title(f'Канал 5: {info5.name}, шаг={freqs5[1] - freqs5[0]:.3f} МГц')
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_xlim(10500, 14000)

    # Канал 6
    band = 6
    info6 = BAND_TABLE[band]
    power6 = ds.power.isel(band=band, polarization=1, time=time_idx).values
    freqs6 = extractor.freq_calc.get_nyquist_frequencies(band)

    ax2.plot(freqs6, power6, 'r-', linewidth=1)
    ax2.axvline(x=info6.freq_min, color='r', linestyle='--', linewidth=2, label='freq_min/max')
    ax2.axvline(x=info6.freq_max, color='r', linestyle='--', linewidth=2)
    ax2.axvline(x=info6.nyquist_min, color='gray', linestyle=':', linewidth=1, alpha=0.5, label='nyquist_min/max')
    ax2.axvline(x=info6.nyquist_max, color='gray', linestyle=':', linewidth=1, alpha=0.5)
    ax2.set_title(f'Канал 6: {info6.name}, шаг={freqs6[1] - freqs6[0]:.3f} МГц')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_xlim(13000, 16500)

    plt.tight_layout()
    plt.savefig('channels_5_6_detailed.png', dpi=150)
    plt.show()

    # Сравнение масштабов
    print(f"\n{'=' * 70}")
    print("СРАВНЕНИЕ МАСШТАБОВ")
    print(f"{'=' * 70}")

    for band in [4, 5, 6, 7]:
        info = BAND_TABLE[band]
        freqs = extractor.freq_calc.get_nyquist_frequencies(band)
        power = ds.power.isel(band=band, polarization=1, time=time_idx).values

        useful_mask = (freqs >= info.freq_min) & (freqs <= info.freq_max)
        useful_power = power[useful_mask]

        print(f"\nКанал {band}:")
        print(f"  Полезная полоса: {info.freq_min} - {info.freq_max} МГц")
        print(f"  Бинов в полезной полосе: {np.sum(useful_mask)}")
        print(f"  Средняя мощность: {np.nanmean(useful_power):.2e}")
        print(f"  Мин мощность: {np.nanmin(useful_power):.2e}")
        print(f"  Макс мощность: {np.nanmax(useful_power):.2e}")
        print(f"  NaN в полезной: {np.isnan(useful_power).sum()}")


def check_data_integrity():
    """
    Проверка целостности данных для каналов 5 и 6
    """
    data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc")
    loader = DataLoader(memory_limit_gb=12)
    ds = loader.load(data_path)

    extractor = SliceExtractor(ds)

    print("\n" + "=" * 70)
    print("ПРОВЕРКА ЦЕЛОСТНОСТИ ДАННЫХ")
    print("=" * 70)

    # Проверяем несколько моментов времени
    time_indices = [0, 5000, 10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000]

    for band in [5, 6]:
        print(f"\nКанал {band}:")
        for tidx in time_indices:
            power_left = ds.power.isel(band=band, polarization=0, time=tidx).values
            power_right = ds.power.isel(band=band, polarization=1, time=tidx).values

            n_valid_left = 256 - np.isnan(power_left).sum()
            n_valid_right = 256 - np.isnan(power_right).sum()

            if n_valid_left > 0 or n_valid_right > 0:
                print(f"  time_idx={tidx}: left={n_valid_left}, right={n_valid_right}")


if __name__ == "__main__":
    diagnose_channels_5_6()
    check_data_integrity()
