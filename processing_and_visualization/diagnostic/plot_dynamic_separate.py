"""
plot_dynamic_separate.py - отдельные динамические спектры для каждого канала
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from data_loader import DataLoader
from slice_extractor import SliceExtractor
from frequency_calculator import BAND_TABLE
from region_selector import RegionSelector, FreqRange, TimeRange


def plot_dynamic_separate():
    """
    Строит отдельные динамические спектры для каждого канала
    """

    # Загружаем данные
    data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc")
    loader = DataLoader(memory_limit_gb=12)
    ds = loader.load(data_path)

    # Параметры
    kt = 64
    kf = 4
    polarization = 'right'
    bands = [4, 5, 6, 7]  # интересующие каналы

    dt = float(ds.time.values[1] - ds.time.values[0])

    print(f"\n{'=' * 60}")
    print(f"ОТДЕЛЬНЫЕ ДИНАМИЧЕСКИЕ СПЕКТРЫ")
    print(f"{'=' * 60}")

    extractor = SliceExtractor(ds)
    selector = RegionSelector(ds)

    time_range = TimeRange(0, 500)

    # Создаём сетку графиков
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    axes = axes.flatten()

    for idx, band in enumerate(bands):
        ax = axes[idx]
        info = BAND_TABLE[band]

        print(f"\n{'─' * 40}")
        print(f"Канал {band}: {info.name}")
        print(f"{'─' * 40}")

        # Получаем данные для полезной полосы
        region = selector.select_region(
            freq_range=FreqRange(info.freq_min, info.freq_max),
            time_range=time_range,
            bands=[band],
            polarization=polarization,
            kf=kf
        )

        if not region['bin_slices']:
            print(f"  ⚠️  Нет данных")
            ax.text(0.5, 0.5, 'Нет данных', ha='center', va='center')
            continue

        start_bin, end_bin = region['bin_slices'][band]
        time_slice = region['time_slice']
        pol_idx = region['polarization']

        # Загружаем данные
        data = ds.power.isel(
            band=band,
            polarization=pol_idx,
            time=time_slice,
            bin=slice(start_bin, end_bin + 1)
        )

        # Получаем частоты
        freqs_all = extractor.freq_calc.get_nyquist_frequencies(band, kf=1)
        freqs = freqs_all[start_bin:end_bin + 1]
        times = ds.time.values[time_slice]

        # Усреднение по времени
        if kt > 1:
            n_times = data.shape[0]
            n_groups = n_times // kt

            times_avg = np.zeros(n_groups)
            data_avg = np.zeros((n_groups, data.shape[1]))

            for i in range(n_groups):
                start = i * kt
                end = (i + 1) * kt
                times_avg[i] = np.mean(times[start:end])
                data_avg[i, :] = np.nanmean(data[start:end, :].values, axis=0)

            times = times_avg
            data = data_avg

        print(f"  Размерность: {data.shape}")
        print(f"  Частоты: {freqs[0]:.1f} - {freqs[-1]:.1f} МГц")

        # Определяем границы цветовой шкалы
        valid_data = data[~np.isnan(data)]
        vmin = np.percentile(valid_data, 2) if len(valid_data) > 0 else None
        vmax = np.percentile(valid_data, 98) if len(valid_data) > 0 else None

        # Строим динамический спектр
        im = ax.pcolormesh(times, freqs, data.T,
                           shading='auto',
                           cmap='viridis',
                           vmin=vmin, vmax=vmax)

        ax.set_xlabel('Время (сек)', fontsize=10)
        ax.set_ylabel('Частота (МГц)', fontsize=10)
        ax.set_title(f'Канал {band}: {info.name}', fontsize=12)
        ax.grid(True, alpha=0.2, linestyle=':')

        plt.colorbar(im, ax=ax, label='Мощность', fraction=0.046, pad=0.04)

    plt.suptitle(f'Отдельные динамические спектры, {polarization} поляризация\n'
                 f'Разрешение: {dt * kt * 1000:.1f} мс × {freqs[1] - freqs[0]:.2f} МГц (kt={kt}, kf={kf})',
                 fontsize=14, y=1.02)

    plt.tight_layout()
    plt.savefig('dynamic_separate.png', dpi=150, bbox_inches='tight')
    plt.show()

    print(f"\n✅ Графики сохранены в dynamic_separate.png")


def plot_spectrum_slices():
    """
    Строит спектральные срезы в разные моменты времени
    """
    data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc")
    loader = DataLoader(memory_limit_gb=12)
    ds = loader.load(data_path)

    extractor = SliceExtractor(ds)

    kf = 4
    polarization = 'right'
    bands = [4, 5, 6, 7]

    # Моменты времени
    times = [100, 200, 300, 400]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()

    for idx, t in enumerate(times):
        ax = axes[idx]

        for band in bands:
            spectrum = extractor.get_spectrum(
                time_sec=t,
                band=band,
                polarization=polarization,
                use_useful_band=True,
                kf=kf
            )

            if spectrum['n_valid'] > 0:
                ax.plot(spectrum['frequencies'], spectrum['power'],
                        linewidth=1, alpha=0.7, label=f'Канал {band}')

        ax.set_xlabel('Частота (МГц)')
        ax.set_ylabel('Мощность')
        ax.set_title(f't = {t} сек')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig('spectrum_slices.png', dpi=150)
    plt.show()


if __name__ == "__main__":
    plot_dynamic_separate()
    plot_spectrum_slices()
