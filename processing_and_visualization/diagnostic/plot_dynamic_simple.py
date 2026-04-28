"""
plot_dynamic_simple.py - простой и надёжный динамический спектр
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from data_loader import DataLoader
from frequency_calculator import BAND_TABLE


def plot_dynamic_channel(band=6, kt=64, kf=4, polarization='right'):
    """
    Строит динамический спектр для одного канала
    """

    # Загружаем данные
    data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc")
    loader = DataLoader(memory_limit_gb=12)
    ds = loader.load(data_path)

    info = BAND_TABLE[band]
    n_aver = ds.attrs.get('n_aver', 128)
    pol_idx = 0 if polarization == 'left' else 1

    # Папка для сохранения
    save_dir = Path("G:/Fast_acquisition_3_18/2026/Data_treatment_3_18/2026_02_27test_treat/2026-02-27_03/debug")
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"КАНАЛ {band}: {info.name}")
    print(f"{'='*60}")
    print(f"Поляризация: {polarization}")
    print(f"Усреднение: kt={kt}, kf={kf}")
    print(f"n_aver = {n_aver}")

    # 1. Временной диапазон (первые 500 секунд)
    time_mask = (ds.time.values >= 0) & (ds.time.values <= 500)
    time_indices = np.where(time_mask)[0]
    if len(time_indices) == 0:
        print("❌ Нет данных в указанном временном диапазоне")
        return None

    time_slice = slice(time_indices[0], time_indices[-1] + 1)
    times = ds.time.values[time_slice]

    # 2. Загружаем данные (вся зона Найквиста)
    data = ds.power.isel(
        band=band,
        polarization=pol_idx,
        time=time_slice
    ).values

    print(f"\n1. ИСХОДНЫЕ ДАННЫЕ:")
    print(f"   время: {len(times)} отсчетов")
    print(f"   частота: {data.shape[1]} бинов")
    print(f"   диапазон частот: {info.nyquist_min:.0f} - {info.nyquist_max:.0f} МГц")

    # 3. Усреднение по частоте (kf)
    if kf > 1:
        n_bins = data.shape[1]
        n_groups = n_bins // kf
        data_freq_avg = np.zeros((data.shape[0], n_groups))

        # Частоты после усреднения
        freqs_all = np.linspace(info.nyquist_min, info.nyquist_max, n_bins)
        freqs_avg = np.zeros(n_groups)

        for i in range(n_groups):
            start = i * kf
            end = (i + 1) * kf
            data_freq_avg[:, i] = np.nanmean(data[:, start:end], axis=1)
            freqs_avg[i] = np.mean(freqs_all[start:end])

        data = data_freq_avg
        print(f"\n2. ПОСЛЕ УСРЕДНЕНИЯ ПО ЧАСТОТЕ (kf={kf}):")
        print(f"   бинов: {data.shape[1]}")
        print(f"   шаг: {freqs_avg[1]-freqs_avg[0]:.2f} МГц")
    else:
        freqs_avg = np.linspace(info.nyquist_min, info.nyquist_max, data.shape[1])

    # 4. Усреднение по времени (kt)
    if kt > 1:
        n_times = data.shape[0]
        n_groups = n_times // kt
        if n_groups == 0:
            print(f"⚠️  Слишком мало временных отсчетов ({n_times}) для kt={kt}")
            return None

        data_time_avg = np.zeros((n_groups, data.shape[1]))
        times_avg = np.zeros(n_groups)

        for i in range(n_groups):
            start = i * kt
            end = (i + 1) * kt
            data_time_avg[i, :] = np.nanmean(data[start:end, :], axis=0)
            times_avg[i] = np.mean(times[start:end])

        data = data_time_avg
        times = times_avg
        print(f"\n3. ПОСЛЕ УСРЕДНЕНИЯ ПО ВРЕМЕНИ (kt={kt}):")
        print(f"   отсчетов: {len(times)}")
        print(f"   шаг: {times[1]-times[0]:.3f} сек")

    # 5. Индексы полезной полосы
    n_bins = len(freqs_avg)
    start_idx = int(np.argmin(np.abs(freqs_avg - info.freq_min)))
    end_idx = int(np.argmin(np.abs(freqs_avg - info.freq_max)))

    print(f"\n4. ПОЛЕЗНАЯ ПОЛОСА:")
    print(f"   границы: {info.freq_min:.0f} - {info.freq_max:.0f} МГц")
    print(f"   индексы: {start_idx} - {end_idx}")
    print(f"   бинов: {end_idx - start_idx + 1}")

    # 6. Создаём графики
    fig = plt.figure(figsize=(18, 12))

    # График 1: Вся зона Найквиста
    ax1 = plt.subplot(2, 2, 1)
    valid_data = data[~np.isnan(data)]
    if len(valid_data) > 0:
        vmin = np.percentile(valid_data, 2)
        vmax = np.percentile(valid_data, 98)

        im1 = ax1.pcolormesh(times, freqs_avg, data.T,
                            shading='auto', cmap='viridis',
                            vmin=vmin, vmax=vmax)
        plt.colorbar(im1, ax=ax1, label='Мощность')

    ax1.set_xlabel('Время (сек)')
    ax1.set_ylabel('Частота (МГц)')
    ax1.set_title(f'Вся зона Найквиста\n{info.nyquist_min:.0f}-{info.nyquist_max:.0f} МГц')
    ax1.axhline(y=info.freq_min, color='r', linestyle='--', alpha=0.7, label='полезная полоса')
    ax1.axhline(y=info.freq_max, color='r', linestyle='--', alpha=0.7)
    ax1.axhspan(info.nyquist_min, info.freq_min, alpha=0.1, color='gray')
    ax1.axhspan(info.freq_max, info.nyquist_max, alpha=0.1, color='gray')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.2, linestyle=':')

    # График 2: Только полезная полоса
    ax2 = plt.subplot(2, 2, 2)
    data_useful = data[:, start_idx:end_idx+1]
    freqs_useful = freqs_avg[start_idx:end_idx+1]

    if data_useful.size > 0:
        im2 = ax2.pcolormesh(times, freqs_useful, data_useful.T,
                            shading='auto', cmap='plasma',
                            vmin=vmin, vmax=vmax)
        plt.colorbar(im2, ax=ax2, label='Мощность')

    ax2.set_xlabel('Время (сек)')
    ax2.set_ylabel('Частота (МГц)')
    ax2.set_title(f'Полезная полоса\n{info.freq_min:.0f}-{info.freq_max:.0f} МГц')
    ax2.grid(True, alpha=0.2, linestyle=':')

    # График 3: Спектр в средний момент времени
    ax3 = plt.subplot(2, 2, 3)
    mid_time = len(times) // 2

    ax3.plot(freqs_avg, data[mid_time, :], 'b-', linewidth=1, alpha=0.7, label='весь спектр')
    ax3.plot(freqs_useful, data_useful[mid_time, :], 'r-', linewidth=2, label='полезная полоса')
    ax3.axvline(x=info.freq_min, color='r', linestyle='--', alpha=0.5)
    ax3.axvline(x=info.freq_max, color='r', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Частота (МГц)')
    ax3.set_ylabel('Мощность')
    ax3.set_title(f'Спектр в момент t={times[mid_time]:.1f} сек')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    # График 4: Информация
    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')

    info_text = f"""
    ПАРАМЕТРЫ КАНАЛА {band}
    
    Полезная полоса: {info.freq_min:.0f} - {info.freq_max:.0f} МГц
    Зона Найквиста: {info.nyquist_min:.0f} - {info.nyquist_max:.0f} МГц
    
    Усреднение:
      kt = {kt} → {times[1]-times[0]:.3f} сек
      kf = {kf} → {freqs_avg[1]-freqs_avg[0]:.2f} МГц
    
    Размерности:
      время: {len(times)}
      частота (вся): {len(freqs_avg)}
      частота (полезная): {len(freqs_useful)}
    
    Статистика:
      мин: {np.nanmin(data_useful):.2e}
      макс: {np.nanmax(data_useful):.2e}
      среднее: {np.nanmean(data_useful):.2e}
      NaN: {np.isnan(data_useful).sum()}
    """

    ax4.text(0.1, 0.9, info_text, fontsize=10, verticalalignment='top',
            fontfamily='monospace', transform=ax4.transAxes)

    plt.suptitle(f'Канал {band}: {info.name}, {polarization} поляризация\n'
                f'Разрешение: {times[1]-times[0]:.3f} сек × {freqs_avg[1]-freqs_avg[0]:.2f} МГц',
                fontsize=14, y=1.02)

    plt.tight_layout()

    # Сохраняем в указанную папку
    save_path = save_dir / f'dynamic_channel_{band}.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

    print(f"\n✅ График сохранён: {save_path}")

    return data, freqs_avg, times, start_idx, end_idx


if __name__ == "__main__":
    # Создаём папку для сохранения
    save_dir = Path("G:/Fast_acquisition_3_18/2026/Data_treatment_3_18/2026_02_27test_treat/2026-02-27_03/debug")
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Графики будут сохранены в: {save_dir}")

    # Проверяем каждый канал по очереди
    for band in [4, 5, 6, 7]:
        print("\n" + "="*60)
        input(f"Нажмите Enter для построения канала {band}...")
        plot_dynamic_channel(band=band, kt=64, kf=4, polarization='right')
