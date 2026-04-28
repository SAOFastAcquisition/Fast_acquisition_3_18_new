"""
plot_dynamic_final.py - динамический спектр с собственной частотной шкалой
"""
"""
plot_dynamic_global_norm.py - динамический спектр с глобальной нормализацией
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from data_loader import DataLoader
from frequency_calculator import BAND_TABLE


def plot_dynamic_global_norm(kt=64, kf=4, polarization='right', time_range=(0, 500)):
    """
    Строит динамический спектр с единой нормализацией по всему массиву
    """
    # Загружаем данные
    data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc")
    loader = DataLoader(memory_limit_gb=12)
    ds = loader.load(data_path)

    # Папка для сохранения
    save_dir = Path("G:/Fast_acquisition_3_18/2026/Data_treatment_3_18/2026_02_27test_treat/2026-02-27_03/debug")
    save_dir.mkdir(parents=True, exist_ok=True)

    bands = [1, 2, 3, 4, 5, 6, 7]
    n_aver = ds.attrs.get('n_aver', 128)
    pol_idx = 0 if polarization == 'left' else 1

    print(f"\n{'='*60}")
    print(f"ДИНАМИЧЕСКИЙ СПЕКТР - ГЛОБАЛЬНАЯ НОРМАЛИЗАЦИЯ")
    print(f"{'='*60}")

    # Временной диапазон
    time_mask = (ds.time.values >= time_range[0]) & (ds.time.values <= time_range[1])
    time_indices = np.where(time_mask)[0]
    time_slice = slice(time_indices[0], time_indices[-1] + 1)
    common_times = ds.time.values[time_slice]

    # Усреднение по времени (делаем один раз для всех каналов)
    if kt > 1:
        n_times = len(common_times)
        n_groups = n_times // kt
        times_avg = np.zeros(n_groups)
        for i in range(n_groups):
            start = i * kt
            end = (i + 1) * kt
            times_avg[i] = np.mean(common_times[start:end])
        common_times = times_avg

    # Собираем данные из всех каналов
    all_freqs = []
    all_data = []

    for band in bands:
        info = BAND_TABLE[band]

        print(f"\n{'─'*40}")
        print(f"Канал {band}: {info.name}")
        print(f"{'─'*40}")

        # Загружаем данные
        data_full = ds.power.isel(
            band=band,
            polarization=pol_idx,
            time=time_slice
        ).values

        # Усреднение по частоте
        if kf > 1:
            n_bins = data_full.shape[1]
            n_groups_freq = n_bins // kf
            data_freq_avg = np.zeros((data_full.shape[0], n_groups_freq))

            freqs_all = np.linspace(info.nyquist_min, info.nyquist_max, n_bins)
            freqs_avg = np.zeros(n_groups_freq)

            for i in range(n_groups_freq):
                start = i * kf
                end = (i + 1) * kf
                data_freq_avg[:, i] = np.nanmean(data_full[:, start:end], axis=1)
                freqs_avg[i] = np.mean(freqs_all[start:end])

            data_full = data_freq_avg
        else:
            freqs_avg = np.linspace(info.nyquist_min, info.nyquist_max, data_full.shape[1])

        # Усреднение по времени
        if kt > 1:
            n_times = data_full.shape[0]
            n_groups_time = n_times // kt
            data_time_avg = np.zeros((n_groups_time, data_full.shape[1]))

            for i in range(n_groups_time):
                start = i * kt
                end = (i + 1) * kt
                data_time_avg[i, :] = np.nanmean(data_full[start:end, :], axis=0)

            data_full = data_time_avg

        # Индексы полезной полосы
        start_idx = int(np.argmin(np.abs(freqs_avg - info.freq_min)))
        end_idx = int(np.argmin(np.abs(freqs_avg - info.freq_max)))

        # Извлекаем полезную полосу
        data_useful = data_full[:, start_idx:end_idx+1]
        freqs_useful = freqs_avg[start_idx:end_idx+1]

        print(f"  данных: {data_useful.shape}")
        print(f"  частоты: {freqs_useful[0]:.1f} - {freqs_useful[-1]:.1f} МГц")

        # Добавляем к общему массиву
        all_freqs.append(freqs_useful)
        all_data.append(data_useful)

    # Сшиваем все каналы
    all_freqs = np.concatenate(all_freqs)
    all_data = np.hstack(all_data)

    # Сортируем по частоте
    sort_idx = np.argsort(all_freqs)
    all_freqs = all_freqs[sort_idx]
    all_data = all_data[:, sort_idx]

    print(f"\n{'='*60}")
    print(f"ИТОГОВЫЙ МАССИВ")
    print(f"{'='*60}")
    print(f"Размерность: {all_data.shape}")
    print(f"Частот: {len(all_freqs)}")
    print(f"Диапазон: {all_freqs[0]:.1f} - {all_freqs[-1]:.1f} МГц")

    # Глобальная нормализация
    valid_data = all_data[~np.isnan(all_data)]
    if len(valid_data) > 0:
        # Используем процентили для лучшего отображения
        vmin = np.percentile(valid_data, 2)
        vmax = np.percentile(valid_data, 98)

        # Логарифмическая шкала для цветовой карты
        data_log = np.log10(all_data + 1e-6)
        vmin_log = np.percentile(data_log[~np.isnan(data_log)], 2)
        vmax_log = np.percentile(data_log[~np.isnan(data_log)], 98)

        print(f"\nГлобальная нормализация:")
        print(f"  линейная: {vmin:.2e} - {vmax:.2e}")
        print(f"  логарифмическая: {vmin_log:.2f} - {vmax_log:.2f}")

    # Создаём график
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 12))

    # График 1: Линейная цветовая шкала
    ax1.set_title('Линейная цветовая шкала', fontsize=12)
    im1 = ax1.pcolormesh(common_times, all_freqs, all_data.T,
                        shading='auto', cmap='viridis',
                        vmin=vmin, vmax=vmax)
    plt.colorbar(im1, ax=ax1, label='Мощность', format='%.1e')
    ax1.set_ylabel('Частота (МГц)')
    ax1.set_xlim(time_range[0], time_range[1])
    ax1.set_ylim(2900, 18000)
    ax1.grid(True, alpha=0.2, linestyle=':')

    # График 2: Логарифмическая цветовая шкала
    ax2.set_title('Логарифмическая цветовая шкала', fontsize=12)
    im2 = ax2.pcolormesh(common_times, all_freqs, data_log.T,
                        shading='auto', cmap='plasma',
                        vmin=vmin_log, vmax=vmax_log)
    plt.colorbar(im2, ax=ax2, label='log10(Мощность)')
    ax2.set_xlabel('Время (сек)', fontsize=12)
    ax2.set_ylabel('Частота (МГц)')
    ax2.set_xlim(time_range[0], time_range[1])
    ax2.set_ylim(2900, 18000)
    ax2.grid(True, alpha=0.2, linestyle=':')

    # Отмечаем границы каналов на обоих графиках
    for ax in [ax1, ax2]:
        for band in bands:
            info = BAND_TABLE[band]
            ax.axhline(y=info.freq_min, color='red', linestyle='--', linewidth=0.8, alpha=0.3)
            ax.axhline(y=info.freq_max, color='red', linestyle='--', linewidth=0.8, alpha=0.3)
            ax.text(common_times[0] + 10, info.freq_min + 50, f'Ch{band}',
                    fontsize=8, alpha=0.5, color='red')

    plt.suptitle(f'Динамический спектр (глобальная нормализация)\n'
                f'{polarization} поляризация, разрешение: {common_times[1]-common_times[0]:.3f} сек × {all_freqs[1]-all_freqs[0]:.2f} МГц',
                fontsize=14, y=1.02)

    plt.tight_layout()

    # Сохраняем
    save_path = save_dir / f'dynamic_global_norm_kt{kt}_kf{kf}.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

    print(f"\n✅ График сохранён: {save_path}")

    return all_data, all_freqs, common_times


if __name__ == "__main__":
    plot_dynamic_global_norm(kt=64, kf=4, polarization='right', time_range=(0, 500))
    