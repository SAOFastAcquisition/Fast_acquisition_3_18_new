"""
test_input_spectra.py - анализ спектра канала 6 для t=10 сек (правая поляризация)
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from data_loader import DataLoader

def analyze_channel6_t10():
    """
    Анализ канала 6 для t=10 сек (правая поляризация)
    """

    # Загружаем данные
    data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc")
    loader = DataLoader(memory_limit_gb=12)
    ds = loader.load(data_path)

    band = 6
    target_time = 10.0
    polarization = 'right'  # правая поляризация активна в t=10

    print(f"\n{'='*70}")
    print(f"АНАЛИЗ КАНАЛА 6, t={target_time} сек, {polarization} ПОЛЯРИЗАЦИЯ")
    print(f"{'='*70}")

    # Параметры канала 6 из BAND_TABLE
    nyquist_min = 13200  # МГц - начало зоны Найквиста
    nyquist_max = 15900  # МГц - конец зоны Найквиста
    useful_min = 13400   # МГц - начало полезной полосы
    useful_max = 15700   # МГц - конец полезной полосы

    n_bins = ds.dims['bin']  # 256

    # Частотная шкала для всей зоны Найквиста
    delta_f = (nyquist_max - nyquist_min) / n_bins  # 10.546875 МГц
    j = np.arange(n_bins)
    freqs_nyquist = nyquist_min + (j + 0.5) * delta_f

    print(f"\nПАРАМЕТРЫ КАНАЛА 6:")
    print(f"  Зона Найквиста: {nyquist_min} - {nyquist_max} МГц (ширина {nyquist_max-nyquist_min} МГц)")
    print(f"  Полезная полоса: {useful_min} - {useful_max} МГц (ширина {useful_max-useful_min} МГц)")
    print(f"  Защитные интервалы: слева {useful_min-nyquist_min} МГц, справа {nyquist_max-useful_max} МГц")
    print(f"  Количество бинов: {n_bins}")
    print(f"  Шаг по частоте: {delta_f:.6f} МГц")

    # Находим нужный момент времени
    time_idx = np.argmin(np.abs(ds.time.values - target_time))
    actual_time = ds.time.values[time_idx]

    # Получаем данные для правой поляризации
    power_data = ds.power.isel(band=band,
                               polarization=1,  # right
                               time=time_idx).values

    print(f"\nВремя: target={target_time} сек, факт={actual_time:.3f} сек (индекс {time_idx})")

    # Статистика
    n_nan = np.isnan(power_data).sum()
    n_valid = n_bins - n_nan

    # Бины в полезной полосе
    useful_mask = (freqs_nyquist >= useful_min) & (freqs_nyquist <= useful_max)
    power_useful = power_data[useful_mask]
    n_useful_nan = np.isnan(power_useful).sum()
    n_useful_valid = np.sum(useful_mask) - n_useful_nan

    print(f"\nДАННЫЕ:")
    print(f"  всего бинов: {n_bins}")
    print(f"  валидных бинов: {n_valid}/{n_bins} ({100*n_valid/n_bins:.1f}%)")
    print(f"  бинов в полезной полосе: {np.sum(useful_mask)}")
    print(f"  валидных в полезной: {n_useful_valid}/{np.sum(useful_mask)} ({100*n_useful_valid/np.sum(useful_mask):.1f}%)")

    if n_valid > 0:
        print(f"  мин: {np.nanmin(power_data):.2e}")
        print(f"  макс: {np.nanmax(power_data):.2e}")
        print(f"  среднее: {np.nanmean(power_data):.2e}")

    # Создаём графики
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Полный спектр (линейная шкала)
    ax1.plot(freqs_nyquist, power_data, 'b-', linewidth=1)
    ax1.set_xlabel('Частота (МГц)')
    ax1.set_ylabel('Мощность')
    ax1.set_title(f'Полный спектр (линейная шкала)\nКанал 6, t={actual_time:.3f} сек, правая поляризация')
    ax1.grid(True, alpha=0.3)
    ax1.axvline(useful_min, color='r', linestyle='--', alpha=0.7, label='полезная полоса')
    ax1.axvline(useful_max, color='r', linestyle='--', alpha=0.7)
    ax1.axvspan(nyquist_min, useful_min, alpha=0.2, color='red', label='защитный интервал')
    ax1.axvspan(useful_max, nyquist_max, alpha=0.2, color='red')
    ax1.legend(loc='upper right')

    # 2. Полный спектр (логарифмическая шкала)
    ax2.plot(freqs_nyquist, power_data, 'g-', linewidth=1)
    ax2.set_xlabel('Частота (МГц)')
    ax2.set_ylabel('Мощность (log)')
    ax2.set_title('Полный спектр (логарифмическая шкала)')
    ax2.grid(True, alpha=0.3)
    ax2.axvline(useful_min, color='r', linestyle='--', alpha=0.7)
    ax2.axvline(useful_max, color='r', linestyle='--', alpha=0.7)
    ax2.axvspan(nyquist_min, useful_min, alpha=0.2, color='red')
    ax2.axvspan(useful_max, nyquist_max, alpha=0.2, color='red')
    ax2.set_yscale('log')

    # 3. Только полезная полоса (линейная)
    ax3.plot(freqs_nyquist[useful_mask], power_data[useful_mask], 'r-', linewidth=1.5)
    ax3.set_xlabel('Частота (МГц)')
    ax3.set_ylabel('Мощность')
    ax3.set_title(f'Полезная полоса {useful_min}-{useful_max} МГц (линейная)')
    ax3.grid(True, alpha=0.3)

    # 4. Только полезная полоса (логарифмическая)
    ax4.plot(freqs_nyquist[useful_mask], power_data[useful_mask], 'm-', linewidth=1.5)
    ax4.set_xlabel('Частота (МГц)')
    ax4.set_ylabel('Мощность (log)')
    ax4.set_title('Полезная полоса (логарифмическая)')
    ax4.grid(True, alpha=0.3)
    ax4.set_yscale('log')

    plt.tight_layout()
    plt.savefig('channel6_t10_right_analysis.png', dpi=150)
    plt.show()

    # Дополнительно: зависимость от номера бина
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    bin_nums = np.arange(n_bins)

    ax1.plot(bin_nums, power_data, 'b-', linewidth=1)
    ax1.set_xlabel('Номер бина')
    ax1.set_ylabel('Мощность')
    ax1.set_title('Зависимость от номера бина (линейная)')
    ax1.grid(True, alpha=0.3)

    # Отмечаем границы полезной полосы в бинах
    first_useful_bin = np.where(useful_mask)[0][0]
    last_useful_bin = np.where(useful_mask)[0][-1]
    ax1.axvline(first_useful_bin, color='r', linestyle='--', alpha=0.7)
    ax1.axvline(last_useful_bin, color='r', linestyle='--', alpha=0.7)
    ax1.axvspan(0, first_useful_bin, alpha=0.2, color='red', label='защитные интервалы')
    ax1.axvspan(last_useful_bin, n_bins-1, alpha=0.2, color='red')
    ax1.legend()

    ax2.plot(bin_nums, power_data, 'g-', linewidth=1)
    ax2.set_xlabel('Номер бина')
    ax2.set_ylabel('Мощность (log)')
    ax2.set_title('Зависимость от номера бина (логарифмическая)')
    ax2.grid(True, alpha=0.3)
    ax2.axvline(first_useful_bin, color='r', linestyle='--', alpha=0.7)
    ax2.axvline(last_useful_bin, color='r', linestyle='--', alpha=0.7)
    ax2.axvspan(0, first_useful_bin, alpha=0.2, color='red')
    ax2.axvspan(last_useful_bin, n_bins-1, alpha=0.2, color='red')
    ax2.set_yscale('log')

    plt.tight_layout()
    plt.savefig('channel6_t10_bins_analysis.png', dpi=150)
    plt.show()

    # Информация о соответствии частота-бин
    print(f"\nСООТВЕТСТВИЕ ЧАСТОТА-БИН:")
    print(f"  Первый бин (0): {freqs_nyquist[0]:.2f} МГц")
    print(f"  Последний бин (255): {freqs_nyquist[-1]:.2f} МГц")
    print(f"  Первый бин полезной полосы: {first_useful_bin} = {freqs_nyquist[first_useful_bin]:.2f} МГц")
    print(f"  Последний бин полезной полосы: {last_useful_bin} = {freqs_nyquist[last_useful_bin]:.2f} МГц")
    print(f"  Бинов в полезной полосе: {last_useful_bin - first_useful_bin + 1}")

    return power_data, freqs_nyquist, useful_mask


if __name__ == "__main__":
    power, freqs, mask = analyze_channel6_t10()
