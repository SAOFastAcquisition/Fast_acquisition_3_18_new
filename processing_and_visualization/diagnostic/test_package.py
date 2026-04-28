"""
test_package.py - комплексное тестирование пакета processing_and_visualization
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from data_loader import DataLoader
from frequency_calculator import FrequencyCalculator, BAND_TABLE
from region_selector import RegionSelector, FreqRange, TimeRange


def test_all_modules():
    """
    Тестирование всех модулей пакета
    """
    print("\n" + "=" * 80)
    print("ТЕСТИРОВАНИЕ ПАКЕТА processing_and_visualization")
    print("=" * 80)

    # 1. ТЕСТ DATA_LOADER
    print("\n[1] ТЕСТ DATA_LOADER")
    print("-" * 40)

    data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc")
    loader = DataLoader(memory_limit_gb=12)
    ds = loader.load(data_path)

    if ds is None:
        print("❌ Ошибка загрузки данных")
        return

    print("✅ DataLoader: данные загружены")
    print(f"   Размерность: {ds.dims}")
    print(f"   Время: {ds.time.values[0]:.3f} - {ds.time.values[-1]:.3f} сек")

    # 2. ТЕСТ FREQUENCY_CALCULATOR
    print("\n[2] ТЕСТ FREQUENCY_CALCULATOR")
    print("-" * 40)

    calc = FrequencyCalculator(ds)

    # Тест для канала 6 (самый интересный)
    band = 6
    print(f"\n   Канал {band}: {BAND_TABLE[band].name}")

    # Проверяем обе шкалы
    nyq_freqs = calc.get_nyquist_frequencies(band, kf=1)
    useful_freqs = calc.get_useful_frequencies(band, kf=1)
    mask = calc.get_useful_mask(band, kf=1)

    print(f"   Зона Найквиста: {nyq_freqs[0]:.1f} - {nyq_freqs[-1]:.1f} МГц")
    print(f"   Полезная полоса: {useful_freqs[0]:.1f} - {useful_freqs[-1]:.1f} МГц")
    print(f"   Бинов в зоне Найквиста: {len(nyq_freqs)}")
    print(f"   Бинов в полезной полосе: {len(useful_freqs)}")
    print(f"   Шаг по частоте: {calc.get_frequency_step(band):.6f} МГц")

    # Проверяем поиск частоты
    test_freq = 14500
    idx, actual, in_useful = calc.get_frequency_bin(band, test_freq)
    print(f"\n   Поиск частоты {test_freq} МГц:")
    print(f"     бин {idx} = {actual:.2f} МГц")
    print(f"     в полезной полосе: {in_useful}")
    print(f"     ошибка: {abs(actual - test_freq):.3f} МГц")

    # 3. ТЕСТ REGION_SELECTOR
    print("\n[3] ТЕСТ REGION_SELECTOR")
    print("-" * 40)

    selector = RegionSelector(ds)

    # Тест 1: Выбор по частоте
    freq_range = FreqRange(14000, 15000)
    time_range = TimeRange(10, 20)

    region = selector.select_region(
        freq_range=freq_range,
        time_range=time_range,
        polarization='right'  # для t=10 правая активна
    )

    print("\n   Регион 14000-15000 МГц, 10-20 сек, правая поляризация:")
    selector.print_region_info(region)

    # Тест 2: Поиск каналов для широкого диапазона
    wide_range = FreqRange(5000, 17000)
    bands = selector.find_bands_for_freq_range(wide_range)
    print(f"\n   Каналы для диапазона {wide_range}: {bands}")

    # 4. ТЕСТ ИЗВЛЕЧЕНИЯ ДАННЫХ (вручную через xarray)
    print("\n[4] ТЕСТ ИЗВЛЕЧЕНИЯ СПЕКТРА")
    print("-" * 40)

    # Берём t=10 сек, правую поляризацию (где есть данные)
    time_idx = np.argmin(np.abs(ds.time.values - 10.0))
    power = ds.power.isel(band=6, polarization=1, time=time_idx).values

    print(f"   Спектр для t=10 сек, правая поляризация:")
    print(f"     всего бинов: {len(power)}")
    print(f"     NaN бинов: {np.isnan(power).sum()}")
    print(f"     min: {np.nanmin(power):.2e}")
    print(f"     max: {np.nanmax(power):.2e}")
    print(f"     mean: {np.nanmean(power):.2e}")

    # 5. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ
    print("\n[5] ВИЗУАЛИЗАЦИЯ")
    print("-" * 40)
    print("   Создание графика сравнения каналов...")

    # Создаём график
    fig, ax = plt.subplots(figsize=(14, 8))

    # Все каналы, которые есть в данных (1-7, кроме 0)
    channels_to_plot = [1, 2, 3, 4, 5, 6, 7]
    colors = ['blue', 'green', 'red', 'cyan', 'magenta', 'orange', 'purple']
    time_idx = np.argmin(np.abs(ds.time.values - 10.0))  # t=10 сек

    for i, band in enumerate(channels_to_plot):
        if band in ds.band.values:
            # Получаем данные
            power_band = ds.power.isel(band=band, polarization=1, time=time_idx).values

            # Получаем маску полезной полосы и применяем её
            mask_band = calc.get_useful_mask(band)
            power_useful = power_band[mask_band]
            freqs_useful = calc.get_useful_frequencies(band)

            # Рисуем
            ax.plot(freqs_useful, power_useful, color=colors[i - 1],
                    linewidth=1.5, label=f'Канал {band}: {BAND_TABLE[band].name} МГц')

    # Настройки графика
    ax.set_xlabel('Частота (МГц)', fontsize=12)
    ax.set_ylabel('Мощность', fontsize=12)
    ax.set_title(f'Спектры каналов 1-7, t=10 сек, правая поляризация\n(показана только полезная полоса каждого канала)',
                 fontsize=14)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='upper right', fontsize=10)

    # Добавим небольшую вертикальную разметку для ориентира
    ax.axvline(x=10000, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(x=12000, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(x=14000, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(x=16000, color='gray', linestyle=':', alpha=0.5)

    plt.tight_layout()
    plt.savefig('all_channels_comparison.png', dpi=150)
    plt.show()

    print("✅ График сохранён в all_channels_comparison.png")

    # 6. ИТОГИ
    print("\n" + "=" * 80)
    print("ИТОГИ ТЕСТИРОВАНИЯ")
    print("=" * 80)

    tests_passed = True

    # Проверка 1: Загрузка данных
    if ds is not None:
        print("✅ DataLoader: УСПЕШНО")
    else:
        print("❌ DataLoader: ОШИБКА")
        tests_passed = False

    # Проверка 2: Частотный калькулятор
    if abs(calc.get_frequency_step(6) - 10.546875) < 0.0001:
        print("✅ FrequencyCalculator: шаг корректен")
    else:
        print("❌ FrequencyCalculator: ошибка в шаге")
        tests_passed = False

    # Проверка 3: Регион селектор
    if len(region['bands']) > 0:
        print("✅ RegionSelector: регион выбран")
    else:
        print("❌ RegionSelector: регион не выбран")
        tests_passed = False

    # Проверка 4: Данные доступны
    if not np.all(np.isnan(power)):
        print("✅ Данные: спектр получен")
    else:
        print("❌ Данные: все NaN")
        tests_passed = False

    print("\n" + "=" * 80)
    if tests_passed:
        print("🎉 ВСЕ ТЕСТЫ ПРОЙДЕНЫ УСПЕШНО!")
    else:
        print("⚠️  НЕКОТОРЫЕ ТЕСТЫ НЕ ПРОЙДЕНЫ")
    print("=" * 80)

    return tests_passed


def test_with_different_kf():
    """
    Дополнительный тест с разными коэффициентами усреднения
    """
    print("\n" + "=" * 80)
    print("ТЕСТ С РАЗНЫМИ КОЭФФИЦИЕНТАМИ УСРЕДНЕНИЯ")
    print("=" * 80)

    data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc")
    loader = DataLoader(memory_limit_gb=12)
    ds = loader.load(data_path)

    calc = FrequencyCalculator(ds)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, kf in enumerate([1, 2, 4, 8]):
        ax = axes[idx]

        freqs = calc.get_useful_frequencies(6, kf)
        step = calc.get_frequency_step(6, kf)

        # Берём данные (нужно будет усреднить вручную или через ResolutionReducer)
        # Пока просто показываем шкалу
        ax.plot(freqs, np.ones_like(freqs) * idx, 'o-', markersize=3)
        ax.set_xlabel('Частота (МГц)')
        ax.set_title(f'kf={kf}, шаг={step:.3f} МГц, бинов={len(freqs)}')
        ax.grid(True, alpha=0.3)

    plt.suptitle('Частотные шкалы при разном kf (канал 6)')
    plt.tight_layout()
    plt.savefig('test_kf_comparison.png', dpi=150)
    plt.show()

    print("✅ Тест с разными kf завершён")


if __name__ == "__main__":
    # Запускаем основной тест
    success = test_all_modules()

    # Дополнительный тест
    test_with_different_kf()

    print("\n" + "=" * 80)
    print("ПАКЕТ ГОТОВ К ИСПОЛЬЗОВАНИЮ!")
    print("=" * 80)
