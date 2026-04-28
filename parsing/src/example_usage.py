"""
Пример использования системы обработки
"""
from pathlib import Path
import sys
import time
import numpy as np
import xarray as xr
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from process_radiometer_data import RadiometerDataProcessor
from frame_parser import FrameParser
from radio_constants import HardwareConfig


def main():
    measure_kind = 'moon'
    primary_file = '2026-03-19+04'
    date = primary_file[:10].replace("-", "_", 2)

    # Пути к файлам
    input_file = Path(f"G:/Fast_acquisition_3_18/2026/Primary_data_3_18/{date}{measure_kind}/{primary_file}.bin.gz")
    output_file = Path(f"G:/Fast_acquisition_3_18/2026/Converted_data_3_18/{date}{measure_kind}_conv/{primary_file}.nc")
    output_dir = output_file.parent

    print("=" * 60)
    print("РАДИОМЕТР 3-18 ГГЦ - ОБРАБОТКА ДАННЫХ")
    print("=" * 60)
    print(f"Входной файл:  {input_file}")
    print(f"Выходной файл: {output_file}")
    print(f"Размер файла:  {input_file.stat().st_size / 1024 ** 3:.2f} GB")
    print("=" * 60)

    if not input_file.exists():
        print(f"Ошибка: файл не найден")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # ========== ДИАГНОСТИКА ИСХОДНЫХ ДАННЫХ ==========
    print("\n=== ДИАГНОСТИКА ИСХОДНЫХ ДАННЫХ ===\n")

    with FrameParser(input_file) as parser:
        # Определяем n_aver
        n_aver_sample = None
        for frame in parser.iterate_frames():
            n_aver_sample = frame.n_aver
            break

        frames_per_spectrum = HardwareConfig.FFT_SIZE // (n_aver_sample * HardwareConfig.BINS_PER_FRAME)
        print(f"n_aver = {n_aver_sample}")
        print(f"frames_per_spectrum = {frames_per_spectrum}")

        # Сброс указателя
        parser._file_handle.seek(0)

        # Сбор статистики
        band_frame_counts = defaultdict(int)
        polarization_counts = defaultdict(int)
        last_pol = {}
        pol_switch_count = defaultdict(int)

        for frame in parser.iterate_frames():
            band = frame.band
            band_frame_counts[band] += 1
            polarization_counts[(band, frame.polarization)] += 1

            if band in last_pol and last_pol[band] != frame.polarization:
                pol_switch_count[band] += 1
            last_pol[band] = frame.polarization

        print("\n=== СТАТИСТИКА ПО КАНАЛАМ ===")
        for band in sorted(band_frame_counts.keys()):
            total_frames = band_frame_counts[band]
            n_spectra = total_frames // frames_per_spectrum
            left = polarization_counts.get((band, 'left'), 0)
            right = polarization_counts.get((band, 'right'), 0)
            switches = pol_switch_count.get(band, 0)

            print(f"\nКанал {band}:")
            print(f"  Всего фреймов: {total_frames}")
            print(f"  Спектров: {n_spectra}")
            print(f"  Левая поляризация: {left} фреймов")
            print(f"  Правая поляризация: {right} фреймов")
            print(f"  Переключений поляризации: {switches}")

            if band == 2:
                dt2 = 1024 * 65536 / (4800e6)
                expected_spectra = int(1044 / dt2)  # примерное время наблюдения
                print(f"  Ожидаемое кол-во спектров (при dt=0.01398): ~{expected_spectra}")

        print("\n=== КОНЕЦ ДИАГНОСТИКИ ===\n")

    # ========== ОСНОВНАЯ ОБРАБОТКА ==========

    # Параметры обработки
    processor = RadiometerDataProcessor(
        raw_file_path=input_file,
        output_dir=output_dir,
        good_bins_threshold=0.5,
        transient_spectra=2
    )

    print("\n🚀 Запуск обработки...\n")
    start = time.time()

    processor.process()

    elapsed = time.time() - start
    print(f"\n✅ Готово за {elapsed:.1f} сек")
    print(f"📁 Результат: {output_file}")

    # После обработки
    ds = xr.open_dataset(output_file)
    print("\n=== ПРОВЕРКА СТРУКТУРЫ ===")
    print(f"band values: {ds.band.values}")
    print(f"active_bands (из атрибутов): {ds.attrs.get('active_bands')}")
    print(f"power shape: {ds.power.shape}")

    # Проверка наличия данных в каналах
    for b in ds.band.values:
        data = ds.power.sel(band=b, polarization='left')
        n_valid = np.sum(~np.isnan(data.values))
        print(f"band {b}: {n_valid} / {data.size} не NaN ({n_valid / data.size * 100:.1f}%)")


if __name__ == '__main__':
    main()