"""
Главный скрипт для обработки данных радиометра 3-18 ГГц
"""
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
import logging
import sys

from radio_constants import BAND_TABLE
from frame_parser import FrameParser
from spectrum_assembler import SpectrumAssembler
from xarray_exporter import XArrayExporter

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger('radiometer')


class RadiometerDataProcessor:
    """Оркестратор обработки данных"""

    def __init__(self, raw_file_path: Path, output_dir: Path,
                 good_bins_threshold: float = 0.5,
                 transient_spectra: int = 2):
        self.raw_file_path = Path(raw_file_path)
        self.output_dir = Path(output_dir)
        self.good_bins_threshold = good_bins_threshold
        self.transient_spectra = transient_spectra

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.base_name = self.raw_file_path.stem.replace('.bin', '')
        self.netcdf_path = self.output_dir / f"{self.base_name}.nc"
        self.metadata_path = self.output_dir / f"{self.base_name}_metadata.txt"

    def process(self) -> None:
        """Полный цикл обработки файла"""
        start_time = datetime.now()

        file_size_gb = self.raw_file_path.stat().st_size / (1024**3)
        logger.info(f"Файл: {self.raw_file_path.name} ({file_size_gb:.2f} GB)")
        logger.info(f"Параметры: порог={self.good_bins_threshold}, "
                   f"переходных={self.transient_spectra}")

        with FrameParser(self.raw_file_path) as parser:
            assembler = SpectrumAssembler(
                parser,
                good_bins_threshold=self.good_bins_threshold,
                transient_spectra=self.transient_spectra
            )

            metadata = assembler.process_all(show_progress=True)
            metadata.transient_spectra = self.transient_spectra
            metadata.observation_date = self.base_name[:10]

            results = assembler.get_results()

        # Экспорт в NetCDF
        exporter = XArrayExporter(metadata)
        dataset = exporter.create_dataset(results)
        exporter.save_to_netcdf(dataset, self.netcdf_path)

        # Сохраняем метаданные
        self._save_metadata(metadata, assembler, results)

        elapsed = datetime.now() - start_time
        logger.info(f"Готово за {elapsed.total_seconds():.1f} сек → {self.netcdf_path.name}")

    def _save_metadata(self, metadata, assembler, results):
        """Сохраняет подробные метаданные в текстовый файл"""
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            # Основная информация
            f.write(f"Файл: {metadata.file_path}\n")
            f.write(f"Размер: {metadata.file_size / 1024 / 1024:.1f} MB\n")
            f.write(f"Всего фреймов: {metadata.total_frames}\n")
            f.write(f"n_aver: {metadata.n_aver_mode}\n")
            f.write(f"Порог качества: {self.good_bins_threshold}\n")
            f.write(f"Переходных спектров: {self.transient_spectra}\n")
            f.write(f"Активные каналы: {metadata.active_bands}\n")
            f.write(f"Поляризации: {metadata.polarizations_present}\n")
            f.write(f"Тип наблюдения: {metadata.observation_type}\n")
            f.write(f"Дата: {metadata.observation_date}\n")
            f.write(f"Создан: {datetime.now().isoformat()}\n")

            f.write("\n" + "=" * 60 + "\n")
            f.write("СТАТИСТИКА ПО КАНАЛАМ\n")
            f.write("=" * 60 + "\n")

            for band in sorted(results.keys()):
                res = results[band]

                # Расчет статистики прямо здесь
                total_spectra = len(res['time'])
                time_span = res['time'][-1] - res['time'][0]
                time_step = res['time'][1] - res['time'][0] if total_spectra > 1 else 0

                left_filled = (~np.isnan(res['power_left'])).sum()
                right_filled = (~np.isnan(res['power_right'])).sum()
                total_elements = res['power_left'].size

                left_percent = left_filled / total_elements * 100
                right_percent = right_filled / total_elements * 100

                transition = res['transition_mask'].sum()
                transition_percent = transition / total_spectra * 100

                f.write(f"\nКанал {band} ({BAND_TABLE[band].name}):\n")
                f.write(f"  Спектров: {total_spectra}\n")
                f.write(f"  Время записи: {time_span:.1f} сек\n")
                f.write(f"  Шаг по времени: {time_step:.6f} сек\n")
                f.write(f"  Левая поляризация заполнена: {left_percent:.1f}%\n")
                f.write(f"  Правая поляризация заполнена: {right_percent:.1f}%\n")
                f.write(f"  Переходных спектров: {transition} ({transition_percent:.1f}%)\n")

                # Аттенюаторы
                att = res['attenuators']
                f.write(f"  Аттенюаторы (первые 5):\n")
                for i in range(min(5, len(att))):
                    f.write(f"    {i}: att1={att[i, 0]}, att2={att[i, 1]}, att3={att[i, 2]}\n")

            # Статистика аттенюаторов
            f.write("\n" + "=" * 60 + "\n")
            f.write("СТАТИСТИКА АТТЕНЮАТОРОВ\n")
            f.write("=" * 60 + "\n")

            for band in sorted(results.keys()):
                att = results[band]['attenuators']
                if len(att) > 0:
                    f.write(f"\nКанал {band}:\n")
                    f.write(f"  att1: среднее={np.mean(att[:, 0]):.1f}, "
                            f"мин={np.min(att[:, 0])}, макс={np.max(att[:, 0])}\n")
                    f.write(f"  att2: среднее={np.mean(att[:, 1]):.1f}, "
                            f"мин={np.min(att[:, 1])}, макс={np.max(att[:, 1])}\n")
                    f.write(f"  att3: среднее={np.mean(att[:, 2]):.1f}, "
                            f"мин={np.min(att[:, 2])}, макс={np.max(att[:, 2])}\n")


def main():
    parser = argparse.ArgumentParser(description='Обработка данных радиометра 3-18 ГГц')
    parser.add_argument('input_file', type=str, help='Входной .bin файл')
    parser.add_argument('--output-dir', '-o', type=str, default='./processed',
                        help='Выходная папка')
    parser.add_argument('--threshold', '-t', type=float, default=0.5,
                        help='Порог для доли хороших бинов (0-1)')
    parser.add_argument('--transient', '-n', type=int, default=2,
                        help='Число переходных спектров')

    args = parser.parse_args()

    input_path = Path(args.input_file)
    if not input_path.exists():
        logger.error(f"Файл не найден: {input_path}")
        sys.exit(1)

    processor = RadiometerDataProcessor(
        raw_file_path=input_path,
        output_dir=Path(args.output_dir),
        good_bins_threshold=args.threshold,
        transient_spectra=args.transient
    )

    try:
        processor.process()
    except Exception as e:
        logger.exception("Ошибка")
        sys.exit(1)


if __name__ == '__main__':
    main()
