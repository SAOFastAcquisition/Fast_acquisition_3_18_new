"""
data_loader.py - загрузчик с поддержкой чанков и fallback режимом
"""
import numpy as np
import xarray as xr
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Union
import warnings
import sys

# Проверяем наличие dask
try:
    import dask
    import dask.array as da
    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False
    print("⚠️  Dask не установлен. Данные будут загружаться целиком в память.")
    print("   Для работы с большими файлами рекомендуется: pip install dask[array]")

warnings.filterwarnings('ignore')

@dataclass
class FreqRange:
    """Диапазон частот в МГц"""
    min_mhz: float
    max_mhz: float

    def __post_init__(self):
        if self.min_mhz >= self.max_mhz:
            raise ValueError(f"min_mhz ({self.min_mhz}) должно быть меньше max_mhz ({self.max_mhz})")

    def __str__(self):
        return f"{self.min_mhz:.1f}-{self.max_mhz:.1f} МГц"

@dataclass
class TimeRange:
    """Диапазон времени в секундах"""
    min_sec: float
    max_sec: float

    def __post_init__(self):
        if self.min_sec >= self.max_sec:
            raise ValueError(f"min_sec ({self.min_sec}) должно быть меньше max_sec ({self.max_sec})")

    def __str__(self):
        return f"{self.min_sec:.1f}-{self.max_sec:.1f} с"


class DataLoader:
    """
    Загрузчик данных с поддержкой чанков (если есть dask)
    """

    # Параметры по умолчанию для чанков
    DEFAULT_CHUNKS = {
        'band': 1,
        'polarization': 2,
        'time': 5000,
        'bin': 256
    }

    def __init__(self, memory_limit_gb: float = 12.0):
        """
        Параметры:
        ----------
        memory_limit_gb : float
            Максимальный объем RAM для использования (в ГБ)
        """
        self.memory_limit = memory_limit_gb * 1024**3
        self.loaded_data = None
        self.file_info = {}

    def load(self, filepath: Union[str, Path], chunks: Optional[Dict] = None) -> xr.Dataset:
        """
        Загружает данные из NetCDF файла

        Параметры:
        ----------
        filepath : str или Path
            Путь к файлу
        chunks : dict, optional
            Словарь с размерами чанков. Если None, используются DEFAULT_CHUNKS
            Если DASK_AVAILABLE = False, параметр chunks игнорируется

        Returns:
        --------
        xr.Dataset
            Загруженные данные
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Файл не найден: {filepath}")

        print(f"Загрузка данных из: {filepath}")
        print("-" * 50)

        file_size_gb = filepath.stat().st_size / 1024**3
        print(f"Размер файла: {file_size_gb:.2f} ГБ")

        # Загружаем с чанками только если есть dask
        if DASK_AVAILABLE and chunks is not None:
            chunks = self._adapt_chunks(chunks.copy(), file_size_gb)
            print(f"Размеры чанков: {chunks}")
            ds = xr.open_dataset(filepath, chunks=chunks, engine='netcdf4')
        else:
            if not DASK_AVAILABLE and chunks is not None:
                print("⚠️  Dask не установлен, загрузка без чанков (вся память сразу)")
            ds = xr.open_dataset(filepath, engine='netcdf4')

        # Добавляем метаинформацию
        ds.attrs['source_file'] = str(filepath)
        ds.attrs['file_size_gb'] = file_size_gb
        if DASK_AVAILABLE and chunks is not None:
            ds.attrs['chunk_info'] = chunks

        # Проверяем структуру данных
        self._validate_dataset(ds)

        # Сохраняем информацию
        self.loaded_data = ds
        self.file_info = {
            'path': filepath,
            'size_gb': file_size_gb,
            'dask_available': DASK_AVAILABLE,
            'dimensions': dict(ds.dims)
        }

        # self._print_dataset_info(ds)

        return ds

    def _adapt_chunks(self, chunks: Dict, file_size_gb: float) -> Dict:
        """Адаптирует размер чанков под размер файла"""

        # Для очень больших файлов уменьшаем чанки по времени
        if file_size_gb > 20:
            chunks['time'] = max(2000, chunks.get('time', 5000) // 2)
            print(f"  Большой файл (>20 ГБ): уменьшен размер чанков по времени до {chunks['time']}")
        elif file_size_gb > 10:
            chunks['time'] = max(3000, chunks.get('time', 5000))

        # Проверяем размер чанка (примерная оценка)
        chunk_size_bytes = chunks['time'] * 2 * 256 * 4  # time * pol * bin * 4 bytes
        min_chunk_size = 50 * 1024**2  # 50 МБ

        if chunk_size_bytes < min_chunk_size:
            factor = min_chunk_size // chunk_size_bytes + 1
            chunks['time'] = chunks['time'] * factor
            print(f"  Увеличен размер чанков до ~{chunk_size_bytes*factor/1024**2:.0f} МБ")

        return chunks

    def _validate_dataset(self, ds: xr.Dataset):
        """Проверяет структуру загруженных данных"""

        required_coords = ['band', 'polarization', 'time', 'bin',
                          'band_name', 'freq_min', 'freq_max', 'fs', 'inverted']
        required_vars = ['power', 'kurtosis', 'transition_mask', 'frame_numbers']

        missing = []
        for coord in required_coords:
            if coord not in ds.coords:
                missing.append(f"координата {coord}")

        for var in required_vars:
            if var not in ds.data_vars:
                missing.append(f"переменная {var}")

        if missing:
            print(f"⚠️  Отсутствуют: {', '.join(missing)}")

        # Проверяем атрибуты
        if 'n_aver' not in ds.attrs:
            print("⚠️  Отсутствует атрибут n_aver, будет использовано значение по умолчанию 128")
            ds.attrs['n_aver'] = 128

    def _print_dataset_info(self, ds: xr.Dataset):
        """Выводит информацию о загруженном датасете"""
        print("\nСтруктура данных:")
        print(f"  Каналы: {ds.dims['band']} ({list(ds.band.values)})")
        print(f"  Поляризации: {list(ds.polarization.values)}")
        print(f"  Время: {ds.dims['time']} отсчетов")
        print(f"  Частотные бины: {ds.dims['bin']} на канал")

        # Оценка памяти
        total_elements = (ds.dims['band'] * ds.dims['polarization'] *
                         ds.dims['time'] * ds.dims['bin'])
        memory_gb = total_elements * 4 / 1024**3  # float32 = 4 байта
        print(f"  Полный размер в памяти: {memory_gb:.2f} ГБ")

        if memory_gb > self.memory_limit / 1024**3:
            print(f"  ⚠️  Данные ({memory_gb:.2f} ГБ) превышают лимит памяти ({self.memory_limit/1024**3:.2f} ГБ)")
            if DASK_AVAILABLE:
                print("     Используются ленивые вычисления (Dask)")
            else:
                print("     !!! Установите dask для работы с большими файлами")

        # Информация о каналах (первые несколько)
        print(f"\nИнформация о каналах (первые 3):")
        for band in ds.band.values[:3]:
            name = ds.band_name.sel(band=band).item()
            f_min = ds.freq_min.sel(band=band).item()
            f_max = ds.freq_max.sel(band=band).item()
            fs = ds.fs.sel(band=band).item()
            inv = ds.inverted.sel(band=band).item()
            print(f"  Канал {band}: {name} | {f_min:.0f}-{f_max:.0f} МГц | fs={fs} МГц | инв={inv}")

    def get_info(self) -> Dict:
        """Возвращает информацию о загруженных данных"""
        return self.file_info.copy()

    def unload(self):
        """Выгружает данные из памяти"""
        if self.loaded_data is not None:
            self.loaded_data.close()
            self.loaded_data = None
            self.file_info = {}
            print("Данные выгружены")


# ============================================================================
# ТЕСТИРОВАНИЕ
# ============================================================================

if __name__ == "__main__":
    # Правильный путь к конвертированным данным
    data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc")

    print(f"Проверка наличия dask: {'✅ установлен' if DASK_AVAILABLE else '❌ не установлен'}")
    print()

    # Создаём загрузчик
    loader = DataLoader(memory_limit_gb=12)

    try:
        # Загружаем данные
        ds = loader.load(data_path)

        print("\n" + "="*60)
        print("✅ ДАННЫЕ УСПЕШНО ЗАГРУЖЕНЫ")
        print("="*60)

        # Показываем первые временные отсчеты
        print(f"\nПервые 5 временных отсчетов (сек):")
        print(ds.time.values[:5])

        # Показываем атрибуты
        print(f"\nАтрибуты наблюдения:")
        print(f"  n_aver = {ds.attrs.get('n_aver', 'не указан')}")
        print(f"  threshold = {ds.attrs.get('good_bins_threshold', 'не указан')}")

        # Небольшой тест доступа к данным
        print(f"\nТест доступа к данным:")
        test_data = ds.power.isel(band=0, polarization=0, time=0, bin=0)
        print(f"  power[0,0,0,0] = {test_data.values:.3f}")

    except Exception as e:
        print(f"\n❌ Ошибка при загрузке: {e}")
        import traceback
        traceback.print_exc()
        pass
