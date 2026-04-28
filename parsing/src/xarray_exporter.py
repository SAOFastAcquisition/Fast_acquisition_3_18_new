"""
Экспорт в xarray Dataset
"""
import numpy as np
import xarray as xr
from pathlib import Path
import logging

from radio_constants import BAND_TABLE

logger = logging.getLogger(__name__)


class XArrayExporter:
    def __init__(self, metadata):
        self.metadata = metadata
        self.n_aver = metadata.n_aver_mode

    def create_dataset(self, assembled_results: dict) -> xr.Dataset:
        datasets = []

        # Создаем пустые массивы для всех 8 каналов
        all_bands = list(range(8))

        # Берем размерности из первого непустого результата
        sample_band = next(iter(assembled_results.values()))
        n_time = len(sample_band['time'])
        n_bins = sample_band['power_left'].shape[1]

        # Инициализируем массивы для всех каналов с NaN
        power_data = np.full((8, 2, n_time, n_bins), np.nan, dtype=np.float32)
        good_data = np.full((8, 2, n_time, n_bins), np.nan, dtype=np.float32)
        trans_mask = np.zeros((8, n_time), dtype=bool)
        frame_nums = np.zeros((8, n_time), dtype=int)

        # Заполняем только те каналы, которые есть в данных
        for band, result in assembled_results.items():
            band_idx = int(band)

            # Применяем инверсию если нужно
            band_info = BAND_TABLE[band_idx]
            power_left = result['power_left']
            power_right = result['power_right']
            good_left = result['good_left']
            good_right = result['good_right']

            if band_info.inverted:
                power_left = power_left[:, ::-1]
                power_right = power_right[:, ::-1]
                good_left = good_left[:, ::-1]
                good_right = good_right[:, ::-1]

            # Заполняем массивы
            power_data[band_idx, 0] = power_left
            power_data[band_idx, 1] = power_right
            good_data[band_idx, 0] = good_left
            good_data[band_idx, 1] = good_right
            trans_mask[band_idx] = result['transition_mask']
            frame_nums[band_idx] = result['frame_nums']

        # Создаем DataArray
        power_da = xr.DataArray(
            power_data,
            dims=['band', 'polarization', 'time', 'bin'],
            coords={
                'band': all_bands,
                'polarization': ['left', 'right'],
                'time': sample_band['time'],
                'bin': np.arange(n_bins),
            },
            name='power'
        )

        good_da = xr.DataArray(
            good_data,
            dims=['band', 'polarization', 'time', 'bin'],
            coords={
                'band': all_bands,
                'polarization': ['left', 'right'],
                'time': sample_band['time'],
                'bin': np.arange(n_bins),
            },
            name='good_fraction'
        )

        # Создаем Dataset
        ds = xr.Dataset({
            'power': power_da,
            'good_fraction': good_da,
            'transition_mask': (['band', 'time'], trans_mask),
            'frame_numbers': (['band', 'time'], frame_nums),
        })

        # Добавляем информацию о каждой полосе
        ds = ds.assign_coords(
            band_name=('band', [BAND_TABLE[b].name for b in all_bands]),
            freq_min=('band', [BAND_TABLE[b].freq_min for b in all_bands]),
            freq_max=('band', [BAND_TABLE[b].freq_max for b in all_bands]),
            fs=('band', [BAND_TABLE[b].fs for b in all_bands]),
            inverted=('band', [BAND_TABLE[b].inverted for b in all_bands]),
        )

        # Атрибуты
        ds.attrs = {
            'n_aver': self.n_aver,
            'total_frames': self.metadata.total_frames,
            'good_bins_threshold': getattr(self.metadata, 'good_bins_threshold', 0.5),
            'transient_spectra': getattr(self.metadata, 'transient_spectra', 2),
            'observation_type': self.metadata.observation_type,
            'file_path': str(self.metadata.file_path),
        }

        return ds

    def save_to_netcdf(self, ds: xr.Dataset, output_path: Path):
        logger.info(f"Сохранение в {output_path}")
        comp = dict(zlib=True, complevel=4)
        encoding = {var: comp for var in ds.data_vars}
        ds.to_netcdf(output_path, encoding=encoding)
        logger.info(f"Сохранено. Размер: {output_path.stat().st_size / 1e6:.1f} MB")
