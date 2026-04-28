"""
Экспорт в xarray Dataset
"""
import numpy as np
import xarray as xr
from pathlib import Path
import logging
from datetime import datetime

from radio_constants import BAND_TABLE

logger = logging.getLogger(__name__)


class XArrayExporter:
    def __init__(self, metadata):
        self.metadata = metadata
        self.n_aver = metadata.n_aver_mode

    def create_dataset(self, assembled_results: dict) -> xr.Dataset:
        """Создает Dataset из чанков с использованием Dask"""
        import dask.array as da

        datasets = []

        for band, res in assembled_results.items():
            if not res.get('chunks'):
                continue

            band_info = BAND_TABLE[band]
            n_bins = res['n_bins']
            n_spectra = res['n_spectra']

            # Собираем чанки для каждой поляризации
            left_chunks = []
            right_chunks = []
            left_good_chunks = []
            right_good_chunks = []
            chunk_starts = []

            for chunk in res['chunks']:
                chunk_starts.append(chunk['start'])

                # Левая поляризация
                if chunk['power_left'].size > 0:
                    left_chunks.append(da.from_array(chunk['power_left'],
                                                     chunks=(len(chunk['power_left']), n_bins),
                                                     inline_array=True))
                    left_good_chunks.append(da.from_array(chunk['good_left'],
                                                          chunks=(len(chunk['power_left']), n_bins),
                                                          inline_array=True))
                else:
                    left_chunks.append(None)
                    left_good_chunks.append(None)

                # Правая поляризация
                if chunk['power_right'].size > 0:
                    right_chunks.append(da.from_array(chunk['power_right'],
                                                      chunks=(len(chunk['power_left']), n_bins),
                                                      inline_array=True))
                    right_good_chunks.append(da.from_array(chunk['good_right'],
                                                           chunks=(len(chunk['power_left']), n_bins),
                                                           inline_array=True))
                else:
                    right_chunks.append(None)
                    right_good_chunks.append(None)

            # Создаем полные массивы через concatenate
            power_left_parts = []
            power_right_parts = []
            good_left_parts = []
            good_right_parts = []

            prev_end = 0
            for i, start in enumerate(chunk_starts):
                # Добавляем NaN для пропусков между чанками (если есть)
                if start > prev_end:
                    gap = da.full((start - prev_end, n_bins), np.nan,
                                  chunks=(50000, n_bins), dtype=np.float32)
                    power_left_parts.append(gap)
                    power_right_parts.append(gap)
                    good_left_parts.append(gap)
                    good_right_parts.append(gap)

                # Добавляем данные чанка
                if left_chunks[i] is not None:
                    power_left_parts.append(left_chunks[i])
                    good_left_parts.append(left_good_chunks[i])
                else:
                    gap = da.full((res['chunks'][i]['end'] - start, n_bins), np.nan,
                                  chunks=(50000, n_bins), dtype=np.float32)
                    power_left_parts.append(gap)
                    good_left_parts.append(gap)

                if right_chunks[i] is not None:
                    power_right_parts.append(right_chunks[i])
                    good_right_parts.append(right_good_chunks[i])
                else:
                    gap = da.full((res['chunks'][i]['end'] - start, n_bins), np.nan,
                                  chunks=(50000, n_bins), dtype=np.float32)
                    power_right_parts.append(gap)
                    good_right_parts.append(gap)

                prev_end = res['chunks'][i]['end']

            # Добавляем NaN в конец если нужно
            if prev_end < n_spectra:
                gap = da.full((n_spectra - prev_end, n_bins), np.nan,
                              chunks=(50000, n_bins), dtype=np.float32)
                power_left_parts.append(gap)
                power_right_parts.append(gap)
                good_left_parts.append(gap)
                good_right_parts.append(gap)

            # Объединяем все части
            full_power_left = da.concatenate(power_left_parts, axis=0)
            full_power_right = da.concatenate(power_right_parts, axis=0)
            full_good_left = da.concatenate(good_left_parts, axis=0)
            full_good_right = da.concatenate(good_right_parts, axis=0)

            # Проверяем размер
            if len(full_power_left) != n_spectra:
                logger.warning(f"Band {band}: размер power_left {len(full_power_left)} != {n_spectra}")

            # Инверсия
            if band_info.inverted:
                full_power_left = full_power_left[:, ::-1]
                full_power_right = full_power_right[:, ::-1]
                full_good_left = full_good_left[:, ::-1]
                full_good_right = full_good_right[:, ::-1]

            # Объединяем поляризации
            power_data = da.stack([full_power_left, full_power_right], axis=0)
            good_data = da.stack([full_good_left, full_good_right], axis=0)

            # DataArray для мощности
            power_da = xr.DataArray(
                power_data,
                dims=['polarization', 'time', 'bin'],
                coords={
                    'polarization': ['left', 'right'],
                    'time': res['time'],
                    'bin': np.arange(n_bins),
                },
                name='power',
                attrs={
                    'units': 'arbitrary',
                    'description': 'Spectral power with NaN for inactive bands/polarizations'
                }
            )

            # DataArray для good_fraction
            good_da = xr.DataArray(
                good_data,
                dims=['polarization', 'time', 'bin'],
                coords={
                    'polarization': ['left', 'right'],
                    'time': res['time'],
                    'bin': np.arange(n_bins),
                },
                name='good_fraction',
                attrs={
                    'units': 'fraction',
                    'description': 'Fraction of good narrow bins (0-1)'
                }
            )

            # Маска переходных процессов
            transition_da = xr.DataArray(
                res['transition_mask'],
                dims=['time'],
                coords={'time': res['time']},
                name='transition_mask',
                attrs={
                    'description': f'True for transient spectra (first {self.metadata.transient_spectra} of each block)',
                    'transient_spectra': self.metadata.transient_spectra,
                }
            )

            # Номера фреймов
            frame_nums_da = xr.DataArray(
                res['frame_nums'],
                dims=['time'],
                coords={'time': res['time']},
                name='frame_numbers',
                attrs={'description': 'Frame number of first frame in each spectrum'}
            )

            # Dataset для текущего канала
            ds = xr.Dataset({
                'power': power_da,
                'good_fraction': good_da,
                'transition_mask': transition_da,
                'frame_numbers': frame_nums_da,
            })

            # Добавляем атрибуты канала
            ds.attrs['band'] = band
            ds.attrs['band_name'] = band_info.name
            ds.attrs['freq_min'] = band_info.freq_min
            ds.attrs['freq_max'] = band_info.freq_max
            ds.attrs['fs'] = band_info.fs
            ds.attrs['inverted'] = band_info.inverted

            datasets.append(ds)

        if not datasets:
            raise ValueError("Нет данных для экспорта")

        # Объединяем все каналы
        combined = xr.concat(datasets, dim='band', coords='minimal', compat='override')

        # Получаем список реальных каналов из объединенного Dataset
        actual_bands = combined.band.values

        # Добавляем информацию о полосах как координаты ТОЛЬКО для существующих каналов
        combined = combined.assign_coords(
            band_name=('band', [BAND_TABLE[b].name for b in actual_bands]),
            freq_min=('band', [BAND_TABLE[b].freq_min for b in actual_bands]),
            freq_max=('band', [BAND_TABLE[b].freq_max for b in actual_bands]),
            fs=('band', [BAND_TABLE[b].fs for b in actual_bands]),
            inverted=('band', [BAND_TABLE[b].inverted for b in actual_bands]),
        )

        # Глобальные атрибуты
        combined.attrs = {
            'n_aver': self.n_aver,
            'total_frames': self.metadata.total_frames,
            'good_bins_threshold': getattr(self.metadata, 'good_bins_threshold', 0.5),
            'transient_spectra': getattr(self.metadata, 'transient_spectra', 2),
            'observation_type': self.metadata.observation_type,
            'file_path': str(self.metadata.file_path),
            'creation_time': datetime.now().isoformat(),  # используем текущее время
            'instrument': 'Radiometer 3-18 GHz',
            'actual_bands': list(actual_bands),
        }

        return combined

    def save_to_netcdf(self, ds: xr.Dataset, output_path: Path):
        """Сохраняет Dataset в NetCDF с чанкованием"""
        logger.info(f"Сохранение в {output_path}")

        # Получаем реальные размерности
        n_time = len(ds.time)
        n_bin = len(ds.bin)

        # Настройки сжатия и чанкования
        encoding = {}
        for var in ds.data_vars:
            if var in ['power', 'good_fraction']:
                # Размерность: (polarization, time, bin)
                encoding[var] = {
                    'zlib': True,
                    'complevel': 4,
                    'chunksizes': (1, min(50000, n_time), n_bin)  # гарантируем правильный размер
                }
            elif var in ['transition_mask', 'frame_numbers']:
                # Размерность: (band, time)
                encoding[var] = {
                    'zlib': True,
                    'complevel': 4,
                    'chunksizes': (1, min(50000, n_time))
                }
            else:
                encoding[var] = {'zlib': True, 'complevel': 4}

        try:
            ds.to_netcdf(output_path, encoding=encoding)
            logger.info(f"Сохранено. Размер: {output_path.stat().st_size / 1e6:.1f} MB")
        except Exception as e:
            logger.error(f"Ошибка при сохранении: {e}")
            # Пробуем без чанкования
            logger.info("Пробуем сохранить без чанкования...")
            ds.to_netcdf(output_path)
            logger.info(f"Сохранено без чанкования. Размер: {output_path.stat().st_size / 1e6:.1f} MB")

    # def save_to_netcdf(self, ds: xr.Dataset, output_path: Path):
    #     logger.info(f"Сохранение в {output_path}")
    #     comp = dict(zlib=True, complevel=4)
    #     encoding = {var: comp for var in ds.data_vars}
    #     ds.to_netcdf(output_path, encoding=encoding)
    #     logger.info(f"Сохранено. Размер: {output_path.stat().st_size / 1e6:.1f} MB")
