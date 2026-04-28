"""
Сборка полных спектров из фреймов с созданием единой временной шкалы
"""
import numpy as np
from typing import Dict, List, Optional
import logging

from radio_constants import HardwareConfig, RawFrame, ObservationMetadata
from frame_parser import FrameParser
from polarization_handler import PolarizationHandler

logger = logging.getLogger(__name__)


class SpectrumAssembler:
    """
    Собирает спектры из потока фреймов.
    """

    def __init__(self, parser: FrameParser,
                 good_bins_threshold: float = 0.5,
                 transient_spectra: int = 2):
        self.parser = parser
        self.good_bins_threshold = good_bins_threshold
        self.transient_spectra = transient_spectra
        self.pol_handler = PolarizationHandler(transient_spectra)
        self.results: Dict[int, dict] = {}
        self.metadata: Optional[ObservationMetadata] = None

    def process_all(self, show_progress: bool = True) -> ObservationMetadata:
        """Полная обработка файла"""
        # Шаг 1: Метаданные
        logger.info("Сбор метаданных...")
        self.metadata = self._collect_metadata()
        n_aver = self.metadata.n_aver_mode
        frames_per_spectrum = HardwareConfig.FFT_SIZE // (n_aver * HardwareConfig.BINS_PER_FRAME)
        n_active = len(self.metadata.active_bands)

        total_spectra = self.metadata.total_frames // frames_per_spectrum
        spectra_per_band = total_spectra // n_active

        logger.info(f"Каналов: {n_active}, спектров/канал: {spectra_per_band}")

        # Шаг 2: Инициализация
        self._init_arrays(self.metadata.active_bands, spectra_per_band, n_aver)

        # Шаг 3: Заполнение
        self._fill_arrays(frames_per_spectrum, show_progress)

        # Шаг 4: Обработка
        self._apply_polarization_masking()
        self._apply_good_bins_masking()
        self._add_time_axis()

        logger.info("Сборка завершена")
        return self.metadata

    def _collect_metadata(self) -> ObservationMetadata:
        """Собирает метаданные из первых фреймов"""
        from collections import Counter
        from radio_constants import get_observation_type

        self.parser._file_handle.seek(0)

        n_aver_counter = Counter()
        bands_seen = set()
        pols_seen = set()

        for i, frame in enumerate(self.parser.iterate_frames()):
            if i >= 1000:
                break
            n_aver_counter[frame.n_aver] += 1
            bands_seen.add(frame.band)
            pols_seen.add(frame.polarization)

        self.parser._file_handle.seek(0)

        total_frames = (getattr(self.parser, 'file_size', 0) //
                       HardwareConfig.FRAME_SIZE_BYTES)
        if total_frames == 0:
            for _ in self.parser.iterate_frames():
                total_frames += 1
            self.parser._file_handle.seek(0)

        return ObservationMetadata(
            file_path=self.parser.file_path,
            file_size=getattr(self.parser, 'file_size', 0),
            total_frames=total_frames,
            n_aver_mode=n_aver_counter.most_common(1)[0][0] if n_aver_counter else 128,
            active_bands=sorted(bands_seen),
            polarizations_present=sorted(pols_seen),
            observation_type=get_observation_type(self.parser.file_path)
        )

    def _init_arrays(self, bands: List[int], n_spectra: int, n_aver: int):
        """Инициализация массивов"""
        n_bins = HardwareConfig.FFT_SIZE // n_aver
        for band in bands:
            self.results[band] = {
                'polarization': np.full(n_spectra, '', dtype='<U5'),
                'power_left': np.full((n_spectra, n_bins), np.nan, dtype=np.float32),
                'power_right': np.full((n_spectra, n_bins), np.nan, dtype=np.float32),
                'good_left': np.full((n_spectra, n_bins), np.nan, dtype=np.float32),
                'good_right': np.full((n_spectra, n_bins), np.nan, dtype=np.float32),
                'frame_nums': np.zeros(n_spectra, dtype=int),
                'transition_mask': np.zeros(n_spectra, dtype=bool),
                'time': np.zeros(n_spectra, dtype=np.float64),
                'attenuators': np.zeros((n_spectra, 3), dtype=int),
            }

    def _fill_arrays(self, frames_per_spectrum: int, show_progress: bool):
        """Заполнение массивов данными"""
        current = {}
        idx = {band: 0 for band in self.results}

        it = self.parser.iterate_frames()
        if show_progress:
            from tqdm import tqdm
            it = tqdm(it, total=self.metadata.total_frames, desc="Сборка")

        for frame in it:
            band = frame.band
            if band not in self.results:
                continue

            current.setdefault(band, []).append(frame)

            if len(current[band]) == frames_per_spectrum:
                self._assemble(band, idx[band], current[band])
                idx[band] += 1
                current[band] = []

    def _assemble(self, band: int, i: int, frames: List[RawFrame]):
        """Сборка одного спектра"""
        if i >= len(self.results[band]['frame_nums']):
            return

        f0 = frames[0]
        res = self.results[band]

        power = np.concatenate([f.power for f in frames])
        # Было: kurtosis_fraction, стало: good_fraction
        good = np.concatenate([f.good_fraction for f in frames])

        res['polarization'][i] = f0.polarization
        res['frame_nums'][i] = f0.frame_num
        res['attenuators'][i] = f0.attenuators

        if f0.polarization == 'left':
            res['power_left'][i] = power
            res['good_left'][i] = good
        else:
            res['power_right'][i] = power
            res['good_right'][i] = good

    def _apply_polarization_masking(self):
        """Применение маски переходных процессов"""
        for band, res in self.results.items():
            pol_seq = res['polarization']
            # process() возвращает numpy array, не словарь!
            trans_mask = self.pol_handler.process(pol_seq)
            res['transition_mask'] = trans_mask

            left = (pol_seq == 'left')
            right = (pol_seq == 'right')

            res['power_left'][trans_mask & left] = np.nan
            res['power_right'][trans_mask & right] = np.nan
            res['good_left'][trans_mask & left] = np.nan
            res['good_right'][trans_mask & right] = np.nan

    def _apply_good_bins_masking(self):
        """Применение маски по доле хороших бинов"""
        for band, res in self.results.items():
            for pol in ['left', 'right']:
                power = res[f'power_{pol}']
                good = res[f'good_{pol}']
                power[good < self.good_bins_threshold] = np.nan

    def _add_time_axis(self):
        """Добавление временной шкалы"""
        for band, res in self.results.items():
            fs = HardwareConfig.SAMPLING_RATES.get(band, 5400) * 1e6
            dt = 1024 * 65536 / fs
            res['time'] = np.arange(len(res['polarization'])) * dt

    def get_results(self) -> Dict[int, dict]:
        return self.results
