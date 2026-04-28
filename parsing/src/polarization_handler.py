"""
Обработка переключений поляризации и определение переходных процессов
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class PolarizationBlock:
    """Информация об одном блоке непрерывной поляризации"""
    polarization: str  # 'left' или 'right'
    start_idx: int     # индекс первого спектра в блоке
    end_idx: int       # индекс последнего спектра в блоке
    length: int        # длина блока в спектрах


class PolarizationHandler:
    """
    Анализирует последовательность поляризаций и возвращает маску
    переходных процессов (спектры, которые нужно заменить на NaN)
    """

    def __init__(self, transient_spectra: int = 2):
        """
        Parameters:
        -----------
        transient_spectra : int
            Количество спектров в начале каждого блока,
            которые считаются переходными
        """
        self.transient_spectra = transient_spectra

    def process(self, pol_seq: np.ndarray) -> np.ndarray:
        """Возвращает булеву маску переходных процессов"""
        n = len(pol_seq)
        mask = np.zeros(n, dtype=bool)

        i = 0
        while i < n:
            if pol_seq[i] == '':
                i += 1
                continue
            start = i
            current = pol_seq[i]
            while i < n and pol_seq[i] == current:
                i += 1
            end = i - 1
            remove_end = min(start + self.transient_spectra, end + 1)
            mask[start:remove_end] = True

        return mask  # numpy array, а не dict!

    def get_blocks(self, pol_seq: np.ndarray) -> List[PolarizationBlock]:
        """
        Возвращает список всех блоков поляризации
        (полезно для анализа, не обязательно для обработки)
        """
        blocks = []
        i = 0
        n = len(pol_seq)

        while i < n:
            if pol_seq[i] == '':
                i += 1
                continue

            start = i
            current = pol_seq[i]

            while i < n and pol_seq[i] == current:
                i += 1
            end = i - 1

            blocks.append(PolarizationBlock(
                polarization=current,
                start_idx=start,
                end_idx=end,
                length=end - start + 1
            ))

        return blocks
