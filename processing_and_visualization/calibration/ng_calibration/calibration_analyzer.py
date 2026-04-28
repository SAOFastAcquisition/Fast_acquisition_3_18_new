"""
calibration_analyzer.py - анализ и сравнение калибровок
"""
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


class CalibrationAnalyzer:
    """Анализ и сравнение калибровок из хранилища"""

    def __init__(self, storage):
        self.storage = storage

    def compare_calibrations(self, dates: list, parameter: str = 'inv_k',
                             polarization: str = 'left', save_path: Path = None):
        """
        Сравнивает калибровки за разные даты

        Параметры:
        ----------
        dates : list
            Список дат для сравнения
        parameter : str
            'inv_k' или 'tsys'
        polarization : str
            'left' или 'right'
        """
        plt.figure(figsize=(12, 6))

        for date in dates:
            cal = self.storage.get_calibration(date)
            if cal and polarization in cal:
                data = cal[polarization]
                freqs = np.array(data['frequencies']) / 1000  # в ГГц
                values = np.array(data[parameter])

                plt.plot(freqs, values, linewidth=1.5, label=f"{date}")

        plt.xlabel('Частота (ГГц)')
        plt.ylabel('1/k' if parameter == 'inv_k' else 'T_сш (K)')
        plt.title(f'Сравнение калибровок ({polarization} поляризация)')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_timeline(self, parameter: str = 'inv_k', polarization: str = 'left'):
        """
        Визуализирует изменение параметра во времени
        """
        dates = self.storage.list_calibrations()
        if not dates:
            print("Нет калибровок в хранилище")
            return

        mean_values = []
        std_values = []

        for date in dates:
            cal = self.storage.get_calibration(date)
            if cal and polarization in cal:
                values = np.array(cal[polarization][parameter])
                mean_values.append(np.mean(values))
                std_values.append(np.std(values))

        plt.figure(figsize=(10, 6))
        plt.errorbar(range(len(dates)), mean_values, yerr=std_values,
                     fmt='o-', capsize=5, capthick=2)
        plt.xticks(range(len(dates)), dates, rotation=45)
        plt.ylabel('1/k' if parameter == 'inv_k' else 'T_сш (K)')
        plt.title(f'Изменение {parameter} во времени ({polarization} поляризация)')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

