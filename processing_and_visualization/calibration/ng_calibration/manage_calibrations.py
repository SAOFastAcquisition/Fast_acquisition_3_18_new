#!/usr/bin/env python
"""
manage_calibrations.py - управление историей калибровок
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from calibration_storage import CalibrationStorage
from calibration_analyzer import CalibrationAnalyzer


def main():
    storage_path = Path("G:/Fast_acquisition_3_18/2026/Calibration/Noise_gen")
    storage = CalibrationStorage(storage_path)
    analyzer = CalibrationAnalyzer(storage)

    while True:
        print("\n" + "=" * 50)
        print("УПРАВЛЕНИЕ КАЛИБРОВКАМИ")
        print("=" * 50)
        print("1. Показать все калибровки")
        print("2. Добавить комментарий")
        print("3. Сравнить калибровки")
        print("4. Показать тренды")
        print("5. Экспортировать калибровку")
        print("6. Удалить калибровку")
        print("0. Выход")

        choice = input("\nВыберите действие: ")

        if choice == '1':
            storage.print_summary()

        elif choice == '2':
            date = input("Введите дату (ГГГГ-ММ-ДД): ")
            comment = input("Введите комментарий: ")
            storage.update_comment(date, comment)

        elif choice == '3':
            dates_input = input("Введите даты через запятую: ")
            dates = [d.strip() for d in dates_input.split(',')]
            param = input("Параметр (inv_k/tsys): ")
            pol = input("Поляризация (left/right): ")
            analyzer.compare_calibrations(dates, param, pol)

        elif choice == '4':
            param = input("Параметр (inv_k/tsys): ")
            pol = input("Поляризация (left/right): ")
            analyzer.plot_timeline(param, pol)

        elif choice == '5':
            date = input("Введите дату: ")
            output_dir = input("Путь для экспорта: ")
            storage.export_to_netcdf(date, Path(output_dir))

        elif choice == '6':
            date = input("Введите дату для удаления: ")
            confirm = input(f"Удалить калибровку за {date}? (y/n): ")
            if confirm.lower() == 'y':
                storage.delete_calibration(date)

        elif choice == '0':
            break


if __name__ == "__main__":
    main()