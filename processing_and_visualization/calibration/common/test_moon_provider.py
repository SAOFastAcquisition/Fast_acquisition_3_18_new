"""
test_moon_provider.py - тестирование CalibrationProvider для метода moon
"""
import sys
from pathlib import Path

# Добавляем путь к корню проекта
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from calibration.common.calibration_provider import CalibrationProvider


def test_moon_calibration():
    """Тестирует получение калибровки по Луне"""

    # Путь к хранилищу калибровок (корневая папка)
    storage_path = Path("G:/Fast_acquisition_3_18/2026/Calibration/Noise_gen")

    # Создаём провайдера
    provider = CalibrationProvider(storage_path)

    # Запрос калибровки по Луне
    print("\n" + "=" * 60)
    print("ТЕСТ: Калибровка по Луне")
    print("=" * 60)

    response = provider.get_calibration(
        method="moon",
        date="2026-03-19",
        azimuth="+00",
        n_aver=32,
        polarizations=["left"],
        channels=[2, 3, 4, 5, 6, 7]
    )

    print(f"Status: {response.get('status')}")

    if response['status'] == 'success':
        print(f"Method: {response.get('method')}")
        print(f"Date: {response.get('date')}")
        print(f"Azimuth: {response.get('azimuth')}")

        print("\nКалибровочные коэффициенты:")
        for pol in response['calibration']:
            print(f"  {pol.upper()}:")
            for ch, data in response['calibration'][pol].items():
                inv_k = data['inv_k']
                tsys = data['tsys']
                print(f"    {ch}: inv_k length={len(inv_k)}, tsys first 5={tsys[:5] if tsys else []}")

        if 'metadata' in response:
            print(f"\nМетаданные:")
            print(f"  temperature_model: {response['metadata'].get('temperature_model')}")
            print(f"  filter_params: {response['metadata'].get('filter_params')}")
    else:
        print(f"Error: {response.get('message')}")


def test_noise_gen_calibration():
    """Тестирует получение калибровки по ГШ (для сравнения)"""

    storage_path = Path("G:/Fast_acquisition_3_18/2026/Calibration/Noise_gen")
    provider = CalibrationProvider(storage_path)

    print("\n" + "=" * 60)
    print("ТЕСТ: Калибровка по ГШ (для сравнения)")
    print("=" * 60)

    response = provider.get_calibration(
        method="noise_gen",
        date="2026-03-19",
        n_aver=32,
        polarizations=["left"],
        channels=[2, 3, 4, 5, 6, 7]
    )

    print(f"Status: {response.get('status')}")

    if response['status'] == 'success':
        print(f"Method: {response.get('method')}")
        print(f"Date: {response.get('date')}")

        for pol in response['calibration']:
            print(f"  {pol.upper()}:")
            for ch, data in response['calibration'][pol].items():
                inv_k = data['inv_k']
                tsys = data['tsys']
                print(f"    {ch}: inv_k length={len(inv_k)}, tsys first 5={tsys[:5] if tsys else []}")
    else:
        print(f"Error: {response.get('message')}")


if __name__ == "__main__":
    # Тест калибровки по Луне
    test_moon_calibration()

    # Тест калибровки по ГШ (для сравнения)
    # test_noise_gen_calibration()