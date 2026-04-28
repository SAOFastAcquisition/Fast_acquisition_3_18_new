"""
test_calibrated_loader.py - тестирование CalibratedDataLoader
"""
from pathlib import Path
import numpy as np
from calibrated_loader import CalibratedDataLoader

# Путь к хранилищу калибровок
calibration_storage = Path("G:/Fast_acquisition_3_18/2026/Calibration/Noise_gen")

# Путь к данным
data_path = Path("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_03_19moon_conv/2026-03-19_01.nc")

# Создаём загрузчик
loader = CalibratedDataLoader(calibration_storage)

# Загружаем с интерактивным запросом
ds = loader.load(data_path)

print("\n📊 Статистика калиброванных данных (power):")
for band in [2, 3, 4, 5, 6, 7]:
    band_idx = list(ds.band.values).index(band)
    power_band = ds.power.values[band_idx, 0, :, :]  # left polarization
    print(f"   Канал {band}: min={np.nanmin(power_band):.2f}, max={np.nanmax(power_band):.2f}, "
          f"mean={np.nanmean(power_band):.2f}, NaN={np.isnan(power_band).sum()}")

# После загрузки ds
print("\n🔍 Диагностика сырых данных:")
for band in [2, 3, 4, 5, 6, 7]:
    band_idx = list(ds.band.values).index(band)
    power_band = ds.power.values[band_idx, 0, :, :]  # left polarization
    print(f"   Канал {band}: power min={np.nanmin(power_band):.3e}, max={np.nanmax(power_band):.3e}, NaN={np.isnan(power_band).sum()}")

# Выводим информацию
print(f"\n📊 Результат:")
print(f"   calibrated: {ds.attrs.get('calibrated')}")
if ds.attrs.get('calibrated'):
    print(f"   метод: {ds.attrs.get('calibration_method')}")
    print(f"   дата: {ds.attrs.get('calibration_date')}")
print(f"   power shape: {ds.power.shape}")
print(f"   power stats: min={ds.power.values.min():.2e}, max={ds.power.values.max():.2e}")
