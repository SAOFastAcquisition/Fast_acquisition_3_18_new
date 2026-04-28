"""
Диагностика структуры Dataset
"""
import xarray as xr
from pathlib import Path

# Загружаем данные
ds = xr.open_dataset("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc")

print("=" * 50)
print("ПОЛНАЯ ИНФОРМАЦИЯ О DATASET")
print("=" * 50)
print(ds)

print("\n" + "=" * 50)
print("ИЗМЕРЕНИЯ (dimensions):")
print(ds.dims)

print("\n" + "=" * 50)
print("ПЕРЕМЕННЫЕ (data variables):")
for var in ds.data_vars:
    print(f"  {var}: {ds[var].dims}")

print("\n" + "=" * 50)
print("КООРДИНАТЫ (coordinates):")
for coord in ds.coords:
    print(f"  {coord}: {ds[coord].values[:5]}...")

print("\n" + "=" * 50)
print("АТРИБУТЫ:")
for attr in ds.attrs:
    print(f"  {attr}: {ds.attrs[attr]}")
