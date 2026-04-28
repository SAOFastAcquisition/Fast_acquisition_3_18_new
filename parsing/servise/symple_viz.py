"""
Простой пример визуализации данных (полный массив)
"""
import xarray as xr
import numpy as np
from pathlib import Path
import sys
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from radio_constants import get_frequency_axis, BAND_TABLE

# Загружаем данные
ds = xr.open_dataset("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_03_22sun_conv/2026-03-22_08-04.nc")

print("Доступные полосы:", ds.band.values)
print("Временных отсчетов:", len(ds.time))
print("Частотных бинов:", len(ds.bin))
print(f"Время записи: {ds.time[0]:.1f} - {ds.time[-1]:.1f} сек")

# Выбираем полосу
target_band = 2
target_freq = 5950  # МГц

# Получаем частотную шкалу
n_aver = ds.attrs['n_aver']
freqs = get_frequency_axis(target_band, n_aver)
freq_idx = np.argmin(np.abs(freqs - target_freq))
actual_freq = freqs[freq_idx]

print(f"\nПолоса {target_band} ({BAND_TABLE[target_band].name})")
print(f"Диапазон: {freqs[0]:.1f} - {freqs[-1]:.1f} МГц")
print(f"Частота: {actual_freq:.1f} МГц (бин {freq_idx})")

# Получаем данные (ВСЕ точки)
left_values = ds.power.sel(band=target_band, polarization='left', bin=freq_idx).values
right_values = ds.power.sel(band=target_band, polarization='right', bin=freq_idx).values
time_values = ds.time.values

# Статистика
left_valid = left_values[~np.isnan(left_values)]
right_valid = right_values[~np.isnan(right_values)]

print(f"\nСтатистика:")
print(f"Левая:  {len(left_valid)}/{len(left_values)} не NaN ({len(left_valid)/len(left_values)*100:.1f}%)")
if len(left_valid) > 0:
    print(f"  мин={np.min(left_valid):.2e}, макс={np.max(left_valid):.2e}, "
          f"среднее={np.mean(left_valid):.2e}")

print(f"Правая: {len(right_valid)}/{len(right_values)} не NaN ({len(right_valid)/len(right_values)*100:.1f}%)")
if len(right_valid) > 0:
    print(f"  мин={np.min(right_valid):.2e}, макс={np.max(right_valid):.2e}, "
          f"среднее={np.mean(right_valid):.2e}")

# График для ВСЕХ точек
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True)

# Левая поляризация
ax1.plot(time_values, left_values, 'b-', linewidth=0.5, alpha=0.7)
ax1.set_ylabel('Мощность (левая)', fontsize=12)
ax1.set_title(f'Полоса {target_band} ({BAND_TABLE[target_band].name}), '
              f'частота {actual_freq:.1f} МГц', fontsize=14)
ax1.grid(True, alpha=0.3)

if len(left_valid) > 0:
    ax1.axhline(y=np.mean(left_valid), color='g', linestyle='--', alpha=0.5,
                label=f'среднее={np.mean(left_valid):.2e}')
    ax1.legend()

# Правая поляризация
ax2.plot(time_values, right_values, 'r-', linewidth=0.5, alpha=0.7)
ax2.set_xlabel('Время (с)', fontsize=12)
ax2.set_ylabel('Мощность (правая)', fontsize=12)
ax2.grid(True, alpha=0.3)

if len(right_valid) > 0:
    ax2.axhline(y=np.mean(right_valid), color='g', linestyle='--', alpha=0.5,
                label=f'среднее={np.mean(right_valid):.2e}')
    ax2.legend()

plt.tight_layout()
plt.show()

# Дополнительно: зум по времени (первые 10% для детального просмотра)
n_zoom = len(time_values) // 10
print(f"\nДетальный график (первые {n_zoom} отсчетов, ~{time_values[n_zoom]:.1f} сек)")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), sharex=True)

ax1.plot(time_values[:n_zoom], left_values[:n_zoom], 'b-', linewidth=0.8)
ax1.set_ylabel('Мощность (левая)')
ax1.set_title(f'Полоса {target_band}, частота {actual_freq:.1f} МГц (детально)')
ax1.grid(True, alpha=0.3)

ax2.plot(time_values[:n_zoom], right_values[:n_zoom], 'r-', linewidth=0.8)
ax2.set_xlabel('Время (с)')
ax2.set_ylabel('Мощность (правая)')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

