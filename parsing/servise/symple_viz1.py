"""
Простой пример визуализации данных
"""
import xarray as xr
import numpy as np
from pathlib import Path
import sys
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from radio_constants import get_frequency_axis

# Загружаем данные
ds = xr.open_dataset("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc")

# Выбираем полосу с данными
target_band = 7
target_freq = 17000  # МГц

# Получаем частотную шкалу (full_band больше нет!)
n_aver = ds.attrs['n_aver']
freqs = get_frequency_axis(target_band, n_aver)  # убрали full_band
freq_idx = np.argmin(np.abs(freqs - target_freq))
actual_freq = freqs[freq_idx]

print(f"Полоса {target_band}, частота {actual_freq:.1f} МГц (бин {freq_idx})")
print(f"Доступные частоты: {freqs[0]:.1f} - {freqs[-1]:.1f} МГц")

# Получаем данные
left_data = ds.power.sel(band=target_band, polarization='left', bin=freq_idx).values
right_data = ds.power.sel(band=target_band, polarization='right', bin=freq_idx).values
time = ds.time.values

# Статистика
print(f"Левая:  {np.sum(~np.isnan(left_data))}/{len(left_data)} не NaN")
print(f"Правая: {np.sum(~np.isnan(right_data))}/{len(right_data)} не NaN")

# Покажем только первые 500 точек
n_show = 500

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

ax1.plot(time[:n_show], left_data[:n_show], 'b-', linewidth=1, alpha=0.7)
ax1.set_ylabel('Мощность (левая)')
ax1.set_title(f'Полоса {target_band} ({freqs[0]:.0f}-{freqs[-1]:.0f} МГц), '
             f'частота {actual_freq:.1f} МГц (первые {n_show} отсчетов)')
ax1.grid(True, alpha=0.3)

ax2.plot(time[:n_show], right_data[:n_show], 'r-', linewidth=1, alpha=0.7)
ax2.set_xlabel('Время (с)')
ax2.set_ylabel('Мощность (правая)')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()