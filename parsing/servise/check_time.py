"""
Проверка заполненности данных по времени
"""
import xarray as xr
import numpy as np
from pathlib import Path
import sys
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

# Загружаем данные
ds = xr.open_dataset("G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_03_22sun_conv/2026-03-22_08-04.nc")

target_band = 5
freq_idx = 210  # бин с частотой 11100 МГц

# Получаем данные
left_data = ds.power.sel(band=target_band, polarization='left', bin=freq_idx).values
right_data = ds.power.sel(band=target_band, polarization='right', bin=freq_idx).values
time = ds.time.values

# Создаем маски наличия данных (не NaN)
left_valid = ~np.isnan(left_data)
right_valid = ~np.isnan(right_data)

print(f"Всего временных отсчетов: {len(time)}")
print(f"Левая поляризация: {left_valid.sum()} отсчетов ({left_valid.sum()/len(time)*100:.1f}%)")
print(f"Правая поляризация: {right_valid.sum()} отсчетов ({right_valid.sum()/len(time)*100:.1f}%)")

# Найдем границы блоков (где меняется поляризация)
# Создадим массив, где 1 - левая активна, -1 - правая активна
polarization_state = np.zeros(len(time))
polarization_state[left_valid] = 1
polarization_state[right_valid] = -1

# Найдем места смены
changes = np.where(np.diff(polarization_state) != 0)[0] + 1

print(f"\nКоличество переключений поляризации: {len(changes)}")
print(f"Ожидаемое количество блоков: {len(time) / 20:.0f}")

# Построим график заполненности
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 10), sharex=True)

# Левая поляризация
ax1.fill_between(time, 0, left_data, where=left_valid, color='blue', alpha=0.5, label='Left data')
ax1.set_ylabel('Мощность (левая)')
ax1.set_ylim(0, 1e8)
ax1.legend()
ax1.grid(True, alpha=0.3)

# Правая поляризация
ax2.fill_between(time, 0, right_data, where=right_valid, color='red', alpha=0.5, label='Right data')
ax2.set_ylabel('Мощность (правая)')
ax2.set_ylim(0, 1e8)
ax2.legend()
ax2.grid(True, alpha=0.3)

# Индикатор активности (где есть данные)
ax3.plot(time, polarization_state, 'k-', linewidth=0.5)
ax3.set_xlabel('Время (с)')
ax3.set_ylabel('Поляризация\n(1=левая, -1=правая)')
ax3.set_ylim(-1.5, 1.5)
ax3.grid(True, alpha=0.3)

# Добавим вертикальные линии в местах переключений
for change in changes:
    ax3.axvline(x=time[change], color='g', linestyle='--', alpha=0.3, linewidth=0.5)

plt.tight_layout()
plt.show()

# Порог доли хороших по критерию куртозиса
print(f"\nТекущий порог доли хороших бинов: {ds.attrs.get('kurtosis_threshold', 0.5)}")
