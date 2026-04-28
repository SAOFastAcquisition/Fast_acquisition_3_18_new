"""
Проверка сырых данных - первый фрейм
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from frame_parser import FrameParser

file_path = Path("G:/Fast_acquisition_3_18/2026/Primary_data_3_18/2026_03_22sun/2026-03-22_08-04.bin")

with FrameParser(file_path) as parser:
    # Читаем первый фрейм
    frames = list(parser.iterate_frames())
    first_frame = frames[0]

    print("Первый фрейм:")
    print(f"  frame_num: {first_frame.frame_num}")
    print(f"  band: {first_frame.band}")
    print(f"  polarization: {first_frame.polarization}")
    print(f"  n_aver: {first_frame.n_aver}")
    print(f"  power: первые 10 значений: {first_frame.power[:10]}")
    print(f"  power: мин={np.min(first_frame.power):.2e}, макс={np.max(first_frame.power):.2e}")
    print(f"  power: среднее={np.mean(first_frame.power):.2e}")

    # Проверим несколько фреймов подряд для одного канала
    print("\nПервые 5 фреймов для band 5:")
    count = 0
    for frame in frames[:100]:  # первые 100 фреймов
        if frame.band == 5 and count < 5:
            print(f"  frame {frame.frame_num}: power среднее={np.mean(frame.power):.2e}")
            count += 1