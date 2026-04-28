"""
plot_dynamic_interactive.py - интерактивный динамический спектр с умным сохранением
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re

from data_loader import DataLoader
from frequency_calculator import BAND_TABLE


class DynamicSpectrumInteractive:
    """
    Интерактивный построитель динамического спектра
    """

    def __init__(self, data_path):
        """
        Параметры:
        ----------
        data_path : str или Path
            Путь к исходному файлу данных
        """
        self.data_path = Path(data_path)
        self.ds = None
        self.full_data = None
        self.full_freqs = None
        self.full_times = None
        self.bands = [1, 2, 3, 4, 5, 6, 7]

        # Исходные границы (для возврата)
        self.original_freq_range = (2900, 18000)
        self.original_time_range = None  # установится при загрузке

        # Формируем путь для сохранения рисунков
        self.save_dir = self._create_save_directory()
        self.save_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n📁 Рисунки будут сохраняться в:\n   {self.save_dir}")

    def _create_save_directory(self):
        """
        Создаёт путь для сохранения:
        Исходный: G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc
        Результат: G:/Fast_acquisition_3_18/2026/Data_treatment_3_18/2026_02_27test_treat/2026-02-27_03/
        """
        # Получаем имя файла без расширения
        file_stem = self.data_path.stem  # "2026-02-27_03"

        # Разбиваем путь на части
        parts = list(self.data_path.parts[:-1])  # отбрасываем имя файла

        # Находим и заменяем нужные папки
        new_parts = []
        for part in parts:
            if part == 'Converted_data_3_18':
                new_parts.append('Data_treatment_3_18')
            elif part.endswith('_conv'):
                new_parts.append(part.replace('_conv', '_treat'))
            else:
                new_parts.append(part)

        # Добавляем папку с именем файла
        new_parts.append(file_stem)

        return Path(*new_parts)

    def _get_next_filename(self, base_name):
        """
        Проверяет существование файла и возвращает следующее доступное имя
        """
        pattern = re.compile(rf"{base_name}_(\d+)\.png")

        # Ищем все существующие файлы с таким базовым именем
        existing_numbers = []
        for f in self.save_dir.glob(f"{base_name}_*.png"):
            match = pattern.match(f.name)
            if match:
                existing_numbers.append(int(match.group(1)))

        # Определяем следующий номер
        if existing_numbers:
            next_num = max(existing_numbers) + 1
        else:
            next_num = 1

        return self.save_dir / f"{base_name}_{next_num:03d}.png"

    def generate_filename(self, freq_range, time_range, use_log):
        """
        Генерирует базовое имя файла (без номера)
        """
        # Форматируем частотный диапазон
        f_str = f"{int(freq_range[0])}-{int(freq_range[1])}MHz"

        # Форматируем временной диапазон
        t_str = f"{int(time_range[0])}-{int(time_range[1])}s"

        # Тип шкалы
        scale_str = "log" if use_log else "lin"

        # Поляризация
        pol_str = self.polarization

        # Формируем базовое имя
        base_name = f"coloured_map_{pol_str}_{scale_str}_{f_str}_{t_str}"

        return base_name

    def save_plot(self, freq_range, time_range, use_log, auto=False):
        """
        Сохраняет график с автоматическим подбором имени
        """
        base_name = self.generate_filename(freq_range, time_range, use_log)
        save_path = self._get_next_filename(base_name)

        self.plot_spectrum(
            freq_range=freq_range,
            time_range=time_range,
            use_log=use_log,
            save_path=save_path,
            show_plot=False
        )

        action = "Автосохранение" if auto else "Сохранение"
        print(f"   ✅ {action}: {save_path.name}")

        return save_path

    def load_and_process(self, kt=64, kf=4, polarization='right', time_range=(0, 500)):
        """
        Загружает данные и создаёт полный сшитый массив
        """
        # Загружаем данные
        loader = DataLoader(memory_limit_gb=12)
        self.ds = loader.load(self.data_path)

        n_aver = self.ds.attrs.get('n_aver', 128)
        pol_idx = 0 if polarization == 'left' else 1

        print(f"\n{'='*60}")
        print(f"ЗАГРУЗКА И ОБРАБОТКА ДАННЫХ")
        print(f"{'='*60}")
        print(f"Исходный файл: {self.data_path}")
        print(f"Поляризация: {polarization}")
        print(f"Усреднение: kt={kt}, kf={kf}")

        # Временной диапазон
        time_mask = (self.ds.time.values >= time_range[0]) & (self.ds.time.values <= time_range[1])
        time_indices = np.where(time_mask)[0]
        time_slice = slice(time_indices[0], time_indices[-1] + 1)
        common_times = self.ds.time.values[time_slice]

        # Сохраняем исходные временные границы
        self.original_time_range = (common_times[0], common_times[-1])

        # Усреднение по времени
        if kt > 1:
            n_times = len(common_times)
            n_groups = n_times // kt
            times_avg = np.zeros(n_groups)
            for i in range(n_groups):
                start = i * kt
                end = (i + 1) * kt
                times_avg[i] = np.mean(common_times[start:end])
            common_times = times_avg

        # Собираем данные из всех каналов
        all_freqs = []
        all_data = []

        for band in self.bands:
            info = BAND_TABLE[band]

            print(f"\n  Канал {band}: {info.name}")

            # Загружаем данные
            data_full = self.ds.power.isel(
                band=band,
                polarization=pol_idx,
                time=time_slice
            ).values

            # Усреднение по частоте
            if kf > 1:
                n_bins = data_full.shape[1]
                n_groups_freq = n_bins // kf
                data_freq_avg = np.zeros((data_full.shape[0], n_groups_freq))

                freqs_all = np.linspace(info.nyquist_min, info.nyquist_max, n_bins)
                freqs_avg = np.zeros(n_groups_freq)

                for i in range(n_groups_freq):
                    start = i * kf
                    end = (i + 1) * kf
                    data_freq_avg[:, i] = np.nanmean(data_full[:, start:end], axis=1)
                    freqs_avg[i] = np.mean(freqs_all[start:end])

                data_full = data_freq_avg
            else:
                freqs_avg = np.linspace(info.nyquist_min, info.nyquist_max, data_full.shape[1])

            # Усреднение по времени
            if kt > 1:
                n_times = data_full.shape[0]
                n_groups_time = n_times // kt
                data_time_avg = np.zeros((n_groups_time, data_full.shape[1]))

                for i in range(n_groups_time):
                    start = i * kt
                    end = (i + 1) * kt
                    data_time_avg[i, :] = np.nanmean(data_full[start:end, :], axis=0)

                data_full = data_time_avg

            # Индексы полезной полосы
            start_idx = int(np.argmin(np.abs(freqs_avg - info.freq_min)))
            end_idx = int(np.argmin(np.abs(freqs_avg - info.freq_max)))

            # Извлекаем полезную полосу
            data_useful = data_full[:, start_idx:end_idx+1]
            freqs_useful = freqs_avg[start_idx:end_idx+1]

            print(f"    бинов: {len(freqs_useful)}")

            # Добавляем к общему массиву
            all_freqs.append(freqs_useful)
            all_data.append(data_useful)

        # Сшиваем все каналы
        self.full_freqs = np.concatenate(all_freqs)
        self.full_data = np.hstack(all_data)
        self.full_times = common_times

        # Сортируем по частоте
        sort_idx = np.argsort(self.full_freqs)
        self.full_freqs = self.full_freqs[sort_idx]
        self.full_data = self.full_data[:, sort_idx]

        # Глобальные параметры (для всего массива)
        valid_data = self.full_data[~np.isnan(self.full_data)]
        if len(valid_data) > 0:
            self.global_vmin_lin = np.percentile(valid_data, 2)
            self.global_vmax_lin = np.percentile(valid_data, 98)
            self.global_data_log = np.log10(self.full_data + 1e-6)
            self.global_vmin_log = np.percentile(self.global_data_log[~np.isnan(self.global_data_log)], 2)
            self.global_vmax_log = np.percentile(self.global_data_log[~np.isnan(self.global_data_log)], 98)

        print(f"\n✅ Полный массив создан: {self.full_data.shape}")
        print(f"   Частот: {len(self.full_freqs)}")
        print(f"   Времени: {len(self.full_times)}")

        # Сохраняем параметры
        self.kt = kt
        self.kf = kf
        self.polarization = polarization

    def plot_spectrum(self, freq_range=None, time_range=None, use_log=True, save_path=None, show_plot=True):
        """
        Строит динамический спектр в заданных границах
        """
        if freq_range is None:
            freq_range = self.original_freq_range
        if time_range is None:
            time_range = (self.full_times[0], self.full_times[-1])

        # Выбираем данные в заданных границах
        freq_mask = (self.full_freqs >= freq_range[0]) & (self.full_freqs <= freq_range[1])
        time_mask = (self.full_times >= time_range[0]) & (self.full_times <= time_range[1])

        freqs_plot = self.full_freqs[freq_mask]
        times_plot = self.full_times[time_mask]
        data_plot = self.full_data[np.ix_(time_mask, freq_mask)]

        # Пересчитываем цветовую шкалу для выбранной области
        valid_data_plot = data_plot[~np.isnan(data_plot)]

        if use_log:
            data_plot_log = np.log10(data_plot + 1e-6)
            valid_log = data_plot_log[~np.isnan(data_plot_log)]

            if len(valid_log) > 0:
                vmin = np.percentile(valid_log, 2)
                vmax = np.percentile(valid_log, 98)
            else:
                vmin, vmax = None, None

            plot_data = data_plot_log
            cmap = 'plasma'
            cbar_label = 'log10(Мощность)'
            title_suffix = '(логарифмическая шкала)'
        else:
            if len(valid_data_plot) > 0:
                vmin = np.percentile(valid_data_plot, 2)
                vmax = np.percentile(valid_data_plot, 98)
            else:
                vmin, vmax = None, None

            plot_data = data_plot
            cmap = 'viridis'
            cbar_label = 'Мощность'
            title_suffix = '(линейная шкала)'

        # Создаём график
        fig, ax = plt.subplots(figsize=(14, 8))

        im = ax.pcolormesh(times_plot, freqs_plot, plot_data.T,
                          shading='auto', cmap=cmap,
                          vmin=vmin, vmax=vmax)

        ax.set_xlabel('Время (сек)', fontsize=12)
        ax.set_ylabel('Частота (МГц)', fontsize=12)
        ax.set_title(f'coloured_map {title_suffix}\n'
                    f'{self.polarization} поляризация, разрешение: {times_plot[1]-times_plot[0]:.3f} сек × {freqs_plot[1]-freqs_plot[0]:.2f} МГц',
                    fontsize=14)

        plt.colorbar(im, ax=ax, label=cbar_label)

        # Отмечаем границы каналов
        for band in self.bands:
            info = BAND_TABLE[band]
            if info.freq_min >= freq_range[0] and info.freq_min <= freq_range[1]:
                ax.axhline(y=info.freq_min, color='red', linestyle='--', linewidth=0.8, alpha=0.5)
            if info.freq_max >= freq_range[0] and info.freq_max <= freq_range[1]:
                ax.axhline(y=info.freq_max, color='red', linestyle='--', linewidth=0.8, alpha=0.5)

        ax.set_xlim(time_range[0], time_range[1])
        ax.set_ylim(freq_range[0], freq_range[1])
        ax.grid(True, alpha=0.2, linestyle=':')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        if show_plot:
            plt.show()
        else:
            plt.close(fig)

        return fig, ax

    def interactive_session(self):
        """
        Интерактивная сессия с запросом параметров
        """
        print("\n" + "="*60)
        print("ИНТЕРАКТИВНАЯ СЕССИЯ")
        print("="*60)
        print(f"Исходный файл: {self.data_path}")
        print(f"Папка для рисунков: {self.save_dir}")

        # Запрашиваем начальные параметры
        print("\nВведите параметры обработки (Enter - значение по умолчанию):")

        kt = input("kt (степень двойки) [64]: ").strip()
        kt = int(kt) if kt else 64

        kf = input("kf (степень двойки) [4]: ").strip()
        kf = int(kf) if kf else 4

        pol = input("поляризация (left/right) [right]: ").strip()
        pol = pol if pol else 'right'

        t_min = input("время от (сек) [0]: ").strip()
        t_min = float(t_min) if t_min else 0

        t_max = input("время до (сек) [500]: ").strip()
        t_max = float(t_max) if t_max else 500

        # Загружаем и обрабатываем данные
        self.load_and_process(kt=kt, kf=kf, polarization=pol, time_range=(t_min, t_max))

        # Текущие границы отображения (начинаем с полного диапазона)
        current_freq_range = self.original_freq_range
        current_time_range = self.original_time_range
        use_log = True

        # Счётчик сохранений для этой сессии
        save_count = 0
        auto_save = False

        while True:
            # Строим график
            print(f"\n{'='*60}")
            print(f"ПОСТРОЕНИЕ ГРАФИКА")
            print(f"{'='*60}")
            print(f"Частотный диапазон: {current_freq_range[0]:.0f} - {current_freq_range[1]:.0f} МГц")
            print(f"Временной диапазон: {current_time_range[0]:.1f} - {current_time_range[1]:.1f} сек")
            print(f"Шкала: {'логарифмическая' if use_log else 'линейная'}")
            print(f"Автосохранение: {'вкл' if auto_save else 'выкл'}")
            print("\n  (Для возврата к полному диапазону введите 0)")

            self.plot_spectrum(
                freq_range=current_freq_range,
                time_range=current_time_range,
                use_log=use_log,
                show_plot=True
            )

            # Если автосохранение включено
            if auto_save:
                self.save_plot(current_freq_range, current_time_range, use_log, auto=True)
                save_count += 1

            # Меню действий
            print("\nДЕЙСТВИЯ:")
            print("  s - сохранить текущий график")
            print("  a - переключить автосохранение")
            print("  c - изменить границы")
            print("  l - переключить шкалу (лог/лин)")
            print("  r - вернуться к полному диапазону")
            print("  q - выход")

            choice = input("Ваш выбор [c]: ").strip().lower()

            if choice == 'q':
                break

            elif choice == 's':
                self.save_plot(current_freq_range, current_time_range, use_log, auto=False)
                save_count += 1

            elif choice == 'a':
                auto_save = not auto_save
                print(f"✅ Автосохранение {'включено' if auto_save else 'выключено'}")

            elif choice == 'l':
                use_log = not use_log
                print(f"✅ Шкала: {'логарифмическая' if use_log else 'линейная'}")

            elif choice == 'r':
                current_freq_range = self.original_freq_range
                current_time_range = self.original_time_range
                print("✅ Возврат к полному диапазону")

            else:  # 'c' или любой другой ввод
                print("\nВведите новые границы (0 - полный диапазон, Enter - оставить текущее значение):")

                new_f_min = input(f"Частота min [{current_freq_range[0]:.0f}]: ").strip()
                if new_f_min == '0':
                    new_f_min = self.original_freq_range[0]
                elif new_f_min:
                    new_f_min = float(new_f_min)
                else:
                    new_f_min = current_freq_range[0]

                new_f_max = input(f"Частота max [{current_freq_range[1]:.0f}]: ").strip()
                if new_f_max == '0':
                    new_f_max = self.original_freq_range[1]
                elif new_f_max:
                    new_f_max = float(new_f_max)
                else:
                    new_f_max = current_freq_range[1]

                new_t_min = input(f"Время min [{current_time_range[0]:.1f}]: ").strip()
                if new_t_min == '0':
                    new_t_min = self.original_time_range[0]
                elif new_t_min:
                    new_t_min = float(new_t_min)
                else:
                    new_t_min = current_time_range[0]

                new_t_max = input(f"Время max [{current_time_range[1]:.1f}]: ").strip()
                if new_t_max == '0':
                    new_t_max = self.original_time_range[1]
                elif new_t_max:
                    new_t_max = float(new_t_max)
                else:
                    new_t_max = current_time_range[1]

                # Проверяем корректность
                if new_f_min < self.original_freq_range[0]:
                    new_f_min = self.original_freq_range[0]
                if new_f_max > self.original_freq_range[1]:
                    new_f_max = self.original_freq_range[1]
                if new_t_min < self.original_time_range[0]:
                    new_t_min = self.original_time_range[0]
                if new_t_max > self.original_time_range[1]:
                    new_t_max = self.original_time_range[1]

                current_freq_range = (new_f_min, new_f_max)
                current_time_range = (new_t_min, new_t_max)

        # Итоговая информация
        print(f"\n{'='*60}")
        print(f"СЕССИЯ ЗАВЕРШЕНА")
        print(f"{'='*60}")
        print(f"Всего сохранено графиков: {save_count}")
        print(f"Файлы сохранены в:\n{self.save_dir}")
        print(f"{'='*60}")


if __name__ == "__main__":
    # Путь к исходным данным
    data_path = "G:/Fast_acquisition_3_18/2026/Converted_data_3_18/2026_02_27test_conv/2026-02-27_03.nc"

    # Создаём и запускаем интерактивную сессию
    session = DynamicSpectrumInteractive(data_path)
    session.interactive_session()
