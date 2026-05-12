"""
interactive_plotter.py - интерактивное построение графиков
с отбором данных по азимуту, kt, kf

Использует функции из results_plotter.py
"""

from results_reader import find_records
from results_plotter import (
    plot_fwhm_comparison,
    plot_ta_comparison,
    plot_combined_comparison
)


# ==================== ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ====================

def _print_header():
    """Выводит заголовок"""
    print("\n" + "=" * 60)
    print("     ИНТЕРАКТИВНОЕ ПОСТРОЕНИЕ ГРАФИКОВ")
    print("=" * 60)


def _select_plot_type() -> int:
    """Выбор типа графика"""
    print("\nТип графика:")
    print("  1. FWHM (ширина диаграммы)")
    print("  2. Антенная температура (Ta)")
    print("  3. Комбинированный (FWHM + Ta)")

    while True:
        try:
            choice = int(input("\nВаш выбор (1/2/3): ").strip())
            if choice in [1, 2, 3]:
                return choice
            else:
                print("❌ Введите 1, 2 или 3")
        except ValueError:
            print("❌ Введите число 1, 2 или 3")


def _select_mode() -> str:
    """Выбор режима фильтрации"""
    print("\nРежим сравнения:")
    print("  a) По азимуту (фиксированные kt, kf)")
    print("  b) По kt (фиксированные азимут, kf)")
    print("  c) По kf (фиксированные азимут, kt)")

    while True:
        choice = input("\nВаш выбор (a/b/c): ").strip().lower()
        if choice in ['a', 'b', 'c']:
            return choice
        else:
            print("❌ Введите a, b или c")


def _select_source() -> str:
    """Выбор источника"""
    print("\nИсточник наблюдений:")
    print("  1. 3C84")
    print("  2. 3C273")
    print("  3. Луна")
    print("  4. Солнце")

    sources = {
        '1': '3C84',
        '2': '3C273',
        '3': 'Moon',
        '4': 'Sun'
    }

    while True:
        choice = input("\nВаш выбор (1/2/3/4): ").strip()
        if choice in sources:
            return sources[choice]
        else:
            print("❌ Введите 1, 2, 3 или 4")


def _select_items(items: list, prompt: str, key_name: str = "значение") -> list:
    """
    Интерактивный выбор элементов из списка.

    Parameters:
    -----------
    items : list
        Список элементов для выбора (каждый элемент — словарь с ключами)
    prompt : str
        Текст приглашения
    key_name : str
        Название поля для отображения (например, 'azimuth', 'kt')

    Returns:
    --------
    list
        Выбранные элементы
    """
    if not items:
        return []

    print(f"\n{prompt}")
    for i, item in enumerate(items, 1):
        if key_name == 'kt':
            display = f"kt={item['kt']}"
        elif key_name == 'kf':
            display = f"kf={item['kf']}"
        else:  # azimuth
            display = f"{item['azimuth']} (дата: {item['date']})"
        print(f"  [{i}] {display}")

    while True:
        user_input = input("\nВыберите номера через пробел (или 'all'): ").strip().lower()

        if user_input == 'all':
            return items

        try:
            indices = [int(x.strip()) for x in user_input.split()]
            selected = []
            for idx in indices:
                if 1 <= idx <= len(items):
                    selected.append(items[idx - 1])
                else:
                    print(f"❌ Номер {idx} вне диапазона")
                    break
            else:
                if selected:
                    return selected
                else:
                    print("❌ Ничего не выбрано")
        except ValueError:
            print("❌ Введите номера через пробел или 'all'")


def _get_records_by_mode(records: list, mode: str) -> tuple:
    """
    Группировка записей по выбранному режиму и выбор элементов.

    Returns:
    --------
    tuple (selected_records, mode_name, param_value)
        selected_records: выбранные записи
        mode_name: 'azimuth', 'kt' или 'kf' (для формирования имени файла)
        param_value: значение фиксированного параметра (для вывода)
    """
    if mode == 'a':  # по азимуту (фикс kt, kf)
        print("\n--- Режим: сравнение по азимуту ---")

        # Получаем уникальные комбинации (kt, kf)
        kt_kf_combos = {}
        for r in records:
            key = (r['kt'], r['kf'])
            if key not in kt_kf_combos:
                kt_kf_combos[key] = []
            kt_kf_combos[key].append(r)

        if not kt_kf_combos:
            print("❌ Нет данных")
            return [], None, None

        # Выбираем комбинацию kt, kf
        print("\nДоступные комбинации kt, kf:")
        combo_list = list(kt_kf_combos.keys())
        for i, (kt_val, kf_val) in enumerate(combo_list, 1):
            print(f"  [{i}] kt={kt_val}, kf={kf_val}")

        while True:
            try:
                choice = int(input("\nВыберите комбинацию (номер): "))
                if 1 <= choice <= len(combo_list):
                    kt_val, kf_val = combo_list[choice - 1]
                    break
                else:
                    print(f"❌ Введите число от 1 до {len(combo_list)}")
            except ValueError:
                print("❌ Введите число")

        # Фильтруем записи по выбранной комбинации
        filtered = [r for r in records if r['kt'] == kt_val and r['kf'] == kf_val]

        # Выбираем азимуты
        unique_azimuths = []
        seen = set()
        for r in filtered:
            if r['azimuth'] not in seen:
                seen.add(r['azimuth'])
                unique_azimuths.append(r)

        selected = _select_items(unique_azimuths, "Доступные азимуты:", "azimuth")
        mode_name = "azimuth"
        param_value = f"kt{kt_val}_kf{kf_val}"

    elif mode == 'b':  # по kt (фикс azimuth, kf)
        print("\n--- Режим: сравнение по kt ---")

        # Выбираем азимут
        unique_azimuths = []
        seen = set()
        for r in records:
            if r['azimuth'] not in seen:
                seen.add(r['azimuth'])
                unique_azimuths.append(r)

        selected_az = _select_items(unique_azimuths, "Доступные азимуты:", "azimuth")
        if not selected_az:
            return [], None, None
        azimuth_val = selected_az[0]['azimuth']

        # Выбираем kf
        unique_kf = []
        seen = set()
        filtered_by_az = [r for r in records if r['azimuth'] == azimuth_val]
        for r in filtered_by_az:
            if r['kf'] not in seen:
                seen.add(r['kf'])
                unique_kf.append({'kf': r['kf'], 'date': r['date']})

        if not unique_kf:
            print(f"❌ Нет данных для азимута {azimuth_val}")
            return [], None, None

        print("\nДоступные значения kf:")
        for i, item in enumerate(unique_kf, 1):
            print(f"  [{i}] kf={item['kf']}")

        while True:
            try:
                choice = int(input("\nВыберите kf (номер): "))
                if 1 <= choice <= len(unique_kf):
                    kf_val = unique_kf[choice - 1]['kf']
                    break
                else:
                    print(f"❌ Введите число от 1 до {len(unique_kf)}")
            except ValueError:
                print("❌ Введите число")

        # Фильтруем и выбираем kt
        filtered = [r for r in records if r['azimuth'] == azimuth_val and r['kf'] == kf_val]
        unique_kt = []
        seen = set()
        for r in filtered:
            if r['kt'] not in seen:
                seen.add(r['kt'])
                unique_kt.append(r)

        selected = _select_items(unique_kt, "Доступные значения kt:", "kt")
        mode_name = "kt"
        param_value = f"az{azimuth_val}_kf{kf_val}"

    else:  # mode == 'c'  # по kf (фикс azimuth, kt)
        print("\n--- Режим: сравнение по kf ---")

        # Выбираем азимут
        unique_azimuths = []
        seen = set()
        for r in records:
            if r['azimuth'] not in seen:
                seen.add(r['azimuth'])
                unique_azimuths.append(r)

        selected_az = _select_items(unique_azimuths, "Доступные азимуты:", "azimuth")
        if not selected_az:
            return [], None, None
        azimuth_val = selected_az[0]['azimuth']

        # Выбираем kt
        unique_kt = []
        seen = set()
        filtered_by_az = [r for r in records if r['azimuth'] == azimuth_val]
        for r in filtered_by_az:
            if r['kt'] not in seen:
                seen.add(r['kt'])
                unique_kt.append({'kt': r['kt'], 'date': r['date']})

        if not unique_kt:
            print(f"❌ Нет данных для азимута {azimuth_val}")
            return [], None, None

        print("\nДоступные значения kt:")
        for i, item in enumerate(unique_kt, 1):
            print(f"  [{i}] kt={item['kt']}")

        while True:
            try:
                choice = int(input("\nВыберите kt (номер): "))
                if 1 <= choice <= len(unique_kt):
                    kt_val = unique_kt[choice - 1]['kt']
                    break
                else:
                    print(f"❌ Введите число от 1 до {len(unique_kt)}")
            except ValueError:
                print("❌ Введите число")

        # Фильтруем и выбираем kf
        filtered = [r for r in records if r['azimuth'] == azimuth_val and r['kt'] == kt_val]
        unique_kf = []
        seen = set()
        for r in filtered:
            if r['kf'] not in seen:
                seen.add(r['kf'])
                unique_kf.append(r)

        selected = _select_items(unique_kf, "Доступные значения kf:", "kf")
        mode_name = "kf"
        param_value = f"az{azimuth_val}_kt{kt_val}"

    return selected, mode_name, param_value


def _get_base_name(mode_name: str, plot_type: int) -> str:
    """Формирует базовое имя файла"""
    if plot_type == 1:
        plot_name = "fwhm_comparison"
    elif plot_type == 2:
        plot_name = "ta_comparison"
    else:
        plot_name = "combined_comparison"

    return f"3c84_{plot_name}_{mode_name}"


# ==================== ОСНОВНАЯ ФУНКЦИЯ ====================

def interactive_plot():
    """Интерактивное построение графиков"""
    _print_header()

    # Шаг 1: Выбор типа графика
    plot_type = _select_plot_type()

    # Шаг 2: Выбор источника
    source = _select_source()

    # Шаг 3: Выбор режима фильтрации
    mode = _select_mode()

    # Шаг 4: Получаем все записи для источника
    all_records = find_records(source=source)

    if not all_records:
        print(f"\n❌ Нет данных для источника {source}")
        return

    # Шаг 5: Отбор по выбранному режиму
    selected_records, mode_name, param_value = _get_records_by_mode(all_records, mode)

    if len(selected_records) < 1:
        print("\n❌ Не выбрано ни одной записи")
        return

    # Формируем списки ID и подписей
    record_ids = [r['id'] for r in selected_records]
    labels = [f"{r['azimuth']} (kt={r['kt']}, kf={r['kf']})" for r in selected_records]

    print(f"\n✅ Выбрано записей: {len(record_ids)}")
    for label in labels:
        print(f"   {label}")

    # Формируем базовое имя файла
    base_name = _get_base_name(mode_name, plot_type)

    # Шаг 6: Вызов соответствующей функции построения
    print("\n🔨 Построение графика...")

    if plot_type == 1:
        plot_fwhm_comparison(
            record_ids=record_ids,
            labels=labels,
            base_name=base_name,
            auto_number=True,
            ask_save=True
        )
    elif plot_type == 2:
        plot_ta_comparison(
            record_ids=record_ids,
            labels=labels,
            base_name=base_name,
            auto_number=True,
            ask_save=True
        )
    else:  # plot_type == 3
        plot_combined_comparison(
            record_ids=record_ids,
            labels=labels,
            base_name=base_name,
            auto_number=True,
            ask_save=True
        )


# ==================== ТОЧКА ВХОДА ====================

if __name__ == "__main__":
    interactive_plot()