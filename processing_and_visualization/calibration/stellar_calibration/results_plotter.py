"""
results_plotter.py - построение графиков на основе сохранённых результатов

Функции:
- plot_fwhm_comparison() - сравнение FWHM для разных записей
- plot_ta_comparison() - сравнение антенной температуры для разных записей
- plot_combined_comparison() - два подграфика (FWHM и Ta) в одном окне
- save_plot() - сохранение графика в файл
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union
import re

# Импортируем функции из results_reader
from results_reader import load_record, find_records, get_metadata


# ==================== КОНСТАНТЫ ====================
RESULTS_BASE_DIR = Path(r"G:\Fast_acquisition_3_18\2026\Calibration\Stellar_calibration") / "results"
PLOTS_DIR = RESULTS_BASE_DIR / "plots"


# ==================== ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ====================

def _ensure_plots_dir():
    """Создаёт директорию для графиков, если её нет"""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def _extract_label(record_id: str, metadata: Dict) -> str:
    """
    Формирует подпись для записи.

    Формат: дата азимут (kt=XX, kf=YY)
    Пример: 2026-03-22 07+00 (kt=16, kf=4)
    """
    date = metadata.get('date', '')
    azimuth = metadata.get('azimuth', '')
    kt = metadata.get('kt', '')
    kf = metadata.get('kf', '')

    # Преобразуем дату из YYYY_MM_DD в YYYY-MM-DD для читаемости
    date_display = date.replace('_', '-')

    return f"{date_display} {azimuth} (kt={kt}, kf={kf})"


def _get_color_map(n: int) -> List[str]:
    """Возвращает список цветов для n записей"""
    cmap = plt.cm.tab10  # Используем качественную палитру из 10 цветов
    return [cmap(i % 10) for i in range(n)]


def _get_next_filename(base_name: str, extension: str = "png") -> str:
    """
    Автоматическое формирование имени файла со скользящим номером.

    Parameters:
    -----------
    base_name : str
        Базовое имя файла (например, '3c84_combined_comparison')
    extension : str
        Расширение файла (по умолчанию 'png')

    Returns:
    --------
    str
        Имя файла с номером (например, '3c84_combined_comparison_03.png')
    """
    _ensure_plots_dir()

    # Ищем существующие файлы с таким базовым именем
    pattern = re.compile(rf"{re.escape(base_name)}_(\d+)\.{extension}")
    existing_numbers = []

    for file_path in PLOTS_DIR.glob(f"{base_name}_*.{extension}"):
        match = pattern.match(file_path.name)
        if match:
            existing_numbers.append(int(match.group(1)))

    if existing_numbers:
        next_number = max(existing_numbers) + 1
    else:
        next_number = 1

    # Формируем имя с двузначным номером
    return f"{base_name}_{next_number:02d}.{extension}"


def _confirm_save() -> bool:
    """
    Запрос подтверждения сохранения графика.

    Returns:
    --------
    bool
        True - сохранять, False - не сохранять
    """
    response = input("\n💾 Сохранить график? (y/n): ").strip().lower()
    return response in ('y', 'yes', 'да')


def _show_and_wait():
    """
    Показывает график в блокирующем режиме.
    Окно нужно закрыть вручную (через крестик или кнопку).
    """
    print("\n📊 График отображён. Закройте окно графика для продолжения...")
    plt.show()
    print("✅ Окно графика закрыто.")


# ==================== ОСНОВНЫЕ ФУНКЦИИ ====================

def plot_fwhm_comparison(
        record_ids: List[str],
        labels: Optional[List[str]] = None,
        title: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 8),
        show: bool = True,
        save_path: Optional[str] = None,
        dpi: int = 150,
        auto_number: bool = True,
        ask_save: bool = True,
        base_name: Optional[str] = None  # новый параметр
) -> plt.Figure:
    """
    Сравнение FWHM для нескольких записей на одном графике.

    Parameters:
    -----------
    record_ids : list
        Список ID записей для сравнения
    labels : list, optional
        Подписи для записей (если не указаны, формируются автоматически)
    title : str, optional
        Заголовок графика
    figsize : tuple
        Размер графика (ширина, высота) в дюймах
    show : bool
        Показывать ли график
    save_path : str, optional
        Путь для сохранения графика (если не указан, формируется автоматически)
    dpi : int
        Разрешение при сохранении
    auto_number : bool
        Автоматически добавлять номер к имени файла
    ask_save : bool
        Запрашивать подтверждение перед сохранением

    Returns:
    --------
    matplotlib.figure.Figure
        Объект фигуры
    """
    if not record_ids:
        raise ValueError("Список record_ids не может быть пустым")

    # Создаём фигуру
    fig, ax = plt.subplots(figsize=figsize)

    # Загружаем данные и строим графики
    colors = _get_color_map(len(record_ids))

    for idx, rid in enumerate(record_ids):
        # Загружаем данные и метаданные
        df, metadata = load_record(rid)

        # Формируем подпись
        if labels and idx < len(labels):
            label = labels[idx]
        else:
            label = _extract_label(rid, metadata)

        # Строим график
        ax.plot(df['freq_mhz'], df['fwhm_arcsec'], 'o',
                color=colors[idx], markersize=4, linewidth=1.5,
                label=label, alpha=0.8)

    # Настройки графика
    ax.set_xlabel('Частота, МГц', fontsize=12)
    ax.set_ylabel('FWHM, угл. сек.', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=10)

    if title:
        ax.set_title(title, fontsize=14)
    else:
        ax.set_title('Сравнение ширины диаграммы направленности (FWHM)', fontsize=14)

    plt.tight_layout()

    # === 1. ПОКАЗЫВАЕМ ГРАФИК ===
    if show:
        _show_and_wait()

    # === 2. СОХРАНЯЕМ (если нужно) ===
    do_save = False
    if save_path is not None:
        do_save = True
    elif ask_save and _confirm_save():
        do_save = True

    if do_save:
        if save_path is None:
            if base_name is None:
                base_name = "3c84_fwhm_comparison"  # значение по умолчанию
            if auto_number:
                filename = _get_next_filename(base_name)
            else:
                filename = f"{base_name}.png"
            save_full_path = PLOTS_DIR / filename
        else:
            save_full_path = Path(save_path)
            if not save_full_path.is_absolute():
                save_full_path = PLOTS_DIR / save_full_path

        _ensure_plots_dir()
        save_full_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_full_path, dpi=dpi, bbox_inches='tight')
        print(f"✅ График сохранён: {save_full_path}")
    else:
        if ask_save and save_path is None:
            print("❌ Сохранение отменено пользователем.")

    return fig


def plot_ta_comparison(
        record_ids: List[str],
        labels: Optional[List[str]] = None,
        title: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 8),
        show: bool = True,
        save_path: Optional[str] = None,
        dpi: int = 150,
        auto_number: bool = True,
        ask_save: bool = True,
        base_name: Optional[str] = None  # новый параметр
) -> plt.Figure:
    """
    Сравнение антенной температуры для нескольких записей на одном графике.

    Parameters:
    -----------
    record_ids : list
        Список ID записей для сравнения
    labels : list, optional
        Подписи для записей (если не указаны, формируются автоматически)
    title : str, optional
        Заголовок графика
    figsize : tuple
        Размер графика (ширина, высота) в дюймах
    show : bool
        Показывать ли график
    save_path : str, optional
        Путь для сохранения графика (если не указан, формируется автоматически)
    dpi : int
        Разрешение при сохранении
    auto_number : bool
        Автоматически добавлять номер к имени файла
    ask_save : bool
        Запрашивать подтверждение перед сохранением

    Returns:
    --------
    matplotlib.figure.Figure
        Объект фигуры
    """
    if not record_ids:
        raise ValueError("Список record_ids не может быть пустым")

    # Создаём фигуру
    fig, ax = plt.subplots(figsize=figsize)

    # Загружаем данные и строим графики
    colors = _get_color_map(len(record_ids))

    for idx, rid in enumerate(record_ids):
        # Загружаем данные и метаданные
        df, metadata = load_record(rid)

        # Формируем подпись
        if labels and idx < len(labels):
            label = labels[idx]
        else:
            label = _extract_label(rid, metadata)

        # Строим график
        ax.plot(df['freq_mhz'], df['ta_kelvin'], 'o',
                color=colors[idx], markersize=4, linewidth=1.5,
                label=label, alpha=0.8)

    # Настройки графика
    ax.set_xlabel('Частота, МГц', fontsize=12)
    ax.set_ylabel('Антенная температура, К', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=10)

    if title:
        ax.set_title(title, fontsize=14)
    else:
        ax.set_title('Сравнение антенной температуры в пике отклика', fontsize=14)

    plt.tight_layout()

    # === 1. ПОКАЗЫВАЕМ ГРАФИК ===
    if show:
        _show_and_wait()

    # === 2. СОХРАНЯЕМ (если нужно) ===
    do_save = False
    if save_path is not None:
        do_save = True
    elif ask_save and _confirm_save():
        do_save = True

    if do_save:
        if save_path is None:
            if base_name is None:
                base_name = "3c84_ta_comparison"  # значение по умолчанию
            if auto_number:
                filename = _get_next_filename(base_name)
            else:
                filename = f"{base_name}.png"
            save_full_path = PLOTS_DIR / filename
        else:
            save_full_path = Path(save_path)
            if not save_full_path.is_absolute():
                save_full_path = PLOTS_DIR / save_full_path

        _ensure_plots_dir()
        save_full_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_full_path, dpi=dpi, bbox_inches='tight')
        print(f"✅ График сохранён: {save_full_path}")
    else:
        if ask_save and save_path is None:
            print("❌ Сохранение отменено пользователем.")

    return fig


def plot_combined_comparison(
        record_ids: List[str],
        labels: Optional[List[str]] = None,
        title: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 10),
        show: bool = True,
        save_path: Optional[str] = None,
        dpi: int = 150,
        auto_number: bool = True,
        ask_save: bool = True,
        base_name: Optional[str] = None  # новый параметр
) -> plt.Figure:
    """
    Сравнение FWHM и антенной температуры в одном окне (два подграфика).

    Parameters:
    -----------
    record_ids : list
        Список ID записей для сравнения
    labels : list, optional
        Подписи для записей (если не указаны, формируются автоматически)
    title : str, optional
        Общий заголовок графика
    figsize : tuple
        Размер графика (ширина, высота) в дюймах
    show : bool
        Показывать ли график
    save_path : str, optional
        Путь для сохранения графика (если не указан, формируется автоматически)
    dpi : int
        Разрешение при сохранении
    auto_number : bool
        Автоматически добавлять номер к имени файла
    ask_save : bool
        Запрашивать подтверждение перед сохранением

    Returns:
    --------
    matplotlib.figure.Figure
        Объект фигуры
    """
    if not record_ids:
        raise ValueError("Список record_ids не может быть пустым")

    # Создаём фигуру с двумя подграфиками
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)

    # Загружаем данные и строим графики
    colors = _get_color_map(len(record_ids))

    for idx, rid in enumerate(record_ids):
        # Загружаем данные и метаданные
        df, metadata = load_record(rid)

        # Формируем подпись
        if labels and idx < len(labels):
            label = labels[idx]
        else:
            label = _extract_label(rid, metadata)

        # Верхний график: FWHM
        ax1.plot(df['freq_mhz'], df['fwhm_arcsec'], 'o',
                 color=colors[idx], markersize=4, linewidth=1.5,
                 label=label, alpha=0.8)

        # Нижний график: антенная температура
        ax2.plot(df['freq_mhz'], df['ta_kelvin'], 'o',
                 color=colors[idx], markersize=4, linewidth=1.5,
                 label=label, alpha=0.8)

    # Настройка верхнего графика (FWHM)
    ax1.set_ylabel('FWHM, угл. сек.', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='best', fontsize=10)
    ax1.set_title('Ширина диаграммы направленности (FWHM)', fontsize=12)

    # Настройка нижнего графика (антенная температура)
    ax2.set_xlabel('Частота, МГц', fontsize=12)
    ax2.set_ylabel('Антенная температура, К', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best', fontsize=10)
    ax2.set_title('Антенная температура в пике отклика', fontsize=12)

    # Общий заголовок
    if title:
        fig.suptitle(title, fontsize=14, y=1.02)
    else:
        fig.suptitle('Сравнение параметров отклика', fontsize=14, y=1.02)

    plt.tight_layout()

    # === 1. ПОКАЗЫВАЕМ ГРАФИК ===
    if show:
        _show_and_wait()

    # === 2. СОХРАНЯЕМ (если нужно) ===
    do_save = False
    if save_path is not None:
        do_save = True
    elif ask_save and _confirm_save():
        do_save = True

    if do_save:
        if save_path is None:
            if base_name is None:
                base_name = "3c84_combined_comparison"  # значение по умолчанию
            if auto_number:
                filename = _get_next_filename(base_name)
            else:
                filename = f"{base_name}.png"
            save_full_path = PLOTS_DIR / filename
        else:
            save_full_path = Path(save_path)
            if not save_full_path.is_absolute():
                save_full_path = PLOTS_DIR / save_full_path

        _ensure_plots_dir()
        save_full_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_full_path, dpi=dpi, bbox_inches='tight')
        print(f"✅ График сохранён: {save_full_path}")
    else:
        if ask_save and save_path is None:
            print("❌ Сохранение отменено пользователем.")

    return fig


def save_plot(fig: plt.Figure, filename: str, dpi: int = 150, ask: bool = True):
    """
    Сохранение графика в файл.

    Parameters:
    -----------
    fig : matplotlib.figure.Figure
        Объект фигуры
    filename : str
        Имя файла (будет сохранён в results/plots/)
    dpi : int
        Разрешение
    ask : bool
        Запрашивать подтверждение перед сохранением
    """
    if ask and not _confirm_save():
        print("❌ Сохранение отменено.")
        return

    _ensure_plots_dir()
    save_path = PLOTS_DIR / filename
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"✅ График сохранён: {save_path}")


# ==================== ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ ====================

if __name__ == "__main__":
    # Пример 1: Найти все записи для 3C84
    records_3c84 = find_records(source='3C84')
    record_ids = [r['id'] for r in records_3c84]

    print(f"Найдено записей 3C84: {len(record_ids)}")
    for r in records_3c84:
        print(f"  {r['id']}: {r['date']} {r['azimuth']} kt={r['kt']}, kf={r['kf']}")

    # Пример 2: Комбинированный график для выбранных записей
    if len(record_ids) >= 2:
        plot_combined_comparison(
            record_ids[:4],  # первые две записи
            labels=[f"az={r['azimuth']}, kt={r['kt']}, kf={r['kf']}" for r in records_3c84[:4]],
            # save_path не указываем - имя сформируется автоматически
            auto_number=True,   # автоматический номер
            ask_save=True       # запросить подтверждение после просмотра
        )
    # Пример 3: Построить сравнение FWHM для всех записей (если их больше одной)
    # if len(record_ids) >= 2:
    #     plot_fwhm_comparison(
    #         record_ids,
    #         title="Сравнение FWHM для 3C84 в разные даты и азимуты",
    #         save_path="3c84_fwhm_comparison.png"
    #     )

    # Пример 4: Построить сравнение антенной температуры
    # if len(record_ids) >= 2:
    #     plot_ta_comparison(
    #         record_ids,
    #         title="Сравнение антенной температуры для 3C84",
    #         save_path="3c84_ta_comparison.png"
    #     )

