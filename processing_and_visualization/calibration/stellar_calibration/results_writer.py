"""
results_writer.py - сохранение результатов обработки радиоастрономических наблюдений

Структура:
- results/index.db - SQLite база с метаданными
- results/data/{id}.csv - файлы данных (freq_mhz, fwhm_arcsec, ta_kelvin)

Функции:
- save_results() - основная функция сохранения
- _get_id() - вычисление хэша ID
- _init_db() - инициализация SQLite таблиц
- _record_exists() - проверка существования записи
"""

import sqlite3
import json
import hashlib
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List, Any

# ==================== КОНСТАНТЫ ====================
# RESULTS_DIR = Path(__file__).parent / "results" # r"G:\Fast_acquisition_3_18\2026\Calibration\Stellar_calibraton"
RESULTS_DIR = Path(r"G:\Fast_acquisition_3_18\2026\Calibration\Stellar_calibration") / "results"
DATA_DIR = RESULTS_DIR / "data"
INDEX_DB_PATH = RESULTS_DIR / "index.db"


# ==================== ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ====================

def _init_db():
    """Инициализация SQLite базы данных (создание таблиц при отсутствии)"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(INDEX_DB_PATH)
    cursor = conn.cursor()

    # Таблица измерений
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS measurements (
            id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            date TEXT NOT NULL,
            azimuth TEXT NOT NULL,
            polarization TEXT NOT NULL,
            kt INTEGER NOT NULL,
            kf INTEGER NOT NULL,
            file_path TEXT NOT NULL,
            processing_params TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    ''')

    # Таблица аннотаций
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS annotations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            measurement_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            note TEXT NOT NULL,
            FOREIGN KEY(measurement_id) REFERENCES measurements(id)
        )
    ''')

    conn.commit()
    conn.close()


def _get_id(source: str, date: str, azimuth: str, polarization: str, kt: int, kf: int) -> str:
    """
    Вычисление ID записи на основе параметров.

    Формат строки: source_date_azimuth_polarization_kt{kt}_kf{kf}
    Хэш: MD5 (первые 8 символов)
    """
    id_string = f"{source}_{date}_{azimuth}_{polarization}_kt{kt}_kf{kf}"
    hash_md5 = hashlib.md5(id_string.encode()).hexdigest()
    return hash_md5[:8]


def _record_exists(record_id: str) -> bool:
    """Проверка существования записи в базе данных"""
    conn = sqlite3.connect(INDEX_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT 1 FROM measurements WHERE id = ?", (record_id,))
    exists = cursor.fetchone() is not None
    conn.close()
    return exists


def _get_record_info(record_id: str) -> Optional[Dict[str, Any]]:
    """Получение информации о существующей записи"""
    conn = sqlite3.connect(INDEX_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT source, date, azimuth, polarization, kt, kf, created_at, updated_at, processing_params "
        "FROM measurements WHERE id = ?",
        (record_id,)
    )
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def _save_csv(record_id: str, frequencies, fwhm_values, ta_values):
    """Сохранение данных в CSV файл"""
    csv_path = DATA_DIR / f"{record_id}.csv"
    df = pd.DataFrame({
        'freq_mhz': frequencies,
        'fwhm_arcsec': fwhm_values,
        'ta_kelvin': ta_values
    })
    df.to_csv(csv_path, index=False)
    return str(csv_path)


def _save_to_db(record_id: str, source: str, date: str, azimuth: str,
                polarization: str, kt: int, kf: int, file_path: str,
                processing_params: Dict, overwrite: bool = False):
    """Сохранение метаданных в SQLite"""
    conn = sqlite3.connect(INDEX_DB_PATH)
    cursor = conn.cursor()

    now = datetime.now().isoformat()
    params_json = json.dumps(processing_params, ensure_ascii=False)

    if overwrite:
        # Обновляем существующую запись
        cursor.execute('''
            UPDATE measurements 
            SET file_path = ?, processing_params = ?, updated_at = ?
            WHERE id = ?
        ''', (file_path, params_json, now, record_id))
    else:
        # Создаём новую запись
        cursor.execute('''
            INSERT INTO measurements 
            (id, source, date, azimuth, polarization, kt, kf, file_path, processing_params, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (record_id, source, date, azimuth, polarization, kt, kf,
              file_path, params_json, now, now))

    conn.commit()
    conn.close()


def _confirm_overwrite(record_id: str, info: Dict) -> bool:
    """Запрос подтверждения перезаписи у пользователя"""
    print(f"\n⚠️  ЗАПИСЬ УЖЕ СУЩЕСТВУЕТ")
    print(f"   ID: {record_id}")
    print(f"   Источник: {info['source']}")
    print(f"   Дата: {info['date']}")
    print(f"   Азимут: {info['azimuth']}")
    print(f"   Поляризация: {info['polarization']}")
    print(f"   kt={info['kt']}, kf={info['kf']}")
    print(f"   Создана: {info['created_at']}")
    print(f"   Обновлена: {info['updated_at']}")

    response = input("\nПерезаписать существующие данные? (y/n): ").strip().lower()
    return response in ('y', 'yes', 'да')


# ==================== ОСНОВНАЯ ФУНКЦИЯ ====================

def save_results(
        source: str,
        date: str,
        azimuth: str,
        polarization: str,
        kt: int,
        kf: int,
        frequencies,
        fwhm_values,
        ta_values,
        processing_params: Dict,
        auto_overwrite: bool = False
) -> Optional[str]:
    """
    Сохранение результатов обработки.

    Parameters:
    -----------
    source : str
        Источник ('3C84', '3C273')
    date : str
        Дата наблюдений (YYYY_MM_DD)
    azimuth : str
        Азимут (например, '07+00')
    polarization : str
        Поляризация ('left', 'right')
    kt : int
        Коэффициент усреднения по времени
    kf : int
        Коэффициент усреднения по частоте
    frequencies : array_like
        Массив частот (МГц)
    fwhm_values : array_like
        Массив ширины диаграммы (угл. сек)
    ta_values : array_like
        Массив антенной температуры (К)
    processing_params : dict
        Словарь с параметрами обработки
    auto_overwrite : bool
        Если True, перезаписывать без подтверждения

    Returns:
    --------
    str or None
        ID сохранённой записи или None (если сохранение отменено)
    """
    # Инициализация базы данных
    _init_db()

    # Вычисляем ID
    record_id = _get_id(source, date, azimuth, polarization, kt, kf)

    # Проверяем существование записи
    exists = _record_exists(record_id)

    if exists and not auto_overwrite:
        info = _get_record_info(record_id)
        if not _confirm_overwrite(record_id, info):
            print("❌ Сохранение отменено пользователем.")
            return None

    # Сохраняем CSV файл
    csv_path = _save_csv(record_id, frequencies, fwhm_values, ta_values)

    # Сохраняем метаданные в базу
    _save_to_db(record_id, source, date, azimuth, polarization, kt, kf,
                csv_path, processing_params, overwrite=exists)

    print(f"\n✅ Результаты сохранены")
    print(f"   ID: {record_id}")
    print(f"   Данные: {csv_path}")
    print(f"   Количество точек: {len(frequencies)}")

    return record_id


# ==================== ПРИМЕР ИСПОЛЬЗОВАНИЯ (закомментирован) ====================

if __name__ == "__main__":
    # Пример вызова (для тестирования)
    # save_results(
    #     source='3C84',
    #     date='2026_03_22',
    #     azimuth='07+00',
    #     polarization='left',
    #     kt=16,
    #     kf=4,
    #     frequencies=[8000, 8100, 8200],
    #     fwhm_values=[52.5, 51.8, 51.2],
    #     ta_values=[0.85, 0.82, 0.80],
    #     processing_params={'test': True},
    #     auto_overwrite=False
    # )
    pass