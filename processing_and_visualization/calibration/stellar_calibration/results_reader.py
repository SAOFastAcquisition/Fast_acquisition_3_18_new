"""
results_reader.py - чтение и поиск сохранённых результатов

Функции:
- find_records() - поиск записей по критериям
- load_record() - загрузка данных одной записи
- load_multiple() - загрузка и объединение нескольких записей
- list_all() - список всех записей
- get_metadata() - получение метаданных записи
- add_annotation() - добавление аннотации
- get_annotations() - получение аннотаций
"""

import sqlite3
import json
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple

# ==================== КОНСТАНТЫ ====================
# RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR = Path(r"G:\Fast_acquisition_3_18\2026\Calibration\Stellar_calibration") / "results"
DATA_DIR = RESULTS_DIR / "data"
INDEX_DB_PATH = RESULTS_DIR / "index.db"


# ==================== ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ====================

def _dict_factory(cursor, row):
    """Преобразует строку SQLite в словарь"""
    d = {}
    for idx, col in enumerate(cursor.description):
        d[col[0]] = row[idx]
    return d


def _connect():
    """Создаёт соединение с БД с удобным форматом вывода"""
    conn = sqlite3.connect(INDEX_DB_PATH)
    conn.row_factory = _dict_factory
    return conn


# ==================== ОСНОВНЫЕ ФУНКЦИИ ====================

def find_records(
        source: Optional[str] = None,
        date: Optional[str] = None,
        azimuth: Optional[str] = None,
        polarization: Optional[str] = None,
        kt: Optional[int] = None,
        kf: Optional[int] = None,
        limit: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Поиск записей в базе данных по критериям.

    Parameters:
    -----------
    source, date, azimuth, polarization, kt, kf : optional
        Критерии фильтрации
    limit : optional
        Максимальное количество записей

    Returns:
    --------
    list of dict
        Список записей (каждая содержит id, source, date, azimuth,
        polarization, kt, kf, created_at, updated_at)
    """
    conn = _connect()
    cursor = conn.cursor()

    # Строим запрос
    query = "SELECT id, source, date, azimuth, polarization, kt, kf, created_at, updated_at FROM measurements WHERE 1=1"
    params = []

    if source:
        query += " AND source = ?"
        params.append(source)
    if date:
        query += " AND date = ?"
        params.append(date)
    if azimuth:
        query += " AND azimuth = ?"
        params.append(azimuth)
    if polarization:
        query += " AND polarization = ?"
        params.append(polarization)
    if kt:
        query += " AND kt = ?"
        params.append(kt)
    if kf:
        query += " AND kf = ?"
        params.append(kf)

    query += " ORDER BY date DESC, created_at DESC"

    if limit:
        query += " LIMIT ?"
        params.append(limit)

    cursor.execute(query, params)
    results = cursor.fetchall()
    conn.close()

    return results


def list_all() -> List[Dict[str, Any]]:
    """Возвращает список всех записей"""
    return find_records()


def get_metadata(record_id: str) -> Optional[Dict[str, Any]]:
    """
    Получение полных метаданных записи (включая processing_params).

    Returns:
    --------
    dict or None
        Словарь с полями: id, source, date, azimuth, polarization,
        kt, kf, file_path, processing_params, created_at, updated_at
    """
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM measurements WHERE id = ?",
        (record_id,)
    )
    row = cursor.fetchone()
    conn.close()

    if row:
        # Преобразуем JSON строку в словарь
        row['processing_params'] = json.loads(row['processing_params'])

    return row


def load_record(record_id: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Загрузка данных записи.

    Returns:
    --------
    tuple (dataframe, metadata)
        dataframe: колонки freq_mhz, fwhm_arcsec, ta_kelvin
        metadata: словарь с метаданными
    """
    metadata = get_metadata(record_id)
    if not metadata:
        raise ValueError(f"Запись с id '{record_id}' не найдена")

    csv_path = Path(metadata['file_path'])
    if not csv_path.exists():
        # Пробуем найти в DATA_DIR (на случай относительных путей)
        csv_path = DATA_DIR / f"{record_id}.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV файл не найден: {csv_path}")

    df = pd.read_csv(csv_path)
    return df, metadata


def load_multiple(record_ids: List[str]) -> pd.DataFrame:
    """
    Загрузка и объединение нескольких записей.

    Parameters:
    -----------
    record_ids : list
        Список ID записей

    Returns:
    --------
    pandas.DataFrame
        Объединённый DataFrame с дополнительной колонкой 'record_id'
    """
    all_dfs = []
    for rid in record_ids:
        df, _ = load_record(rid)
        df['record_id'] = rid
        all_dfs.append(df)

    return pd.concat(all_dfs, ignore_index=True)


def add_annotation(record_id: str, note: str) -> bool:
    """
    Добавление аннотации к записи.

    Parameters:
    -----------
    record_id : str
        ID записи
    note : str
        Текст аннотации

    Returns:
    --------
    bool
        True если успешно, False если запись не найдена
    """
    if not _record_exists(record_id):
        return False

    conn = _connect()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO annotations (measurement_id, timestamp, note) VALUES (?, ?, ?)",
        (record_id, pd.Timestamp.now().isoformat(), note)
    )
    conn.commit()
    conn.close()
    return True


def get_annotations(record_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Получение аннотаций.

    Parameters:
    -----------
    record_id : optional
        Если указан, возвращает аннотации только для этой записи

    Returns:
    --------
    list of dict
        Список аннотаций (поля: id, measurement_id, timestamp, note)
    """
    conn = _connect()
    cursor = conn.cursor()

    if record_id:
        cursor.execute(
            "SELECT id, measurement_id, timestamp, note FROM annotations WHERE measurement_id = ? ORDER BY timestamp",
            (record_id,)
        )
    else:
        cursor.execute("SELECT id, measurement_id, timestamp, note FROM annotations ORDER BY timestamp")

    results = cursor.fetchall()
    conn.close()
    return results


def _record_exists(record_id: str) -> bool:
    """Проверка существования записи (вспомогательная)"""
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute("SELECT 1 FROM measurements WHERE id = ?", (record_id,))
    exists = cursor.fetchone() is not None
    conn.close()
    return exists


# ==================== ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ ====================

if __name__ == "__main__":
    # Примеры использования (закомментированы)

    # Найти все записи для источника 3C84
    # records = find_records(source='3C84')
    # print(f"Найдено записей: {len(records)}")
    # for r in records:
    #     print(f"  {r['id']}: {r['date']} {r['azimuth']} kt={r['kt']}")

    # Загрузить конкретную запись
    # df, meta = load_record('a1b2c3d4')
    # print(df.head())

    # Добавить аннотацию
    # add_annotation('a1b2c3d4', 'Проверено, качество хорошее')

    pass