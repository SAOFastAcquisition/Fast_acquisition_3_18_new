"""
forbidden_intervals.py - управление запрещёнными частотными интервалами с версионированием
"""
import json
from pathlib import Path
from datetime import datetime
import numpy as np


class ForbiddenIntervals:
    """Загрузка и применение запрещённых частотных интервалов с учётом версий"""

    def __init__(self, config_dir: Path = None, observation_date: str = None):
        """
        Параметры:
        ----------
        config_dir : Path
            Директория с конфигурационными файлами интервалов
        observation_date : str
            Дата наблюдения в формате 'YYYY-MM-DD' для выбора актуальной версии
        """
        if config_dir is None:
            # Определяем путь относительно текущего файла
            current_dir = Path(__file__).parent
            config_dir = current_dir / "config" / "forbidden_intervals"

        self.config_dir = Path(config_dir)
        self.registry_file = self.config_dir / "intervals_registry.json"
        self.observation_date = observation_date or datetime.now().strftime('%Y-%m-%d')
        self.version_info = None
        self.intervals = self._load_intervals_for_date()

        # Выводим информацию при инициализации
        self.print_info()

    def _load_registry(self) -> dict:
        """Загружает реестр версий"""
        if not self.registry_file.exists():
            print(f"⚠️  Реестр не найден: {self.registry_file}")
            print("   Создайте файл intervals_registry.json в папке config/forbidden_intervals/")
            return {"versions": [], "active_version": None}

        with open(self.registry_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _find_version_for_date(self, registry: dict) -> dict:
        """Находит версию, актуальную для заданной даты"""
        versions = registry.get("versions", [])
        if not versions:
            return None

        # Сортируем по дате начала действия
        versions_sorted = sorted(versions, key=lambda x: x["valid_from"])

        selected = None
        for v in versions_sorted:
            valid_from = v["valid_from"]
            valid_to = v.get("valid_to")

            if self.observation_date >= valid_from:
                if valid_to is None or self.observation_date <= valid_to:
                    selected = v

        if selected is None and versions_sorted:
            # Если дата раньше всех, берём самую первую
            selected = versions_sorted[0]
            print(f"⚠️  Дата {self.observation_date} раньше всех версий, используется версия {selected['version']}")

        return selected

    def _load_intervals_for_date(self) -> list:
        """Загружает интервалы для указанной даты"""
        registry = self._load_registry()

        if not registry.get("versions"):
            print("⚠️  Нет версий запрещённых интервалов в реестре")
            return []

        # Находим версию для даты
        self.version_info = self._find_version_for_date(registry)

        if not self.version_info:
            print(f"⚠️  Не найдена версия для даты {self.observation_date}")
            return []

        # Загружаем файл интервалов
        intervals_file = self.config_dir / self.version_info["file"]
        if not intervals_file.exists():
            print(f"⚠️  Файл интервалов не найден: {intervals_file}")
            return []

        with open(intervals_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        return data.get("intervals", [])

    def get_version_info(self) -> dict:
        """Возвращает информацию об используемой версии"""
        return self.version_info

    def is_forbidden(self, freq: float) -> bool:
        """Проверяет, попадает ли частота в запрещённый интервал"""
        for f_min, f_max in self.intervals:
            if f_min <= freq <= f_max:
                return True
        return False

    def mask_forbidden(self, freqs: np.ndarray, values: np.ndarray) -> np.ndarray:
        """
        Заменяет значения на NaN для запрещённых частот
        """
        if not self.intervals:
            return values

        result = values.copy().astype(np.float64)
        masked_count = 0

        for f_min, f_max in self.intervals:
            mask = (freqs >= f_min) & (freqs <= f_max)
            if np.any(mask):
                result[mask] = np.nan
                masked_count += np.sum(mask)

        if masked_count > 0:
            version_str = f"v{self.version_info['version']}" if self.version_info else "?"
            print(f"    🚫 Замаскировано {masked_count} точек в запрещённых интервалах (версия {version_str})")

        return result

    def get_mask(self, freqs: np.ndarray) -> np.ndarray:
        """Возвращает булеву маску: True для разрешённых частот"""
        mask = np.ones(len(freqs), dtype=bool)
        for f_min, f_max in self.intervals:
            mask = mask & ~((freqs >= f_min) & (freqs <= f_max))
        return mask

    def print_info(self):
        """Выводит информацию об используемой версии и интервалах"""
        if not self.intervals:
            print("⚠️  Запрещённые интервалы не загружены")
            return

        print("\n" + "=" * 60)
        print("ЗАПРЕЩЁННЫЕ ЧАСТОТНЫЕ ИНТЕРВАЛЫ")
        print("=" * 60)
        if self.version_info:
            print(f"Версия: {self.version_info['version']}")
            print(f"Действует с: {self.version_info['valid_from']}")
            if self.version_info.get('valid_to'):
                print(f"Действует до: {self.version_info['valid_to']}")
            print(f"Описание: {self.version_info.get('description', 'нет')}")
        print(f"Дата наблюдения: {self.observation_date}")
        print("-" * 60)
        for f_min, f_max in self.intervals:
            print(f"  {f_min:.0f} - {f_max:.0f} МГц  (ширина: {f_max - f_min:.0f} МГц)")
        print("=" * 60)


# Для тестирования
if __name__ == "__main__":
    # Тестируем загрузку
    forbidden = ForbiddenIntervals()
    print(f"\nЗагружено интервалов: {len(forbidden.intervals)}")
