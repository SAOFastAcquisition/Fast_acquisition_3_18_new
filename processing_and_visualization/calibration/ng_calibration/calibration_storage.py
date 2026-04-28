"""
calibration_storage.py - управление хранилищем калибровок
"""
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import xarray as xr


class CalibrationStorage:
    """Хранилище результатов калибровок"""

    def __init__(self, storage_path: Path):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.db_file = self.storage_path / "calibrations_db.json"
        self.data = self._load()

    def _load(self) -> dict:
        """Загружает базу калибровок из файла"""
        if not self.db_file.exists():
            return {"calibrations": {}, "last_updated": None}

        try:
            with open(self.db_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            print(f"⚠️  Ошибка чтения файла {self.db_file}: {e}")
            print("   Создаётся новый файл базы данных")
            # Создаём резервную копию повреждённого файла
            if self.db_file.exists():
                backup_file = self.db_file.with_suffix('.json.bak')
                self.db_file.rename(backup_file)
                print(f"   Повреждённый файл сохранён как {backup_file}")
            return {"calibrations": {}, "last_updated": None}

    def _save(self):
        """Сохраняет базу калибровок в файл"""
        self.data["last_updated"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        # Создаём временный файл для безопасной записи
        temp_file = self.db_file.with_suffix('.json.tmp')
        try:
            with open(temp_file, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, indent=2, ensure_ascii=False)
            # Заменяем старый файл новым
            temp_file.replace(self.db_file)
        except Exception as e:
            print(f"❌ Ошибка сохранения: {e}")
            if temp_file.exists():
                temp_file.unlink()
            raise

    def add_calibration(self, date: str, results: dict, metadata: dict,
                        source: dict, comment: str = "", force: bool = False):
        """
        Добавляет результаты калибровки в базу
        """
        # Проверка на существование
        if date in self.data["calibrations"] and not force:
            print(f"\n⚠️  Внимание: Калибровка за {date} уже существует!")
            response = input("   Заменить существующую калибровку? (y/n): ").lower()
            if response != 'y':
                print(f"   ❌ Калибровка за {date} НЕ заменена")
                return False

            # Подготовка результатов
            serializable_results = {}
            for polarization, pol_data in results.items():
                serializable_results[polarization] = {}

                if 'channel_data' in pol_data:
                    # Преобразуем channel_data в сериализуемый формат
                    channel_data_serializable = {}
                    for channel_key, channel_data in pol_data['channel_data'].items():
                        channel_data_serializable[channel_key] = {
                            'inv_k': channel_data['inv_k'].tolist() if hasattr(channel_data['inv_k'],
                                                                               'tolist') else list(
                                channel_data['inv_k']),
                            'tsys': channel_data['tsys'].tolist() if hasattr(channel_data['tsys'], 'tolist') else list(
                                channel_data['tsys'])
                        }
                    serializable_results[polarization] = {
                        'channel_data': channel_data_serializable,
                        'n_aver_cal': int(pol_data.get('n_aver_cal', 32)) if pol_data.get('n_aver_cal') else 32,
                        'n_bins': int(pol_data.get('n_bins', 1024)) if pol_data.get('n_bins') else 1024
                    }
                else:
                    serializable_results[polarization] = pol_data

        # Подготовка записи
        self.data["calibrations"][date] = {
            "comment": comment,
            "source": source,
            "metadata": metadata,
            **serializable_results
        }
        self._save()

        print(f"✅ Калибровка за {date} {'добавлена' if not force else 'перезаписана'} в базу")
        return True

    def _serialize_source(self, source: dict) -> dict:
        """Преобразует source для JSON сериализации"""
        result = {}
        for key, value in source.items():
            if value is None:
                result[key] = None
            elif isinstance(value, dict):
                result[key] = self._serialize_source(value)
            elif isinstance(value, Path):
                result[key] = str(value)  # Path -> str
            elif isinstance(value, tuple):
                result[key] = list(value)  # tuple -> list
            else:
                result[key] = value
        return result

    def get_source_info(self, date: str) -> dict:
        """Возвращает информацию об исходных данных для калибровки"""
        cal = self.get_calibration(date)
        if cal:
            return cal.get("source", {})
        return None

    def _serialize_metadata(self, metadata: dict) -> dict:
        """Рекурсивно преобразует метаданные для JSON сериализации"""
        result = {}
        for k, v in metadata.items():
            if v is None:
                result[k] = None
            elif hasattr(v, 'item'):  # numpy scalar
                result[k] = v.item()
            elif isinstance(v, (np.integer, np.floating)):
                result[k] = int(v)
            elif isinstance(v, dict):
                result[k] = self._serialize_metadata(v)
            elif isinstance(v, list):
                result[k] = [self._serialize_item(item) for item in v]
            else:
                result[k] = v
        return result

    def _serialize_item(self, item):
        """Сериализует отдельный элемент"""
        if hasattr(item, 'item'):
            return item.item()
        elif isinstance(item, (np.integer, np.floating)):
            return int(item)
        else:
            return item

    def get_calibration(self, date: str) -> dict:
        """Возвращает калибровку по дате"""
        cal = self.data["calibrations"].get(date, None)
        if cal is None:
            return None

        result = cal.copy()

        for pol in ['left', 'right']:
            if pol in result:
                pol_data = result[pol]
                # Новая структура: channel_data
                if isinstance(pol_data, dict) and 'channel_data' in pol_data:
                    for channel_key, ch_data in pol_data['channel_data'].items():
                        if 'inv_k' in ch_data:
                            ch_data['inv_k'] = np.array(ch_data['inv_k'])
                        if 'tsys' in ch_data:
                            ch_data['tsys'] = np.array(ch_data['tsys'])
                # Старая структура: прямые массивы
                elif isinstance(pol_data, dict):
                    if 'inv_k' in pol_data:
                        pol_data['inv_k'] = np.array(pol_data['inv_k'])
                    if 'tsys' in pol_data:
                        pol_data['tsys'] = np.array(pol_data['tsys'])

        return result

    def exists(self, date: str) -> bool:
        """Проверяет, существует ли калибровка с указанной датой"""
        return date in self.data["calibrations"]

    def get_calibration_info(self, date: str) -> dict:
        """Возвращает информацию о калибровке без загрузки полных данных"""
        if date not in self.data["calibrations"]:
            return None

        cal = self.data["calibrations"][date]
        return {
            'date': date,
            'comment': cal.get('comment', ''),
            'timestamp': cal.get('metadata', {}).get('timestamp', 'unknown'),
            'n_aver': cal.get('metadata', {}).get('n_aver', '?'),
            'has_left': 'left' in cal,
            'has_right': 'right' in cal
        }

    def list_calibrations(self) -> list:
        """Возвращает список всех дат калибровок"""
        return sorted(self.data["calibrations"].keys(), reverse=True)

    def update_comment(self, date: str, comment: str):
        """Обновляет комментарий к калибровке"""
        if date in self.data["calibrations"]:
            self.data["calibrations"][date]["comment"] = comment
            self._save()
            print(f"✅ Комментарий для {date} обновлён")

    def delete_calibration(self, date: str):
        """Удаляет калибровку по дате"""
        if date in self.data["calibrations"]:
            del self.data["calibrations"][date]
            self._save()
            print(f"✅ Калибровка за {date} удалена")

    def export_to_netcdf(self, date: str, output_path: Path):
        """Экспортирует калибровку в NetCDF"""
        cal = self.get_calibration(date)
        if not cal:
            print(f"❌ Калибровка за {date} не найдена")
            return

        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        for polarization in ['left', 'right']:
            if polarization in cal:
                data = cal[polarization]
                ds = xr.Dataset(
                    {'inv_k': (['frequency'], data['inv_k']),
                     'tsys': (['frequency'], data['tsys'])},
                    coords={'frequency': data['frequencies']},
                    attrs={
                        'polarization': polarization,
                        'date': date,
                        'comment': cal.get('comment', ''),
                        'n_aver': cal['metadata'].get('n_aver'),
                        'attenuators': str(cal['metadata'].get('attenuators', {}))
                    }
                )
                nc_path = output_path / f"{date}_{polarization}_calibration.nc"
                ds.to_netcdf(nc_path)
                print(f"✅ Экспортировано: {nc_path}")

    def print_summary(self):
        """Выводит сводку всех калибровок"""
        print("\n" + "=" * 80)
        print("ИСТОРИЯ КАЛИБРОВОК")
        print("=" * 80)

        if not self.data["calibrations"]:
            print("Нет сохранённых калибровок")
            return

        for date in self.list_calibrations():
            cal = self.data["calibrations"][date]
            print(f"\n📅 {date}")
            if cal.get('comment'):
                print(f"   💬 {cal['comment']}")
            print(f"   🕐 {cal.get('metadata', {}).get('timestamp', 'unknown')}")

            # Читаем n_aver_cal (новое название) или n_aver (старое)
            metadata = cal.get('metadata', {})
            n_aver = metadata.get('n_aver_cal', metadata.get('n_aver', '?'))
            n_bins = metadata.get('n_bins', '?')
            print(f"   📊 n_aver_cal = {n_aver}, n_bins = {n_bins}")

            # Статистика по поляризациям и каналам
            for pol in ['left', 'right']:
                if pol in cal:
                    pol_data = cal[pol]
                    # Проверяем новую структуру
                    if isinstance(pol_data, dict) and 'channel_data' in pol_data:
                        channel_data = pol_data['channel_data']
                        for channel_key, ch_data in channel_data.items():
                            if 'inv_k' in ch_data and ch_data['inv_k']:
                                inv_k = np.array(ch_data['inv_k'])
                                tsys = np.array(ch_data['tsys'])
                                inv_k_valid = inv_k[~np.isnan(inv_k)]
                                tsys_valid = tsys[~np.isnan(tsys)]
                                if len(inv_k_valid) > 0:
                                    print(
                                        f"   {pol.upper()} {channel_key}: inv_k = {np.mean(inv_k_valid):.2e} ± {np.std(inv_k_valid):.2e}, "
                                        f"T_сш = {np.mean(tsys_valid):.1f} ± {np.std(tsys_valid):.1f} K")
                    elif 'inv_k' in pol_data and pol_data['inv_k']:
                        # Старая структура
                        inv_k = np.array(pol_data['inv_k'])
                        tsys = np.array(pol_data['tsys'])
                        inv_k_valid = inv_k[~np.isnan(inv_k)]
                        tsys_valid = tsys[~np.isnan(tsys)]
                        if len(inv_k_valid) > 0:
                            print(f"   {pol.upper()}: inv_k = {np.mean(inv_k_valid):.2e} ± {np.std(inv_k_valid):.2e}, "
                                  f"T_сш = {np.mean(tsys_valid):.1f} ± {np.std(tsys_valid):.1f} K")
