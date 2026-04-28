"""
calibration_provider.py - единый API для доступа к калибровкам
"""
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple

# Импортируем BAND_TABLE для расчёта частот
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from visualisation.frequency_calculator import BAND_TABLE


class CalibrationProvider:
    """
    Провайдер калибровочных коэффициентов

    Работает в формате JSON (как при локальном, так и при сетевом вызове)
    """

    def __init__(self, storage_path: Path):
        """
        Параметры:
        ----------
        storage_path : Path
            Путь к директории с calibrations_db.json
        """
        self.storage_path = Path(storage_path)
        self.storage_root = self.storage_path.parent  # добавляем storage_root
        self.db_file = self.storage_path / "calibrations_db.json"
        self._cache = {}

    def _load_db(self) -> dict:
        """Загружает базу калибровок"""
        if not self.db_file.exists():
            raise FileNotFoundError(f"База калибровок не найдена: {self.db_file}")

        with open(self.db_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _downsample_by_averaging(self, data: np.ndarray,
                                  n_aver_cal: int,
                                  n_aver_req: int) -> np.ndarray:
        """
        Прореживание массива усреднением блоков

        Параметры:
        ----------
        data : np.ndarray
            Исходный массив размером n_bins_cal
        n_aver_cal : int
            Исходное разрешение (32, 64, ...)
        n_aver_req : int
            Требуемое разрешение

        Returns:
        --------
        np.ndarray
            Прореженный массив
        """
        ratio = n_aver_req // n_aver_cal

        if ratio <= 1:
            # Интерполяция (увеличение разрешения)
            n_bins_cal = len(data)
            n_bins_req = n_bins_cal * n_aver_cal // n_aver_req
            x_cal = np.arange(n_bins_cal)
            x_req = np.linspace(0, n_bins_cal - 1, n_bins_req)
            return np.interp(x_req, x_cal, data)
        else:
            # Усреднение (уменьшение разрешения)
            n_bins_cal = len(data)
            n_bins_req = n_bins_cal // ratio
            reshaped = data[:n_bins_req * ratio].reshape(n_bins_req, ratio)
            return np.nanmean(reshaped, axis=1)

    def _correct_by_attenuators(self, cal_freqs: np.ndarray,
                                 cal_inv_k: np.ndarray,
                                 cal_attenuators: dict,
                                 req_attenuators: dict) -> np.ndarray:
        """
        Корректирует калибровочный коэффициент под аттенюаторы клиента

        Формула: K_inv_клиент = K_inv_калибр × 10^((ΣAtt_клиент - ΣAtt_калибр)/10)
        """
        if not req_attenuators or not cal_attenuators:
            return cal_inv_k.copy()

        result = cal_inv_k.copy()

        for channel in range(2, 8):
            channel_key = f'channel{channel}'
            if channel_key not in cal_attenuators or channel_key not in req_attenuators:
                continue

            sum_cal = (cal_attenuators[channel_key].get('att1', 0) +
                       cal_attenuators[channel_key].get('att2', 0) +
                       cal_attenuators[channel_key].get('att3', 0))
            sum_req = (req_attenuators[channel_key].get('att1', 0) +
                       req_attenuators[channel_key].get('att2', 0) +
                       req_attenuators[channel_key].get('att3', 0))

            correction = 10 ** ((sum_req - sum_cal) / 10)

            info = BAND_TABLE[channel]
            mask = (cal_freqs >= info.freq_min) & (cal_freqs <= info.freq_max)

            if np.any(mask):
                result[mask] = cal_inv_k[mask] * correction

        return result

    def _calculate_frequencies(self, channel: int, n_bins: int) -> np.ndarray:
        """Вычисляет частоты для канала (вся зона Найквиста)"""
        info = BAND_TABLE[channel]
        delta_f = (info.nyquist_max - info.nyquist_min) / n_bins
        return info.nyquist_min + (np.arange(n_bins) + 0.5) * delta_f

    def process_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Обрабатывает запрос клиента и возвращает ответ

        Параметры:
        ----------
        request : dict
            JSON-подобный словарь с запросом

        Returns:
        --------
        dict
            JSON-подобный словарь с ответом
        """
        try:
            # Проверка обязательных полей
            method = request.get('method')
            date = request.get('date')
            client_params = request.get('client_params', {})
            requested_data = request.get('requested_data', {})

            # Извлекаем параметры клиента
            n_aver_req = client_params.get('n_aver', 32)
            req_attenuators = client_params.get('attenuators', {})

            # Извлекаем параметры запроса
            polarizations = requested_data.get('polarizations', ['left', 'right'])
            channels = requested_data.get('channels', [2, 3, 4, 5, 6, 7])
            include_metadata = requested_data.get('include_metadata', True)

            # Для метода moon дополнительно извлекаем azimuth
            azimuth = request.get('azimuth') if method == 'moon' else None

            # Для методов, которым нужны частоты (опционально)
            frequencies = requested_data.get('frequencies', None)

            # Обработка разных методов калибровки
            if method == 'noise_gen':
                return self._get_noise_gen_calibration(date, frequencies, req_attenuators, n_aver_req)
            elif method == 'moon':
                return self._get_moon_calibration(date, azimuth, frequencies, req_attenuators, n_aver_req)
            elif method in ['black_body']:
                return {
                    'status': 'error',
                    'message': f'Метод {method}将在后续版本实现'
                }

            # Для остальных методов (старая логика для noise_gen, если не сработало)
            if not date:
                return {
                    'status': 'error',
                    'message': 'Не указана дата калибровки'
                }

            # Загружаем базу
            db = self._load_db()

            if date not in db['calibrations']:
                return {
                    'status': 'error',
                    'message': f'Калибровка за {date} не найдена'
                }

            cal_data = db['calibrations'][date]

            # Получаем параметры калибровки
            metadata = cal_data.get('metadata', {})
            n_aver_cal = metadata.get('n_aver_cal', 32)
            cal_attenuators = metadata.get('attenuators', {})
            forbidden_intervals = metadata.get('forbidden_intervals', {})

            # Формируем ответ
            response = {
                'status': 'success',
                'method': 'noise_gen',
                'date': date,
                'calibration': {}
            }

            # Для каждой запрошенной поляризации
            for pol in polarizations:
                if pol not in cal_data:
                    continue

                pol_data = cal_data[pol]

                # Новая структура: channel_data
                if 'channel_data' in pol_data:
                    channel_data = pol_data['channel_data']
                    response['calibration'][pol] = {}

                    for channel in channels:
                        channel_key = f'channel{channel}'
                        if channel_key not in channel_data:
                            continue

                        # Получаем исходные данные
                        inv_k_raw = np.array(channel_data[channel_key]['inv_k'])
                        tsys_raw = np.array(channel_data[channel_key]['tsys'])

                        # Вычисляем частоты (нужны для коррекции по аттенюаторам)
                        n_bins_cal = len(inv_k_raw)
                        freqs = self._calculate_frequencies(channel, n_bins_cal)

                        # 1. Коррекция по аттенюаторам
                        inv_k_corrected = self._correct_by_attenuators(
                            freqs, inv_k_raw, cal_attenuators, req_attenuators
                        )

                        # 2. Прореживание под разрешение клиента
                        inv_k_downsampled = self._downsample_by_averaging(
                            inv_k_corrected, n_aver_cal, n_aver_req
                        )
                        tsys_downsampled = self._downsample_by_averaging(
                            tsys_raw, n_aver_cal, n_aver_req
                        )

                        # Сохраняем результат
                        response['calibration'][pol][channel_key] = {
                            'inv_k': inv_k_downsampled.tolist(),
                            'tsys': tsys_downsampled.tolist()
                        }

            # Добавляем метаданные
            if include_metadata:
                response['metadata'] = {
                    'n_aver_cal': n_aver_cal,
                    'forbidden_intervals': forbidden_intervals,
                    'timestamp': metadata.get('timestamp', '')
                }

            return response

        except Exception as e:
            return {
                'status': 'error',
                'message': str(e)
            }

    def get_calibration(self, method: str, date: str = None,
                        frequencies: np.ndarray = None,
                        attenuators: dict = None,
                        n_aver: int = None,
                        azimuth: str = None,
                        polarizations: list = None,
                        channels: list = None,
                        include_metadata: bool = True) -> Dict:
        """
        Упрощённый метод для локального вызова (без JSON)
        """
        request = {
            'method': method,
            'date': date,
            'client_params': {
                'n_aver': n_aver if n_aver is not None else 32,
                'attenuators': attenuators or {}
            },
            'requested_data': {
                'polarizations': polarizations or ['left', 'right'],
                'channels': channels or [2, 3, 4, 5, 6, 7],
                'include_metadata': include_metadata
            }
        }

        # Добавляем частоты, если указаны
        if frequencies is not None:
            request['requested_data']['frequencies'] = frequencies.tolist() if hasattr(frequencies, 'tolist') else list(
                frequencies)

        # Добавляем azimuth для метода moon
        if method == 'moon' and azimuth is not None:
            request['azimuth'] = azimuth

        return self.process_request(request)

    def _get_noise_gen_calibration(self, date: str, frequencies: np.ndarray = None,
                                   attenuators: dict = None, n_aver: int = None) -> Dict:
        cache_key = f"noise_gen_{date}"

        if cache_key not in self._cache:
            db = self._load_db()

            if date not in db['calibrations']:
                return {
                    'status': 'error',
                    'message': f'Калибровка по ГШ за {date} не найдена'
                }

            cal = db['calibrations'][date]

            # Проверяем структуру
            if 'channel_data' in cal.get('left', {}):
                # Новая структура — преобразуем
                self._cache[cache_key] = self._convert_channel_data(cal)
            else:
                # Старая структура (объединённая)
                self._cache[cache_key] = {
                    'left': {
                        'inv_k': np.array(cal['left']['inv_k']),
                        'tsys': np.array(cal['left']['tsys'])
                    },
                    'right': {
                        'inv_k': np.array(cal['right']['inv_k']),
                        'tsys': np.array(cal['right']['tsys'])
                    },
                    'metadata': cal.get('metadata', {}),
                    'comment': cal.get('comment', '')
                }

        cal_data = self._cache[cache_key]

        # Проверяем, что данные загружены
        if not cal_data.get('left'):
            return {
                'status': 'error',
                'message': f'Некорректная структура калибровки для {date}'
            }

        result = {}
        for pol in ['left', 'right']:
            if pol not in cal_data:
                continue

            result[pol] = {}
            for channel_key, channel_data in cal_data[pol].items():
                result[pol][channel_key] = {
                    'inv_k': channel_data['inv_k'].tolist(),
                    'tsys': channel_data['tsys'].tolist()
                }

        return {
            'status': 'success',
            'method': 'noise_gen',
            'date': date,
            'calibration': result,
            'metadata': {
                'n_aver_cal': cal_data['metadata'].get('n_aver_cal'),
                'forbidden_intervals': cal_data['metadata'].get('forbidden_intervals', {})
            }
        }

    def _get_moon_calibration(self, date: str, azimuth: str,
                              frequencies: np.ndarray = None,
                              attenuators: dict = None,
                              n_aver: int = None) -> Dict:
        """
        Загружает калибровку по Луне из moon_calibrations_db.json

        Параметры:
        ----------
        date : str
            Дата калибровки (формат 'YYYY-MM-DD')
        azimuth : str
            Азимут (например, '+00', '-90', '+24')
        frequencies : np.ndarray
            Запрошенные частоты (не используется, возвращается вся зона)
        attenuators : dict
            Аттенюаторы (не используются для Луны)
        n_aver : int
            Разрешение (не используется для Луны)

        Returns:
        --------
        dict
            Ответ в формате, совместимом с noise_gen
        """
        """
            Загружает калибровку по Луне из moon_calibrations_db.json
            """
        # Определяем корневую папку Calibration
        # self.storage_path может быть .../Calibration/Noise_gen или .../Calibration
        if self.storage_path.name == "Noise_gen":
            cal_root = self.storage_path.parent
        else:
            cal_root = self.storage_path

        moon_cal_file = cal_root / "Moon_calibration" / "moon_calibrations_db.json"

        if not moon_cal_file.exists():
            return {
                'status': 'error',
                'message': f'Файл калибровки по Луне не найден: {moon_cal_file}'
            }

        try:
            with open(moon_cal_file, 'r', encoding='utf-8') as f:
                moon_db = json.load(f)
        except Exception as e:
            return {
                'status': 'error',
                'message': f'Ошибка чтения файла: {e}'
            }

        # Формируем ключ для поиска
        key = f"moon_{date}"

        if key not in moon_db.get('calibrations', {}):
            return {
                'status': 'error',
                'message': f'Калибровка по Луне за дату {date} не найдена'
            }

        cal_data = moon_db['calibrations'][key]

        # Проверяем наличие азимута
        azimuths = cal_data.get('azimuths', {})
        if azimuth not in azimuths:
            return {
                'status': 'error',
                'message': f'Азимут {azimuth} не найден в калибровке за {date}'
            }

        azimuth_data = azimuths[azimuth]

        # Формируем ответ
        result = {
            'status': 'success',
            'method': 'moon',
            'date': date,
            'azimuth': azimuth,
            'calibration': {},
            'metadata': {
                'temperature_model': cal_data.get('temperature_model', ''),
                'filter_params': cal_data.get('filter_params', {}),
                'outlier_masking': cal_data.get('outlier_masking', {}),
                'timestamp': cal_data.get('timestamp', '')
            }
        }

        # Добавляем калибровочные коэффициенты для каждой поляризации
        for polarization in ['left', 'right']:
            if polarization not in azimuth_data:
                continue

            pol_data = azimuth_data[polarization]
            result['calibration'][polarization] = {}

            for channel_key, channel_data in pol_data.items():
                inv_k = np.array(channel_data['inv_k'])
                n_bins = len(inv_k)

                # tsys = 0 для совместимости с noise_gen
                result['calibration'][polarization][channel_key] = {
                    'inv_k': inv_k.tolist(),
                    'tsys': [0.0] * n_bins
                }

        if not result['calibration']:
            return {
                'status': 'error',
                'message': f'Нет данных для поляризаций в азимуте {azimuth}'
            }

        return result

    def _convert_channel_data(self, cal: dict) -> dict:
        """
        Преобразует новую структуру channel_data в формат, понятный _calibrate_power
        Возвращает структуру: {polarization: {channel_key: {'inv_k': [], 'tsys': []}}}
        """
        result = {
            'left': {},
            'right': {},
            'metadata': cal.get('metadata', {})
        }

        for pol in ['left', 'right']:
            if pol not in cal:
                continue

            pol_data = cal[pol]
            if 'channel_data' not in pol_data:
                continue

            for channel in [2, 3, 4, 5, 6, 7]:
                channel_key = f'channel{channel}'
                if channel_key not in pol_data['channel_data']:
                    continue

                result[pol][channel_key] = {
                    'inv_k': np.array(pol_data['channel_data'][channel_key]['inv_k']),
                    'tsys': np.array(pol_data['channel_data'][channel_key]['tsys'])
                }

        return result

    def _adapt_calibration(self, cal_inv_k: np.ndarray, cal_tsys: np.ndarray,
                           req_attenuators: dict, cal_attenuators: dict) -> Dict:
        """
        Упрощённая адаптация без пересчёта частот
        """
        # Коррекция по аттенюаторам (упрощённо, без частот)
        inv_k_corrected = self._correct_by_attenuators_simple(
            cal_inv_k, cal_attenuators, req_attenuators
        )

        return {
            'inv_k': inv_k_corrected.tolist(),
            'tsys': cal_tsys.tolist()
        }

    def _resample_calibration(self, cal_freqs: np.ndarray,
                              cal_inv_k: np.ndarray,
                              cal_tsys: np.ndarray,
                              req_freqs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Приводит калибровку к частотной сетке клиента
        """
        if len(cal_freqs) == 0 or len(req_freqs) == 0:
            return np.array([]), np.array([])

        cal_step = np.mean(np.diff(cal_freqs))
        req_step = np.mean(np.diff(req_freqs)) if len(req_freqs) > 1 else cal_step

        inv_k_result = np.full(len(req_freqs), np.nan)
        tsys_result = np.full(len(req_freqs), np.nan)

        if req_step >= cal_step - 1e-10:
            # Усреднение
            half_step = req_step / 2
            for i, f_req in enumerate(req_freqs):
                mask = (cal_freqs >= f_req - half_step) & (cal_freqs <= f_req + half_step)
                if np.any(mask):
                    inv_k_result[i] = np.nanmean(cal_inv_k[mask])
                    tsys_result[i] = np.nanmean(cal_tsys[mask])
        else:
            # Интерполяция
            inv_k_result = np.interp(req_freqs, cal_freqs, cal_inv_k,
                                     left=np.nan, right=np.nan)
            tsys_result = np.interp(req_freqs, cal_freqs, cal_tsys,
                                    left=np.nan, right=np.nan)

        return inv_k_result, tsys_result


# Для тестирования
if __name__ == "__main__":
    provider = CalibrationProvider(Path("G:/Fast_acquisition_3_18/2026/Calibration/Noise_gen"))

    # Тестовый запрос в формате JSON
    request = {
        "method": "noise_gen",
        "date": "2026-03-19",
        "client_params": {
            "n_aver": 32,
            "attenuators": {
                "channel2": {"att1": 0, "att2": 5, "att3": 10},
                "channel3": {"att1": 0, "att2": 10, "att3": 10},
                "channel4": {"att1": 0, "att2": 5, "att3": 5},
                "channel5": {"att1": 0, "att2": 15, "att3": 15},
                "channel6": {"att1": 0, "att2": 15, "att3": 15},
                "channel7": {"att1": 0, "att2": 15, "att3": 20}
            }
        },
        "requested_data": {
            "polarizations": ["left"],
            "channels": [2, 3, 4, 5, 6, 7],
            "include_metadata": True
        }
    }

    response = provider.process_request(request)

    print(f"Status: {response['status']}")
    if response['status'] == 'success':
        print(f"Method: {response['method']}")
        print(f"Date: {response['date']}")
        for pol in response['calibration']:
            print(f"\n{pol.upper()}:")
            for ch, data in response['calibration'][pol].items():
                print(f"  {ch}: inv_k shape = {len(data['inv_k'])}, tsys shape = {len(data['tsys'])}")
        if 'metadata' in response:
            print(f"\nMetadata: n_aver_cal = {response['metadata']['n_aver_cal']}")
    else:
        print(f"Error: {response['message']}")
