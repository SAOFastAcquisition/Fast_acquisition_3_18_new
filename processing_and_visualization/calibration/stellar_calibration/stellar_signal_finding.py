import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import medfilt
from pathlib import Path
from scipy.optimize import curve_fit
import warnings
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from processing_and_visualization.visualisation.calibrated_loader import CalibratedDataLoader
from processing_and_visualization.visualisation.frequency_calculator import FrequencyCalculator
from processing_and_visualization.visualisation.resolution_reduser import ResolutionReducer


def remove_baseline_polynomial(_signal, deg=3, _mask_indices=None):
    """Вычитание полиномиального базлайна"""
    _n = len(_signal)
    _x = np.arange(_n)

    if _mask_indices is not None:
        _mask_indices = np.array(_mask_indices, dtype=int).flatten()
        _mask_indices = _mask_indices[(_mask_indices >= 0) & (_mask_indices < _n)]
        _mask = np.ones(_n, dtype=bool)
        if len(_mask_indices) > 0:
            _mask[_mask_indices] = False
        _baseline_indices = np.where(_mask)[0]
    else:
        _baseline_indices = np.arange(_n)

    _baseline_indices = np.array(_baseline_indices, dtype=int).flatten()
    _signal_values = _signal[_baseline_indices]

    if len(_baseline_indices) > deg:
        _coeffs = np.polyfit(_baseline_indices, _signal_values, deg)
        _baseline = np.polyval(_coeffs, _x)
    else:
        _baseline = np.full(_n, np.mean(_signal_values))

    return _signal - _baseline, _baseline


def remove_baseline_median(signal, window_size=51):
    """Вычитание медианного базлайна"""
    if window_size % 2 == 0:
        window_size += 1
    baseline = medfilt(signal, kernel_size=window_size)
    return signal - baseline, baseline


def gaussian(x, amplitude, mean, std):
    """Гауссова функция"""
    return amplitude * np.exp(-((x - mean) ** 2) / (2 * std ** 2))


def robust_gaussian_fit_no_baseline(signal, known_position, search_window=100, method='auto'):
    """Робастная оценка параметров гауссианы на фоне шума (baseline уже убран)"""
    start_idx = max(0, known_position - search_window // 2)
    end_idx = min(len(signal), known_position + search_window // 2)

    signal_segment = signal[start_idx:end_idx]
    x_segment = np.arange(len(signal_segment)) + start_idx

    if method == 'auto':
        return auto_method(signal_segment, x_segment, known_position)
    elif method == 'curve_fit':
        return curve_fit_method_no_baseline(signal_segment, x_segment, known_position)
    elif method == 'moment':
        return moment_method_no_baseline(signal_segment, x_segment, known_position)
    else:
        return curve_fit_method_no_baseline(signal_segment, x_segment, known_position)


def auto_method(signal_segment, x_segment, known_position):
    """Автоматический выбор лучшего метода"""
    moment_result = moment_method_no_baseline(signal_segment, x_segment, known_position)
    snr_estimate = moment_result['amplitude'] / np.std(signal_segment)

    if snr_estimate > 3 and len(signal_segment) > 20:
        try:
            curve_result = curve_fit_method_no_baseline(signal_segment, x_segment, known_position)
            model = gaussian(x_segment, curve_result['amplitude'], curve_result['mean'], curve_result['std'])
            residual = np.sum((signal_segment - model) ** 2)
            moment_model = gaussian(x_segment, moment_result['amplitude'], moment_result['mean'], moment_result['std'])
            moment_residual = np.sum((signal_segment - moment_model) ** 2)

            if residual < moment_residual * 0.9:
                return curve_result
        except:
            pass

    return moment_result


def curve_fit_method_no_baseline(signal_segment, x_segment, known_position):
    """Точная нелинейная подгонка без baseline"""
    try:
        amplitude_guess = np.max(signal_segment) - np.min(signal_segment)
        std_guess = len(signal_segment) / 6

        bounds = ([0, known_position - 10, 1],
                  [np.inf, known_position + 10, len(signal_segment) // 2])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            popt, pcov = curve_fit(gaussian, x_segment, signal_segment,
                                   p0=[amplitude_guess, known_position, std_guess],
                                   bounds=bounds, maxfev=5000)

        amplitude, mean, std = popt

        try:
            errors = np.sqrt(np.diag(pcov))
            amplitude_error, mean_error, std_error = errors
        except:
            amplitude_error, mean_error, std_error = 0, 0, 0

        return {
            'amplitude': amplitude, 'mean': mean, 'std': std,
            'amplitude_error': amplitude_error, 'std_error': std_error,
            'method': 'curve_fit', 'success': True
        }

    except Exception as e:
        print(f"Ошибка curve_fit: {e}")
        return moment_method_no_baseline(signal_segment, x_segment, known_position)


def moment_method_no_baseline(signal_segment, x_segment, known_position):
    """Метод моментов (быстрый и устойчивый)"""
    signal_centered = signal_segment - np.percentile(signal_segment, 10)
    amplitude = np.max(signal_centered)

    if amplitude <= 0:
        amplitude = np.max(signal_segment) - np.min(signal_segment)
        if amplitude <= 0:
            return {'amplitude': 0, 'mean': known_position, 'std': 10,
                    'method': 'moment', 'success': False}

    signal_normalized = signal_centered / amplitude
    x_relative = x_segment - known_position
    weights = np.maximum(0, signal_normalized)

    if np.sum(weights) > 0:
        variance = np.sum(weights * x_relative ** 2) / np.sum(weights)
        std_estimate = np.sqrt(max(1, variance))
    else:
        std_estimate = len(signal_segment) / 6

    return {
        'amplitude': amplitude, 'mean': known_position, 'std': std_estimate,
        'method': 'moment', 'success': True
    }


def estimate_snr(signal, signal_region, noise_region):
    """Оценка отношения сигнал/шум"""
    if len(noise_region) == 0 or len(signal_region) == 0:
        return 0

    signal_power = np.var(signal_region)
    noise_power = np.var(noise_region)

    if noise_power > 0:
        return signal_power / noise_power
    else:
        return float('inf')


def process_real_data(your_signal, sampling_rate=1.0, signal_regions=None, method='savgol'):
    """Обработка реальных данных - вычитание тренда"""
    if method == 'median':
        corrected, baseline = remove_baseline_median(your_signal)
    if method == 'poly':
        corrected, baseline = remove_baseline_polynomial(your_signal, _mask_indices=signal_regions)

    return corrected, baseline


def polynom_approx(_x, _y, _degree):
    """Аппроксимация полиномом"""
    _coefficients = np.polyfit(_x, _y, _degree)
    return _coefficients


def analyze_radio_signal(signal, known_position, search_window=100):
    """Анализ радиоастрономического сигнала"""
    result = robust_gaussian_fit_no_baseline(
        signal, known_position, search_window=search_window, method='auto'
    )

    if not result['success']:
        print("Не удалось оценить параметры сигнала")
        return None

    signal_region = slice(max(0, known_position - int(3 * result['std'])),
                          min(len(signal), known_position + int(3 * result['std'])))
    noise_region = slice(max(0, known_position - 200), max(0, known_position - 50))

    snr = estimate_snr(signal, signal[signal_region], signal[noise_region])

    return result, snr


def statistic_filter(_x, _y_fwhm, _y_ta, max_iter=10):
    """
    Статистическая фильтрация данных с одновременной фильтрацией FWHM и Ta.

    Parameters:
    -----------
    _x : array
        Частоты
    _y_fwhm : array
        Значения sigma (в отсчётах) для FWHM
    _y_ta : array
        Значения антенной температуры (K)
    max_iter : int
        Максимальное число итераций

    Returns:
    --------
    _x_filtered : array
        Отфильтрованные частоты
    _y_fwhm_filtered : array
        Отфильтрованные значения sigma
    _y_ta_filtered : array
        Отфильтрованные значения Ta
    _std_error : float
        Стандартная ошибка на последней итерации
    _poly_coeff : array
        Коэффициенты полинома
    """
    _poly_coeff = polynom_approx(_x, _y_fwhm, 1)
    _polynomial = np.poly1d(_poly_coeff)
    _y_pred = _polynomial(_x)
    _errors = _y_fwhm - _y_pred
    _std_error = np.std(_errors)
    _y_av = np.mean(_y_fwhm)
    _x1 = _x
    _y1_fwhm = _y_fwhm
    _y1_ta = _y_ta
    _y_pred1 = _y_pred
    _i = 0

    while ((5 * _std_error) > _y_av) and (_i < max_iter):
        _indices = np.where(abs(_y1_fwhm - _y_pred1) < 2 * _std_error)
        _x2 = _x1[_indices]
        _y2_fwhm = _y1_fwhm[_indices]
        _y2_ta = _y1_ta[_indices]
        _poly_coeff = polynom_approx(_x2, _y2_fwhm, 1)
        _polynomial1 = np.poly1d(_poly_coeff)
        _errors1 = _y2_fwhm - _polynomial1(_x2)
        _std_error = np.std(_errors1)
        _y_av = np.mean(_y2_fwhm)
        _x1 = _x2
        _y1_fwhm = _y2_fwhm
        _y1_ta = _y2_ta
        _y_pred1 = _polynomial1(_x2)
        _i += 1

        print(f'  Итерация {_i}: std_err = {_std_error:.4f}, осталось точек = {len(_x1)}')

    return _x1, _y1_fwhm, _y1_ta, _std_error, _poly_coeff


if __name__ == "__main__":

    # ==================== ПАРАМЕТРЫ ОБРАБОТКИ ====================
    measure_kind = '_3C84'
    primary_file = '2026-03-22_04+12'
    date = primary_file[:10].replace("-", "_", 2)
    az = primary_file[-3:]

    data_path = Path(f"G:/Fast_acquisition_3_18/2026/Converted_data_3_18/{date}{measure_kind}_conv/{primary_file}.nc")
    cal_storage = Path("G:/Fast_acquisition_3_18/2026/Calibration/Noise_gen")

    # Параметры усреднения
    dt = 0.014  # исходное временное разрешение (сек)
    kf = 4  # усреднение по частоте
    kt = 16  # усреднение по времени

    # Параметры обработки сигнала
    SEARCH_WINDOW = 150
    SNR_THRESHOLD = 3
    BASELINE_METHOD = 'median'
    BASELINE_MEDIAN_WINDOW = 51
    SIGNAL_RANGE_LOW = [610, 660]
    SIGNAL_RANGE_HIGH = [650, 710]
    KNOWN_POS_LOW_ORIGINAL = 636  # в исходных отсчётах (для kt=16)
    KNOWN_POS_HIGH_ORIGINAL = 685
    SIGMA_THRESHOLD_LOW = 7  # в отсчётах sigma (для kt=16)
    SIGMA_THRESHOLD_HIGH = 5

    # Масштабный коэффициент: 20.04 = 15 / cos(41°), dt * kt = новое разрешение в сек
    scale_coeff = 20.04 * dt * kt

    # ==================== ЗАГРУЗКА ДАННЫХ ====================
    loader = CalibratedDataLoader(cal_storage, subtract_bg=True)
    ds = loader.load(data_path, interactive=True)

    # Получаем поляризацию из данных
    polarization = 'left'  # можно заменить на ds.attrs.get('polarization', 'left')
    print(f"\nПоляризация: {polarization}")

    # Создаём редуктор и частотный калькулятор
    reducer = ResolutionReducer(ds)
    freq_calc = FrequencyCalculator(ds)

    # ==================== СБОР ДАННЫХ ====================
    sigma = []  # sigma в отсчётах
    amplitude = []  # антенная температура (K)
    frequencies = []  # частота (МГц)

    for band in [2, 3, 4, 5, 6, 7]:
        data_band = ds.power.sel(band=band, polarization=polarization)
        print(f"\nОбработка канала {band}, исходная форма: {data_band.shape}")

        averaged_t = reducer.apply_time_averaging(data_band, kt=kt)
        averaged_f = reducer.apply_freq_averaging(averaged_t, kf=kf)
        scans = averaged_f.values

        mask = freq_calc.get_useful_mask(band, kf)
        useful_freq = freq_calc.get_useful_frequencies(band, kf)
        data = scans[mask]  # форма: (n_time, n_freq)

        # Определяем параметры для поддиапазона
        if band < 4:
            signal_range = SIGNAL_RANGE_LOW
            known_pos = int(KNOWN_POS_LOW_ORIGINAL * 16 / kt)
        else:
            signal_range = SIGNAL_RANGE_HIGH
            known_pos = int(KNOWN_POS_HIGH_ORIGINAL * 16 / kt)

        print(f"  known_pos = {known_pos}, signal_range = {signal_range}")

        # Вычитаем baseline из всего 2D массива
        corrected_signal, baseline = process_real_data(data, 5.0, signal_range, BASELINE_METHOD)

        # Обрабатываем каждый частотный канал (временной ряд)
        for x, f in zip(corrected_signal, useful_freq):
            result, snr = analyze_radio_signal(x, known_pos, search_window=SEARCH_WINDOW)
            if snr > SNR_THRESHOLD:
                sigma.append(result['std'])
                amplitude.append(result['amplitude'])
                frequencies.append(f)

    # Преобразуем в массивы numpy
    sigma = np.array(sigma).flatten()
    amplitude = np.array(amplitude).flatten()
    frequencies = np.array(frequencies).flatten()
    print(f"\nВсего точек после отбора по SNR: {len(frequencies)}")

    # ==================== ФИЛЬТРАЦИЯ ПО ПОДДИАПАЗОНАМ ====================
    # Нижний поддиапазон (< 8800 МГц)
    mask_freq_low = frequencies < 8800
    freq_low = frequencies[mask_freq_low]
    sigma_low = sigma[mask_freq_low]
    amp_low = amplitude[mask_freq_low]

    # Отбор по sigma (отбрасываем явные выбросы)
    mask_sigma_low = sigma_low < SIGMA_THRESHOLD_LOW * 16 / kt
    freq_low_clean = freq_low[mask_sigma_low]
    sigma_low_clean = sigma_low[mask_sigma_low]
    amp_low_clean = amp_low[mask_sigma_low]

    print(f"Нижний поддиапазон: после отбора по sigma осталось {len(freq_low_clean)} точек")

    # Статистическая фильтрация (одновременно для sigma и amplitude)
    if len(freq_low_clean) > 3:
        freq_low_filt, sigma_low_filt, amp_low_filt, std_err1, coeff1 = statistic_filter(
            freq_low_clean, sigma_low_clean, amp_low_clean, max_iter=10
        )
        print(f"  После статистической фильтрации: {len(freq_low_filt)} точек")
    else:
        freq_low_filt, sigma_low_filt, amp_low_filt = np.array([]), np.array([]), np.array([])
        std_err1 = 0

    # Верхний поддиапазон (> 8800 МГц)
    mask_freq_high = frequencies > 8800
    freq_high = frequencies[mask_freq_high]
    sigma_high = sigma[mask_freq_high]
    amp_high = amplitude[mask_freq_high]

    mask_sigma_high = sigma_high < SIGMA_THRESHOLD_HIGH * 16 / kt
    freq_high_clean = freq_high[mask_sigma_high]
    sigma_high_clean = sigma_high[mask_sigma_high]
    amp_high_clean = amp_high[mask_sigma_high]

    print(f"Верхний поддиапазон: после отбора по sigma осталось {len(freq_high_clean)} точек")

    if len(freq_high_clean) > 3:
        freq_high_filt, sigma_high_filt, amp_high_filt, std_err2, coeff2 = statistic_filter(
            freq_high_clean, sigma_high_clean, amp_high_clean, max_iter=10
        )
        print(f"  После статистической фильтрации: {len(freq_high_filt)} точек")
    else:
        freq_high_filt, sigma_high_filt, amp_high_filt = np.array([]), np.array([]), np.array([])
        std_err2 = 0

    # ==================== ФОРМИРОВАНИЕ ИТОГОВЫХ МАССИВОВ ====================
    # Объединяем нижний и верхний поддиапазоны
    freq_master = np.hstack([freq_low_filt, freq_high_filt])
    sigma_master = np.hstack([sigma_low_filt, sigma_high_filt])
    ta_master = np.hstack([amp_low_filt, amp_high_filt])

    # Вычисляем FWHM в угловых секундах
    fwhm_master = 2.355 * sigma_master * scale_coeff

    print(f"\nИтоговое количество точек для сохранения: {len(freq_master)}")

    # ==================== ПАРАМЕТРЫ ДЛЯ СОХРАНЕНИЯ ====================
    processing_params = {
        'dt_original_sec': dt,
        'kt': kt,
        'kf': kf,
        'scale_coeff': scale_coeff,
        'search_window': SEARCH_WINDOW,
        'snr_threshold': SNR_THRESHOLD,
        'baseline_method': BASELINE_METHOD,
        'baseline_median_window': BASELINE_MEDIAN_WINDOW,
        'signal_range_low': SIGNAL_RANGE_LOW,
        'signal_range_high': SIGNAL_RANGE_HIGH,
        'known_pos_low_original': KNOWN_POS_LOW_ORIGINAL,
        'known_pos_high_original': KNOWN_POS_HIGH_ORIGINAL,
        'sigma_threshold_low': SIGMA_THRESHOLD_LOW,
        'sigma_threshold_high': SIGMA_THRESHOLD_HIGH,
        'statistic_filter_max_iter': 10,
    }

    # ==================== ВИЗУАЛИЗАЦИЯ ====================
    plt.figure(figsize=(12, 8))
    plt.suptitle(f'Наблюдения 3С84 {date} в азимуте {az}')

    # Верхний график: ширина диаграммы (FWHM)
    plt.subplot(2, 1, 1)

    # Линейная аппроксимация для нижней полосы (если есть данные)
    if len(freq_low_filt) > 2:
        x_smooth_low = np.linspace(min(freq_low_filt), max(freq_low_filt), 100)
        poly_low = np.poly1d(coeff1)
        y_smooth_low = poly_low(x_smooth_low)
        confidence1 = 1.96 * std_err1
        plt.fill_between(x_smooth_low,
                         (y_smooth_low - confidence1) * scale_coeff * 2.355,
                         (y_smooth_low + confidence1) * scale_coeff * 2.355,
                         alpha=0.2, color='blue', label='95% доверительный интервал')
        plt.plot(x_smooth_low, 2.355 * y_smooth_low * scale_coeff,
                 color='green', linestyle='--', label='Линейная аппроксимация')

    # Линейная аппроксимация для верхней полосы (если есть данные)
    if len(freq_high_filt) > 2:
        x_smooth_high = np.linspace(min(freq_high_filt), max(freq_high_filt), 100)
        poly_high = np.poly1d(coeff2)
        y_smooth_high = poly_high(x_smooth_high)
        confidence2 = 1.96 * std_err2
        plt.fill_between(x_smooth_high,
                         (y_smooth_high - confidence2) * scale_coeff * 2.355,
                         (y_smooth_high + confidence2) * scale_coeff * 2.355,
                         alpha=0.2, color='blue')
        plt.plot(x_smooth_high, 2.355 * y_smooth_high * scale_coeff,
                 color='green', linestyle='--')

    # Экспериментальные точки
    plt.plot(freq_master, fwhm_master, 'o', markersize=4, color='blue',
             label=f'Ширина ДН из наблюдений\nразрешение: {kt * dt:.2f} сек, {freq_calc.get_frequency_step(2, kf):.1f} МГц')

    plt.title('Ширина диаграммы направленности (гауссова модель)')
    plt.legend()
    plt.xlabel('Частота, МГц')
    plt.ylabel('FWHM, угл. сек.')
    plt.grid(True, alpha=0.3)

    # Нижний график: антенная температура
    plt.subplot(2, 1, 2)

    # Медианный baseline для Ta
    if len(ta_master) > 8:
        _, baseline_ta = remove_baseline_median(ta_master, window_size=8)
    else:
        baseline_ta = np.zeros_like(ta_master)

    plt.plot(freq_master, ta_master, 'o', markersize=2, label='Антенная температура в пике отклика')
    plt.plot(freq_master, baseline_ta, color='blue', linestyle='--',
             label='Аппроксимация медианным фильтром')
    plt.title('Антенная температура в пике отклика')
    plt.legend()
    plt.xlabel('Частота, МГц')
    plt.ylabel('Антенная температура, К')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # ==================== СОХРАНЕНИЕ РЕЗУЛЬТАТОВ ====================
    # TODO: Раскомментировать после реализации results_writer.py
    from results_writer import save_results

    save_results(
        source='3C84',
        date=date,
        azimuth=az,
        polarization=polarization,
        kt=kt,
        kf=kf,
        frequencies=freq_master,
        fwhm_values=fwhm_master,
        ta_values=ta_master,
        processing_params=processing_params,
        auto_overwrite=False  # будет запрашивать подтверждение при перезаписи
    )

    from results_reader import find_records

    # Показываем все записи для этого источника
    records = find_records(source='3C84')
    print(f"\n📊 Всего записей 3C84 в базе: {len(records)}")
    for r in records:
        print(f"   {r['id']}: {r['date']} {r['azimuth']} {r['polarization']} kt={r['kt']} kf={r['kf']}")

    print("\n✅ Обработка завершена")
