"""
波形处理模块
包含波形预处理、滤波、震相自动识别等功能
"""

import numpy as np
from scipy import signal
from scipy.fft import fft, fftfreq
from scipy.signal import butter, filtfilt, lfilter, iirfilter
from .data_parser import SeismicData


class WaveformProcessor:
    """波形处理器类"""

    def __init__(self):
        self.processing_steps = []

    def detrend(self, data, method='linear'):
        """
        去趋势

        参数:
            data: SeismicData或numpy数组
            method: 'linear' 或 'constant'

        返回:
            处理后的数据
        """
        if isinstance(data, SeismicData):
            original = data.data.copy()
            if method == 'linear':
                processed = signal.detrend(original, type='linear')
            else:
                processed = original - np.mean(original)
            result = self._copy_data(data)
            result.data = processed
            self.processing_steps.append(f"detrend({method})")
            return result
        else:
            if method == 'linear':
                return signal.detrend(data, type='linear')
            else:
                return data - np.mean(data)

    def demean(self, data):
        """去均值"""
        return self.detrend(data, method='constant')

    def bandpass_filter(self, data, freq_min, freq_max, order=4):
        """
        带通滤波

        参数:
            data: SeismicData或numpy数组
            freq_min: 低频截止 (Hz)
            freq_max: 高频截止 (Hz)
            order: 滤波器阶数

        返回:
            滤波后的数据
        """
        if isinstance(data, SeismicData):
            fs = data.sample_rate
            nyq = 0.5 * fs
            low = freq_min / nyq
            high = freq_max / nyq

            if high >= 1.0:
                high = 0.99

            b, a = butter(order, [low, high], btype='band')
            filtered = filtfilt(b, a, data.data)

            result = self._copy_data(data)
            result.data = filtered
            self.processing_steps.append(f"bandpass({freq_min}-{freq_max}Hz)")
            return result
        else:
            raise ValueError("带通滤波需要SeismicData对象以获取采样率")

    def lowpass_filter(self, data, freq, order=4):
        """低通滤波"""
        if isinstance(data, SeismicData):
            fs = data.sample_rate
            nyq = 0.5 * fs
            f = freq / nyq
            if f >= 1.0:
                f = 0.99
            b, a = butter(order, f, btype='low')
            filtered = filtfilt(b, a, data.data)
            result = self._copy_data(data)
            result.data = filtered
            self.processing_steps.append(f"lowpass({freq}Hz)")
            return result
        else:
            raise ValueError("低通滤波需要SeismicData对象")

    def highpass_filter(self, data, freq, order=4):
        """高通滤波"""
        if isinstance(data, SeismicData):
            fs = data.sample_rate
            nyq = 0.5 * fs
            f = freq / nyq
            b, a = butter(order, f, btype='high')
            filtered = filtfilt(b, a, data.data)
            result = self._copy_data(data)
            result.data = filtered
            self.processing_steps.append(f"highpass({freq}Hz)")
            return result
        else:
            raise ValueError("高通滤波需要SeismicData对象")

    def normalize(self, data, method='max'):
        """
        波形归一化

        参数:
            data: SeismicData或numpy数组
            method: 'max' (最大幅值归一化), 'rms' (RMS归一化), 'zscore' (Z-score标准化)

        返回:
            归一化后的数据
        """
        if isinstance(data, SeismicData):
            d = data.data.copy()
            if method == 'max':
                max_val = np.max(np.abs(d))
                if max_val > 0:
                    d = d / max_val
            elif method == 'rms':
                rms = np.sqrt(np.mean(d ** 2))
                if rms > 0:
                    d = d / rms
            elif method == 'zscore':
                mean = np.mean(d)
                std = np.std(d)
                if std > 0:
                    d = (d - mean) / std

            result = self._copy_data(data)
            result.data = d
            self.processing_steps.append(f"normalize({method})")
            return result
        else:
            d = data.copy()
            if method == 'max':
                max_val = np.max(np.abs(d))
                if max_val > 0:
                    d = d / max_val
            return d

    def taper(self, data, taper_type='hann', width=0.05):
        """
        加窗/锥度处理

        参数:
            data: SeismicData或numpy数组
            taper_type: 'hann', 'hamming', 'blackman', 'cosine'
            width: 窗宽比例 (0-0.5)

        返回:
            加窗后的数据
        """
        if isinstance(data, SeismicData):
            n = data.npts
            if taper_type == 'hann':
                window = np.hanning(n)
            elif taper_type == 'hamming':
                window = np.hamming(n)
            elif taper_type == 'blackman':
                window = np.blackman(n)
            elif taper_type == 'cosine':
                window = np.ones(n)
                w = int(n * width)
                cos_part = np.cos(np.linspace(-np.pi / 2, 0, w)) ** 2
                window[:w] = cos_part
                window[-w:] = cos_part[::-1]
            else:
                window = np.ones(n)

            result = self._copy_data(data)
            result.data = data.data * window
            self.processing_steps.append(f"taper({taper_type})")
            return result
        else:
            n = len(data)
            if taper_type == 'hann':
                window = np.hanning(n)
            else:
                window = np.ones(n)
            return data * window

    def trim(self, data, start_time, end_time):
        """
        截取时间段

        参数:
            data: SeismicData对象
            start_time: 开始时间 (秒)
            end_time: 结束时间 (秒)

        返回:
            截取后的数据
        """
        if not isinstance(data, SeismicData):
            raise ValueError("需要SeismicData对象")

        start_idx = int(start_time * data.sample_rate)
        end_idx = int(end_time * data.sample_rate)

        start_idx = max(0, start_idx)
        end_idx = min(data.npts, end_idx)

        result = self._copy_data(data)
        result.data = data.data[start_idx:end_idx].copy()
        result.npts = len(result.data)
        if data.start_time is not None:
            from datetime import timedelta
            result.start_time = data.start_time + timedelta(seconds=start_time / data.sample_rate)
            result.end_time = data.start_time + timedelta(seconds=end_idx / data.sample_rate)

        self.processing_steps.append(f"trim({start_time}-{end_time}s)")
        return result

    def compute_spectrum(self, data):
        """
        计算频谱

        参数:
            data: SeismicData或numpy数组

        返回:
            (freqs, spectrum) 元组
        """
        if isinstance(data, SeismicData):
            n = data.npts
            fs = data.sample_rate
            d = data.data
        else:
            n = len(data)
            fs = 1.0
            d = data

        yf = fft(d)
        xf = fftfreq(n, 1 / fs)[:n // 2]
        spectrum = 2.0 / n * np.abs(yf[0:n // 2])

        return xf, spectrum

    def compute_stalta(self, data, sta_len=1.0, lta_len=10.0):
        """
        计算STA/LTA (短时平均/长时平均)

        参数:
            data: SeismicData对象
            sta_len: 短时窗长度 (秒)
            lta_len: 长时窗长度 (秒)

        返回:
            STA/LTA比值数组
        """
        if not isinstance(data, SeismicData):
            raise ValueError("需要SeismicData对象")

        fs = data.sample_rate
        nsta = max(1, int(sta_len * fs))
        nlta = max(1, int(lta_len * fs))

        d = np.abs(data.data)

        sta = np.zeros_like(d)
        lta = np.zeros_like(d)

        for i in range(nsta, len(d)):
            sta[i] = np.mean(d[i - nsta:i])

        for i in range(nlta, len(d)):
            lta[i] = np.mean(d[i - nlta:i])

        stalta = np.zeros_like(d)
        mask = lta > 0
        stalta[mask] = sta[mask] / lta[mask]

        return stalta

    def detect_arrivals(self, data, sta_len=1.0, lta_len=10.0,
                        p_threshold=3.0, s_threshold=2.0,
                        min_gap=1.0):
        """
        震相自动识别 (P波和S波到时检测)

        基于STA/LTA算法的自动震相识别

        参数:
            data: SeismicData对象
            sta_len: 短时窗长度 (秒)
            lta_len: 长时窗长度 (秒)
            p_threshold: P波检测阈值
            s_threshold: S波检测阈值
            min_gap: P、S波最小间隔 (秒)

        返回:
            字典，包含 'p_arrival' 和 's_arrival' (秒)
        """
        if not isinstance(data, SeismicData):
            raise ValueError("需要SeismicData对象")

        stalta = self.compute_stalta(data, sta_len, lta_len)
        fs = data.sample_rate

        p_arrival = None
        s_arrival = None

        above_p = stalta > p_threshold
        p_indices = np.where(above_p)[0]

        if len(p_indices) > 0:
            p_idx = p_indices[0]
            p_arrival = p_idx / fs

            min_s_idx = p_idx + int(min_gap * fs)
            if min_s_idx < len(stalta):
                after_p = stalta[min_s_idx:]
                above_s = after_p > s_threshold
                s_indices = np.where(above_s)[0]
                if len(s_indices) > 0:
                    s_idx = min_s_idx + s_indices[0]
                    s_arrival = s_idx / fs

        if p_arrival is None:
            max_idx = np.argmax(stalta)
            if stalta[max_idx] > 1.5:
                p_arrival = max_idx / fs

        return {
            'p_arrival': p_arrival,
            's_arrival': s_arrival,
            'stalta': stalta,
            'p_threshold': p_threshold,
            's_threshold': s_threshold
        }

    def aic_picker(self, data, window_start=0, window_end=None):
        """
        AIC (Akaike Information Criterion) 震相拾取

        更精确的到时拾取方法

        参数:
            data: SeismicData对象
            window_start: 搜索窗口起始 (秒)
            window_end: 搜索窗口结束 (秒)

        返回:
            到时 (秒)
        """
        if not isinstance(data, SeismicData):
            raise ValueError("需要SeismicData对象")

        fs = data.sample_rate
        start_idx = int(window_start * fs)
        if window_end is None:
            end_idx = data.npts
        else:
            end_idx = int(window_end * fs)

        d = data.data[start_idx:end_idx]
        n = len(d)

        aic = np.zeros(n)

        for k in range(1, n - 1):
            var1 = np.var(d[:k])
            var2 = np.var(d[k:])

            if var1 <= 0:
                var1 = 1e-10
            if var2 <= 0:
                var2 = 1e-10

            aic[k] = k * np.log(var1) + (n - k) * np.log(var2)

        aic[0] = aic[1]
        aic[-1] = aic[-2]

        min_idx = np.argmin(aic)
        arrival = (start_idx + min_idx) / fs

        return arrival, aic

    def compute_rsam(self, data, window=60.0):
        """
        计算RSAM (Real-time Seismic Amplitude Measurement)

        参数:
            data: SeismicData对象
            window: 计算窗口 (秒)

        返回:
            (times, rsam_values) 元组
        """
        if not isinstance(data, SeismicData):
            raise ValueError("需要SeismicData对象")

        fs = data.sample_rate
        n_win = int(window * fs)
        n = data.npts

        n_windows = n // n_win
        times = np.zeros(n_windows)
        rsam = np.zeros(n_windows)

        for i in range(n_windows):
            start = i * n_win
            end = start + n_win
            times[i] = start / fs
            rsam[i] = np.mean(np.abs(data.data[start:end]))

        return times, rsam

    def remove_spikes(self, data, threshold=5.0):
        """
        去除尖峰/异常值

        参数:
            data: SeismicData对象
            threshold: 阈值 (倍数标准差)

        返回:
            处理后的数据
        """
        if isinstance(data, SeismicData):
            d = data.data.copy()
            mean = np.mean(d)
            std = np.std(d)

            spike_mask = np.abs(d - mean) > threshold * std
            d[spike_mask] = np.nan

            valid = ~np.isnan(d)
            x = np.arange(len(d))
            d_interp = np.interp(x, x[valid], d[valid])

            result = self._copy_data(data)
            result.data = d_interp
            self.processing_steps.append(f"despike({threshold}σ)")
            return result
        return data

    def smooth(self, data, window_len=5, window_type='hanning'):
        """
        波形平滑

        参数:
            data: SeismicData或numpy数组
            window_len: 窗口长度 (采样点)
            window_type: 窗类型

        返回:
            平滑后的数据
        """
        if isinstance(data, SeismicData):
            d = data.data.copy()
            smoothed = self._smooth_array(d, window_len, window_type)
            result = self._copy_data(data)
            result.data = smoothed
            self.processing_steps.append(f"smooth({window_len})")
            return result
        else:
            return self._smooth_array(data, window_len, window_type)

    def _smooth_array(self, x, window_len, window_type):
        """内部平滑函数"""
        if x.ndim != 1:
            raise ValueError("只支持1维数组")
        if x.size < window_len:
            raise ValueError("数组长度必须大于窗口长度")
        if window_len < 3:
            return x

        if window_type == 'flat':
            w = np.ones(window_len, 'd')
        elif window_type == 'hanning':
            w = np.hanning(window_len)
        elif window_type == 'hamming':
            w = np.hamming(window_len)
        elif window_type == 'blackman':
            w = np.blackman(window_len)
        else:
            raise ValueError(f"不支持的窗类型: {window_type}")

        s = np.r_[2 * x[0] - x[window_len:1:-1],
                  x,
                  2 * x[-1] - x[-1:-window_len:-1]]

        y = np.convolve(w / w.sum(), s, mode='same')
        return y[window_len - 1:-window_len + 1]

    def _copy_data(self, sd):
        """复制SeismicData对象"""
        new_sd = SeismicData()
        new_sd.station_name = sd.station_name
        new_sd.network = sd.network
        new_sd.channel = sd.channel
        new_sd.sample_rate = sd.sample_rate
        new_sd.npts = sd.npts
        new_sd.start_time = sd.start_time
        new_sd.end_time = sd.end_time
        new_sd.data = sd.data.copy()
        new_sd.unit = sd.unit
        new_sd.latitude = sd.latitude
        new_sd.longitude = sd.longitude
        new_sd.elevation = sd.elevation
        new_sd.file_path = sd.file_path
        new_sd.format = sd.format
        return new_sd

    def process_pipeline(self, data, steps):
        """
        处理流水线，按顺序执行多个处理步骤

        参数:
            data: SeismicData对象
            steps: 处理步骤列表，每项为 (方法名,参数字典)

        返回:
            处理后的数据
        """
        current = data
        self.processing_steps = []

        for step_name, params in steps:
            method = getattr(self, step_name, None)
            if method is not None:
                current = method(current, **params)
            else:
                print(f"警告: 未知的处理步骤 {step_name}")

        return current


class PhasePicker:
    """震相拾取器"""

    def __init__(self):
        self.methods = ['stalta', 'aic']

    def pick_p_wave(self, data, method='stalta', **kwargs):
        """
        拾取P波到时

        参数:
            data: SeismicData对象
            method: 方法名
            **kwargs: 其他参数

        返回:
            P波到时 (秒)
        """
        processor = WaveformProcessor()

        if method == 'stalta':
            result = processor.detect_arrivals(data, **kwargs)
            return result['p_arrival']
        elif method == 'aic':
            arrival, _ = processor.aic_picker(data, **kwargs)
            return arrival
        else:
            raise ValueError(f"不支持的拾取方法: {method}")

    def pick_s_wave(self, data, p_arrival=None, method='stalta', **kwargs):
        """
        拾取S波到时

        参数:
            data: SeismicData对象
            p_arrival: P波到时 (秒)
            method: 方法名
            **kwargs: 其他参数

        返回:
            S波到时 (秒)
        """
        processor = WaveformProcessor()

        if method == 'stalta':
            result = processor.detect_arrivals(data, **kwargs)
            return result['s_arrival']
        elif method == 'aic':
            if p_arrival is not None:
                arrival, _ = processor.aic_picker(data,
                                                   window_start=p_arrival + 0.5,
                                                   **kwargs)
                return arrival
            else:
                arrival, _ = processor.aic_picker(data, **kwargs)
                return arrival
        else:
            raise ValueError(f"不支持的拾取方法: {method}")

    def pick_station(self, data):
        """
        对单台数据进行完整的震相拾取

        参数:
            data: SeismicData对象

        返回:
            包含P波、S波到时的字典
        """
        processor = WaveformProcessor()
        result = processor.detect_arrivals(data)

        p_arrival = result['p_arrival']

        if p_arrival is not None:
            try:
                p_refined, _ = processor.aic_picker(
                    data,
                    window_start=max(0, p_arrival - 2),
                    window_end=p_arrival + 2
                )
                p_arrival = p_refined
            except Exception:
                pass

        s_arrival = result['s_arrival']

        if s_arrival is not None and p_arrival is not None:
            try:
                s_refined, _ = processor.aic_picker(
                    data,
                    window_start=max(p_arrival + 0.5, s_arrival - 3),
                    window_end=s_arrival + 3
                )
                s_arrival = s_refined
            except Exception:
                pass

        return {
            'station': data.station_name,
            'p_arrival': p_arrival,
            's_arrival': s_arrival,
            'data': data
        }

    def pick_batch(self, data_list):
        """
        批量震相拾取

        参数:
            data_list: SeismicData对象列表

        返回:
            拾取结果列表
        """
        results = []
        for data in data_list:
            try:
                result = self.pick_station(data)
                results.append(result)
            except Exception as e:
                print(f"台站 {data.station_name} 拾取失败: {e}")
                results.append({
                    'station': data.station_name,
                    'p_arrival': None,
                    's_arrival': None,
                    'data': data
                })
        return results
