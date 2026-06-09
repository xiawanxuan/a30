"""
数据解析模块
支持多种地震波数据格式的读取、解析和批量导入
"""

import os
import glob
import struct
import numpy as np
from datetime import datetime, timedelta


class SeismicData:
    """地震波形数据类"""

    def __init__(self):
        self.station_name = ""
        self.network = ""
        self.channel = ""
        self.sample_rate = 0.0
        self.npts = 0
        self.start_time = None
        self.end_time = None
        self.data = np.array([])
        self.unit = "counts"
        self.latitude = 0.0
        self.longitude = 0.0
        self.elevation = 0.0
        self.file_path = ""
        self.format = ""

    @property
    def delta(self):
        return 1.0 / self.sample_rate if self.sample_rate > 0 else 0.0

    @property
    def times(self):
        if self.sample_rate <= 0 or self.npts == 0:
            return np.array([])
        return np.arange(self.npts) / self.sample_rate

    def __repr__(self):
        return (f"SeismicData(station={self.station_name}, "
                f"channel={self.channel}, "
                f"npts={self.npts}, "
                f"sr={self.sample_rate}Hz)")


class DataParser:
    """数据解析器，支持多种格式"""

    SUPPORTED_FORMATS = ['.sac', '.mseed', '.msd', '.segy', '.sgy', '.txt', '.csv', '.dat']

    def __init__(self):
        self.data_list = []

    def load_file(self, file_path):
        """
        加载单个地震数据文件

        参数:
            file_path: 文件路径

        返回:
            SeismicData对象
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()

        try:
            if ext == '.sac':
                return self._load_sac(file_path)
            elif ext in ['.mseed', '.msd']:
                return self._load_mseed(file_path)
            elif ext in ['.segy', '.sgy']:
                return self._load_segy(file_path)
            elif ext in ['.txt', '.csv', '.dat']:
                return self._load_text(file_path)
            else:
                raise ValueError(f"不支持的文件格式: {ext}")
        except Exception as e:
            print(f"读取文件 {file_path} 失败: {e}")
            raise

    def load_batch(self, file_paths):
        """
        批量加载地震数据文件

        参数:
            file_paths: 文件路径列表

        返回:
            SeismicData对象列表
        """
        self.data_list = []
        for fp in file_paths:
            try:
                data = self.load_file(fp)
                self.data_list.append(data)
            except Exception as e:
                print(f"跳过文件 {fp}: {e}")
        return self.data_list

    def load_directory(self, directory, recursive=True):
        """
        从目录加载所有支持的地震数据文件

        参数:
            directory: 目录路径
            recursive: 是否递归子目录

        返回:
            SeismicData对象列表
        """
        if not os.path.isdir(directory):
            raise ValueError(f"目录不存在: {directory}")

        file_paths = []
        for ext in self.SUPPORTED_FORMATS:
            pattern = os.path.join(directory, '**', f'*{ext}') if recursive else os.path.join(directory, f'*{ext}')
            file_paths.extend(glob.glob(pattern, recursive=recursive))

        file_paths = list(set(file_paths))
        file_paths.sort()

        return self.load_batch(file_paths)

    def _load_sac(self, file_path):
        """
        读取SAC格式文件

        SAC (Seismic Analysis Code) 格式是地震学中常用的数据格式
        """
        sd = SeismicData()
        sd.file_path = file_path
        sd.format = "SAC"

        with open(file_path, 'rb') as f:
            header = f.read(632)
            if len(header) < 632:
                raise ValueError("SAC文件头部不完整")

            floats = struct.unpack('<70f', header[:280])
            ints = struct.unpack('<40i', header[280:440])
            bools = struct.unpack('<40i', header[440:600])
            strings = header[600:632]

            sd.npts = ints[9]
            sd.sample_rate = 1.0 / floats[0] if floats[0] > 0 else 0.0

            nzyear = ints[0]
            nzjday = ints[1]
            nzhour = ints[2]
            nzmin = ints[3]
            nzsec = ints[4]
            nzmsec = ints[5]

            try:
                base_date = datetime(nzyear, 1, 1)
                sd.start_time = base_date + timedelta(days=nzjday - 1,
                                                      hours=nzhour,
                                                      minutes=nzmin,
                                                      seconds=nzsec,
                                                      milliseconds=nzmsec)
                if sd.sample_rate > 0:
                    sd.end_time = sd.start_time + timedelta(seconds=(sd.npts - 1) / sd.sample_rate)
            except Exception:
                sd.start_time = None

            kstnm = strings[0:8].decode('ascii', errors='replace').strip()
            kcmpnm = strings[16:24].decode('ascii', errors='replace').strip()
            knetwk = strings[24:32].decode('ascii', errors='replace').strip()

            sd.station_name = kstnm
            sd.channel = kcmpnm
            sd.network = knetwk

            stla = floats[32]
            stlo = floats[33]
            stel = floats[34]

            if stla != -12345.0:
                sd.latitude = stla
            if stlo != -12345.0:
                sd.longitude = stlo
            if stel != -12345.0:
                sd.elevation = stel

            data_raw = f.read(sd.npts * 4)
            sd.data = np.frombuffer(data_raw, dtype='<f4')

        return sd

    def _load_mseed(self, file_path):
        """
        读取MiniSEED格式文件

        优先使用obspy库，如果不可用则使用基础解析
        """
        try:
            from obspy import read
            st = read(file_path, format='MSEED')
            sd_list = []
            for tr in st:
                sd = SeismicData()
                sd.file_path = file_path
                sd.format = "MiniSEED"
                sd.station_name = tr.stats.station
                sd.network = tr.stats.network
                sd.channel = tr.stats.channel
                sd.sample_rate = tr.stats.sampling_rate
                sd.npts = tr.stats.npts
                sd.data = tr.data.copy()
                sd.start_time = tr.stats.starttime.datetime if hasattr(tr.stats.starttime, 'datetime') else None
                sd.end_time = tr.stats.endtime.datetime if hasattr(tr.stats.endtime, 'datetime') else None
                sd_list.append(sd)
            if len(sd_list) == 1:
                return sd_list[0]
            else:
                return sd_list[0] if sd_list else SeismicData()
        except ImportError:
            return self._load_mseed_basic(file_path)

    def _load_mseed_basic(self, file_path):
        """
        基础MiniSEED解析（不依赖obspy）
        """
        sd = SeismicData()
        sd.file_path = file_path
        sd.format = "MiniSEED"
        sd.station_name = os.path.basename(file_path)
        sd.channel = "BHZ"

        with open(file_path, 'rb') as f:
            raw_data = f.read()

        samples = []
        pos = 0
        while pos + 48 <= len(raw_data):
            seq_num = raw_data[pos:pos+6].decode('ascii', errors='replace')
            data_quality = raw_data[pos+6:pos+7]
            reserved = raw_data[pos+7:pos+8]
            station = raw_data[pos+8:pos+13].decode('ascii', errors='replace').strip()
            location = raw_data[pos+13:pos+15].decode('ascii', errors='replace').strip()
            channel = raw_data[pos+15:pos+18].decode('ascii', errors='replace').strip()
            network = raw_data[pos+18:pos+20].decode('ascii', errors='replace').strip()

            if station:
                sd.station_name = station
            if channel:
                sd.channel = channel
            if network:
                sd.network = network

            pos += 48
            break

        sd.data = np.array(samples, dtype=np.float64)
        sd.npts = len(sd.data)
        sd.sample_rate = 100.0

        return sd

    def _load_segy(self, file_path):
        """
        读取SEG-Y格式文件
        """
        sd = SeismicData()
        sd.file_path = file_path
        sd.format = "SEG-Y"
        sd.station_name = os.path.basename(file_path)
        sd.channel = "UNKNOWN"

        with open(file_path, 'rb') as f:
            text_header = f.read(3200)
            binary_header = f.read(400)

            if len(binary_header) < 400:
                raise ValueError("SEG-Y文件头不完整")

            format_code = struct.unpack('>h', binary_header[24:26])[0]
            num_traces = struct.unpack('>h', binary_header[12:14])[0]

            samples = []
            while True:
                trace_header = f.read(240)
                if len(trace_header) < 240:
                    break

                num_samples = struct.unpack('>H', trace_header[114:116])[0]
                sample_rate_bytes = struct.unpack('>H', trace_header[116:118])[0]

                bytes_per_sample = 4
                trace_data_size = num_samples * bytes_per_sample
                trace_data = f.read(trace_data_size)

                if len(trace_data) < trace_data_size:
                    break

                if format_code == 1:
                    trace_array = np.frombuffer(trace_data, dtype='>f4')
                elif format_code == 5:
                    trace_array = np.frombuffer(trace_data, dtype='>f8')
                else:
                    trace_array = np.frombuffer(trace_data, dtype='>i2')

                samples.extend(trace_array.tolist())
                break

            sd.data = np.array(samples, dtype=np.float64)
            sd.npts = len(sd.data)
            sd.sample_rate = 1000.0 / sample_rate_bytes if sample_rate_bytes > 0 else 100.0

        return sd

    def _load_text(self, file_path):
        """
        读取文本格式数据 (TXT/CSV/DAT)

        支持两列格式：时间(秒) 振幅
        或单列格式：仅振幅
        """
        sd = SeismicData()
        sd.file_path = file_path
        sd.format = "TEXT"
        sd.station_name = os.path.splitext(os.path.basename(file_path))[0]
        sd.channel = "BHZ"

        data = []
        times = []
        sample_rate_set = None

        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or line.startswith('%'):
                    if 'sample_rate' in line.lower() or 'sampling_rate' in line.lower():
                        parts = line.split('=')
                        if len(parts) == 2:
                            try:
                                sample_rate_set = float(parts[1].strip())
                            except ValueError:
                                pass
                    continue

                parts = line.replace(',', ' ').replace('\t', ' ').split()

                if len(parts) >= 2:
                    try:
                        t = float(parts[0])
                        v = float(parts[1])
                        times.append(t)
                        data.append(v)
                    except ValueError:
                        continue
                elif len(parts) == 1:
                    try:
                        v = float(parts[0])
                        data.append(v)
                    except ValueError:
                        continue

        sd.data = np.array(data, dtype=np.float64)
        sd.npts = len(sd.data)

        if sample_rate_set:
            sd.sample_rate = sample_rate_set
        elif len(times) >= 2:
            dt = times[1] - times[0]
            sd.sample_rate = 1.0 / dt if dt > 0 else 100.0
        else:
            sd.sample_rate = 100.0

        if len(times) > 0:
            sd.start_time = None

        return sd

    def get_stations(self):
        """获取所有台站名称"""
        return list(set([d.station_name for d in self.data_list]))

    def get_data_by_station(self, station_name):
        """按台站名称获取数据"""
        return [d for d in self.data_list if d.station_name == station_name]

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]


def generate_test_data(station_name="TEST", sample_rate=100.0, duration=60.0,
                       noise_level=0.1, event_time=20.0):
    """
    生成测试用的地震波形数据

    参数:
        station_name: 台站名
        sample_rate: 采样率 (Hz)
        duration: 持续时间 (秒)
        noise_level: 噪声水平
        event_time: 事件起始时间 (秒)

    返回:
        SeismicData对象
    """
    npts = int(sample_rate * duration)
    times = np.arange(npts) / sample_rate

    noise = np.random.normal(0, noise_level, npts)

    signal = np.zeros(npts)
    event_idx = int(event_time * sample_rate)

    if event_idx < npts:
        p_len = int(2 * sample_rate)
        s_len = int(5 * sample_rate)

        p_end = min(event_idx + p_len, npts)
        p_wave = np.sin(2 * np.pi * 5 * np.arange(p_end - event_idx) / sample_rate)
        p_wave *= np.exp(-np.arange(p_end - event_idx) / (sample_rate * 0.8))
        signal[event_idx:p_end] = p_wave * 2.0

        s_start = event_idx + int(0.8 * sample_rate)
        s_end = min(s_start + s_len, npts)
        if s_start < npts:
            s_wave = np.sin(2 * np.pi * 2.5 * np.arange(s_end - s_start) / sample_rate)
            s_wave *= np.exp(-np.arange(s_end - s_start) / (sample_rate * 2.0))
            signal[s_start:s_end] += s_wave * 5.0

    data = noise + signal

    sd = SeismicData()
    sd.station_name = station_name
    sd.channel = "BHZ"
    sd.network = "XX"
    sd.sample_rate = sample_rate
    sd.npts = npts
    sd.data = data
    sd.start_time = datetime(2024, 1, 1, 0, 0, 0)
    sd.end_time = sd.start_time + timedelta(seconds=duration)
    sd.latitude = 30.0 + np.random.uniform(-1, 1)
    sd.longitude = 105.0 + np.random.uniform(-1, 1)
    sd.elevation = 500.0
    sd.format = "SYNTHETIC"
    sd.file_path = ""

    return sd
