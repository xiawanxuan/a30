"""
可视化渲染模块
基于matplotlib的地震数据可视化
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.dates import date2num, DateFormatter
import matplotlib.patches as mpatches
from datetime import datetime, timedelta

from .data_parser import SeismicData
from .waveform_processor import WaveformProcessor


class WaveformVisualizer:
    """波形可视化器"""

    def __init__(self):
        self.fig = None
        self.ax = None
        self.canvas = None
        self.default_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
                               '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']

    def create_figure(self, width=12, height=6, dpi=100):
        """
        创建Figure对象

        参数:
            width: 宽度 (英寸)
            height: 高度 (英寸)
            dpi: 分辨率

        返回:
            Figure对象
        """
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        return self.fig

    def embed_in_tk(self, parent, fig=None):
        """
        将图表嵌入Tkinter窗口

        参数:
            parent: Tkinter父容器
            fig: Figure对象

        返回:
            FigureCanvasTkAgg对象
        """
        if fig is not None:
            self.fig = fig
        if self.fig is None:
            self.create_figure()

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.draw()
        return self.canvas

    def plot_waveform(self, data, ax=None, title=None, xlabel='时间 (s)',
                      ylabel='振幅', color='#1f77b4', show_grid=True):
        """
        绘制单道波形

        参数:
            data: SeismicData对象或(data数组, sample_rate)
            ax: matplotlib轴对象
            title: 标题
            xlabel: x轴标签
            ylabel: y轴标签
            color: 线条颜色
            show_grid: 是否显示网格

        返回:
            轴对象
        """
        if ax is None:
            if self.fig is None:
                self.create_figure()
            ax = self.fig.add_subplot(111)

        if isinstance(data, SeismicData):
            times = data.times
            ydata = data.data
            if title is None:
                title = f"{data.station_name} - {data.channel}"
        else:
            ydata, sr = data
            times = np.arange(len(ydata)) / sr

        ax.plot(times, ydata, color=color, linewidth=0.8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title)
        if show_grid:
            ax.grid(True, alpha=0.3)

        return ax

    def plot_waveforms(self, data_list, ax=None, fig=None, title=None,
                       xlabel='时间 (s)', normalize=True, spacing=1.0,
                       show_station_names=True):
        """
        绘制多道波形（对比显示）

        参数:
            data_list: SeismicData对象列表
            ax: 轴对象
            fig: Figure对象
            title: 标题
            xlabel: x轴标签
            normalize: 是否归一化
            spacing: 道间距
            show_station_names: 是否显示台站名

        返回:
            轴对象
        """
        if fig is None and ax is None:
            n = len(data_list)
            height = max(4, n * 1.5)
            self.create_figure(width=12, height=height)
            ax = self.fig.add_subplot(111)
        elif ax is None:
            self.fig = fig
            ax = self.fig.add_subplot(111)

        processor = WaveformProcessor()

        for i, data in enumerate(data_list):
            ydata = data.data.copy()
            if normalize:
                ydata = processor.normalize(ydata, method='max')

            times = data.times
            y_offset = i * spacing

            ax.plot(times, ydata + y_offset, color=self.default_colors[i % len(self.default_colors)],
                    linewidth=0.8)

            if show_station_names:
                ax.text(times[-1] * 1.01, y_offset, data.station_name,
                        va='center', fontsize=9)

        ax.set_yticks([i * spacing for i in range(len(data_list))])
        ax.set_yticklabels([d.station_name for d in data_list])
        ax.set_xlabel(xlabel)
        if title:
            ax.set_title(title)
        ax.grid(True, alpha=0.3, axis='x')

        return ax

    def plot_spectrum(self, data, ax=None, title=None, xlabel='频率 (Hz)',
                      ylabel='振幅谱', color='#2ca02c', log_scale=False):
        """
        绘制频谱

        参数:
            data: SeismicData对象或频谱数据
            ax: 轴对象
            title: 标题
            xlabel: x轴标签
            ylabel: y轴标签
            color: 颜色
            log_scale: 是否对数坐标

        返回:
            轴对象
        """
        if ax is None:
            if self.fig is None:
                self.create_figure()
            ax = self.fig.add_subplot(111)

        if isinstance(data, SeismicData):
            processor = WaveformProcessor()
            freqs, spectrum = processor.compute_spectrum(data)
        elif isinstance(data, tuple) and len(data) == 2:
            freqs, spectrum = data
        else:
            raise ValueError("不支持的数据类型")

        if log_scale:
            ax.loglog(freqs, spectrum, color=color, linewidth=0.8)
        else:
            ax.plot(freqs, spectrum, color=color, linewidth=0.8)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title)
        ax.grid(True, alpha=0.3)

        return ax

    def plot_stalta(self, data, result, ax=None, title=None):
        """
        绘制STA/LTA和震相拾取结果

        参数:
            data: SeismicData对象
            result: detect_arrivals的返回结果
            ax: 轴对象
            title: 标题

        返回:
            轴对象列表
        """
        if ax is None:
            if self.fig is None:
                self.create_figure(height=8)
            ax1 = self.fig.add_subplot(211)
            ax2 = self.fig.add_subplot(212, sharex=ax1)
        else:
            ax1, ax2 = ax

        times = data.times

        ax1.plot(times, data.data, color='#1f77b4', linewidth=0.8)
        ax1.set_ylabel('振幅')
        ax1.grid(True, alpha=0.3)

        if result['p_arrival'] is not None:
            ax1.axvline(x=result['p_arrival'], color='red', linestyle='--',
                       linewidth=1.5, label='P波到时')
        if result['s_arrival'] is not None:
            ax1.axvline(x=result['s_arrival'], color='orange', linestyle='--',
                       linewidth=1.5, label='S波到时')

        ax1.legend(loc='upper right')

        ax2.plot(times, result['stalta'], color='#2ca02c', linewidth=0.8)
        ax2.axhline(y=result['p_threshold'], color='red', linestyle=':',
                   linewidth=1, label='P波阈值')
        ax2.axhline(y=result['s_threshold'], color='orange', linestyle=':',
                   linewidth=1, label='S波阈值')
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('STA/LTA')
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='upper right')

        if title:
            ax1.set_title(title)

        return [ax1, ax2]

    def plot_waveform_with_phases(self, data, p_arrival=None, s_arrival=None,
                                  ax=None, title=None, show_legend=True):
        """
        绘制带有震相标记的波形

        参数:
            data: SeismicData对象
            p_arrival: P波到时
            s_arrival: S波到时
            ax: 轴对象
            title: 标题
            show_legend: 是否显示图例

        返回:
            轴对象
        """
        if ax is None:
            if self.fig is None:
                self.create_figure()
            ax = self.fig.add_subplot(111)

        times = data.times
        ax.plot(times, data.data, color='#1f77b4', linewidth=0.8, label='波形')

        if p_arrival is not None:
            ax.axvline(x=p_arrival, color='red', linestyle='-', linewidth=2,
                      label=f'P波 ({p_arrival:.2f}s)')
            ax.plot([p_arrival, p_arrival],
                   [np.min(data.data), np.max(data.data)],
                   'r-', linewidth=2)

        if s_arrival is not None:
            ax.axvline(x=s_arrival, color='orange', linestyle='-', linewidth=2,
                      label=f'S波 ({s_arrival:.2f}s)')

        ax.set_xlabel('时间 (s)')
        ax.set_ylabel('振幅')
        if title:
            ax.set_title(title)
        ax.grid(True, alpha=0.3)
        if show_legend:
            ax.legend(loc='upper right')

        return ax

    def plot_spectrogram(self, data, ax=None, title=None, nperseg=256,
                        noverlap=None, cmap='jet'):
        """
        绘制时频图（谱图）

        参数:
            data: SeismicData对象
            ax: 轴对象
            title: 标题
            nperseg: 每段长度
            noverlap: 重叠长度
            cmap: 颜色映射

        返回:
            轴对象
        """
        from scipy.signal import spectrogram

        if ax is None:
            if self.fig is None:
                self.create_figure()
            ax = self.fig.add_subplot(111)

        if isinstance(data, SeismicData):
            fs = data.sample_rate
            x = data.data
        else:
            fs = 1.0
            x = data

        if noverlap is None:
            noverlap = nperseg // 2

        f, t, Sxx = spectrogram(x, fs=fs, nperseg=nperseg, noverlap=noverlap)

        im = ax.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-10), cmap=cmap)
        ax.set_ylabel('频率 (Hz)')
        ax.set_xlabel('时间 (s)')
        if title:
            ax.set_title(title)

        return ax, im

    def plot_rsam(self, data, ax=None, title=None, window=60.0):
        """
        绘制RSAM图

        参数:
            data: SeismicData对象
            ax: 轴对象
            title: 标题
            window: 窗口长度 (秒)

        返回:
            轴对象
        """
        processor = WaveformProcessor()
        times, rsam = processor.compute_rsam(data, window)

        if ax is None:
            if self.fig is None:
                self.create_figure()
            ax = self.fig.add_subplot(111)

        ax.plot(times, rsam, color='#d62728', linewidth=0.8)
        ax.set_xlabel('时间 (s)')
        ax.set_ylabel('RSAM')
        if title:
            ax.set_title(title)
        ax.grid(True, alpha=0.3)

        return ax

    def save_figure(self, filename, dpi=300):
        """
        保存图片

        参数:
            filename: 文件名
            dpi: 分辨率
        """
        if self.fig is not None:
            self.fig.savefig(filename, dpi=dpi, bbox_inches='tight')

    def clear(self):
        """清除图表"""
        if self.fig is not None:
            self.fig.clear()
        self.ax = None


class MapVisualizer:
    """地图/台站分布可视化"""

    def __init__(self):
        self.fig = None
        self.ax = None

    def create_figure(self, width=8, height=8, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        return self.fig

    def plot_stations_map(self, stations, epicenter=None, ax=None,
                          title='台站分布图', show_labels=True):
        """
        绘制台站分布图

        参数:
            stations: 台站字典 {name: (lat, lon)}
            epicenter: 震中位置 (lat, lon)
            ax: 轴对象
            title: 标题
            show_labels: 是否显示标签

        返回:
            轴对象
        """
        if ax is None:
            if self.fig is None:
                self.create_figure()
            ax = self.fig.add_subplot(111)

        lats = []
        lons = []
        names = []

        for name, loc in stations.items():
            if isinstance(loc, tuple):
                lat, lon = loc[0], loc[1]
            else:
                lat = loc.get('latitude', 0)
                lon = loc.get('longitude', 0)
            lats.append(lat)
            lons.append(lon)
            names.append(name)

        ax.scatter(lons, lats, c='blue', s=50, marker='^', zorder=5,
                  label='台站')

        if show_labels:
            for i, name in enumerate(names):
                ax.annotate(name, (lons[i], lats[i]),
                           textcoords="offset points", xytext=(5, 5),
                           fontsize=8)

        if epicenter is not None:
            ax.scatter(epicenter[1], epicenter[0], c='red', s=100, marker='*',
                      zorder=10, label='震中', edgecolors='black', linewidths=0.5)

            for i, name in enumerate(names):
                ax.plot([epicenter[1], lons[i]], [epicenter[0], lats[i]],
                       'k--', alpha=0.3, linewidth=0.5)

        ax.set_xlabel('经度')
        ax.set_ylabel('纬度')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='datalim')

        return ax

    def plot_location_result(self, locator, location_result, ax=None,
                            title='定位结果', show_uncertainty=False):
        """
        绘制定位结果

        参数:
            locator: 定位器对象
            location_result: 定位结果
            ax: 轴对象
            title: 标题
            show_uncertainty: 是否显示不确定性

        返回:
            轴对象
        """
        stations = {}
        for name, info in locator.stations.items():
            stations[name] = (info['latitude'], info['longitude'])

        ax = self.plot_stations_map(stations,
                                    epicenter=(location_result.latitude,
                                              location_result.longitude),
                                    ax=ax, title=title)

        if show_uncertainty and location_result.error_x > 0:
            from matplotlib.patches import Ellipse
            ellipse = Ellipse(
                xy=(location_result.longitude, location_result.latitude),
                width=location_result.error_x / 111.0 * np.cos(np.radians(location_result.latitude)),
                height=location_result.error_y / 111.0,
                edgecolor='red',
                facecolor='none',
                linestyle='--',
                linewidth=1
            )
            ax.add_patch(ellipse)

        return ax

    def plot_depth_section(self, locator, location_result, ax=None,
                          title='深度剖面'):
        """
        绘制深度剖面图

        参数:
            locator: 定位器
            location_result: 定位结果
            ax: 轴对象
            title: 标题

        返回:
            轴对象
        """
        if ax is None:
            if self.fig is None:
                self.create_figure(width=10, height=5)
            ax = self.fig.add_subplot(111)

        vp = locator.velocity_model.vp
        vs = locator.velocity_model.vs

        for name, info in locator.stations.items():
            dist = locator.velocity_model.haversine_distance(
                location_result.latitude, location_result.longitude,
                info['latitude'], info['longitude']
            )
            depth = info.get('elevation', 0)
            ax.scatter(dist, -depth, c='blue', s=40, marker='^', zorder=5)
            ax.annotate(name, (dist, -depth),
                       textcoords="offset points", xytext=(5, 5), fontsize=8)

        ax.scatter(0, location_result.depth, c='red', s=100, marker='*',
                  zorder=10, label='震源')

        ax.set_xlabel('震中距 (km)')
        ax.set_ylabel('深度 (km)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linewidth=0.5)

        return ax

    def plot_travel_time_curve(self, distance_range=(0, 200), depth=10.0,
                              vp=6.0, vs=3.5, ax=None, title='走时曲线'):
        """
        绘制走时曲线

        参数:
            distance_range: 距离范围 (km)
            depth: 震源深度 (km)
            vp: P波速度
            vs: S波速度
            ax: 轴对象
            title: 标题

        返回:
            轴对象
        """
        if ax is None:
            if self.fig is None:
                self.create_figure()
            ax = self.fig.add_subplot(111)

        dists = np.linspace(distance_range[0], distance_range[1], 100)
        tp = np.sqrt(dists ** 2 + depth ** 2) / vp
        ts = np.sqrt(dists ** 2 + depth ** 2) / vs

        ax.plot(dists, tp, 'b-', label='P波', linewidth=1.5)
        ax.plot(dists, ts, 'r-', label='S波', linewidth=1.5)
        ax.plot(dists, ts - tp, 'g--', label='S-P', linewidth=1.5)

        ax.set_xlabel('距离 (km)')
        ax.set_ylabel('走时 (s)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

        return ax

    def save_figure(self, filename, dpi=300):
        if self.fig is not None:
            self.fig.savefig(filename, dpi=dpi, bbox_inches='tight')


class ResultExporter:
    """分析结果导出器"""

    @staticmethod
    def export_waveform_csv(data, filename):
        """
        导出波形数据为CSV

        参数:
            data: SeismicData对象
            filename: 文件名
        """
        import csv

        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Time_s', 'Amplitude'])

            times = data.times
            for i in range(data.npts):
                writer.writerow([times[i], data.data[i]])

    @staticmethod
    def export_location_result(location_result, filename, format='txt'):
        """
        导出定位结果

        参数:
            location_result: LocationResult对象
            filename: 文件名
            format: 格式 ('txt', 'csv', 'json')
        """
        if format == 'txt':
            ResultExporter._export_location_txt(location_result, filename)
        elif format == 'csv':
            ResultExporter._export_location_csv(location_result, filename)
        elif format == 'json':
            ResultExporter._export_location_json(location_result, filename)

    @staticmethod
    def _export_location_txt(result, filename):
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("=" * 50 + "\n")
            f.write("地震定位结果\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"定位方法: {result.method}\n")
            f.write(f"收敛状态: {'成功' if result.converged else '失败'}\n\n")
            f.write(f"震中纬度: {result.latitude:.4f} °\n")
            f.write(f"震中经度: {result.longitude:.4f} °\n")
            f.write(f"震源深度: {result.depth:.2f} km\n")
            f.write(f"发震时刻: {result.origin_time:.3f} s\n")
            f.write(f"震级: {result.magnitude:.2f}\n\n")
            f.write(f"使用台站数: {result.nsta}\n")
            f.write(f"RMS残差: {result.rms:.3f} s\n\n")

            if result.error_x > 0 or result.error_y > 0:
                f.write("定位误差:\n")
                f.write(f"  X方向误差: {result.error_x:.2f} km\n")
                f.write(f"  Y方向误差: {result.error_y:.2f} km\n")
                f.write(f"  Z方向误差: {result.error_z:.2f} km\n\n")

            f.write("到时残差:\n")
            for key, res in result.residuals.items():
                f.write(f"  {key}: {res:.3f} s\n")

    @staticmethod
    def _export_location_csv(result, filename):
        import csv
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['参数', '值'])
            writer.writerow(['方法', result.method])
            writer.writerow(['收敛', result.converged])
            writer.writerow(['纬度', result.latitude])
            writer.writerow(['经度', result.longitude])
            writer.writerow(['深度_km', result.depth])
            writer.writerow(['发震时刻_s', result.origin_time])
            writer.writerow(['震级', result.magnitude])
            writer.writerow(['台站数', result.nsta])
            writer.writerow(['RMS_s', result.rms])
            writer.writerow(['X误差_km', result.error_x])
            writer.writerow(['Y误差_km', result.error_y])
            writer.writerow(['Z误差_km', result.error_z])

            writer.writerow([])
            writer.writerow(['台站-震相', '残差_s'])
            for key, res in result.residuals.items():
                writer.writerow([key, res])

    @staticmethod
    def _export_location_json(result, filename):
        import json
        data = {
            'method': result.method,
            'converged': result.converged,
            'latitude': result.latitude,
            'longitude': result.longitude,
            'depth_km': result.depth,
            'origin_time_s': result.origin_time,
            'magnitude': result.magnitude,
            'n_stations': result.nsta,
            'rms_s': result.rms,
            'error_x_km': result.error_x,
            'error_y_km': result.error_y,
            'error_z_km': result.error_z,
            'residuals': result.residuals
        }
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def export_phase_picks(pick_results, filename):
        """
        导出震相拾取结果

        参数:
            pick_results: 拾取结果列表
            filename: 文件名
        """
        import csv
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['台站', 'P波到时_s', 'S波到时_s', 'S-P时差_s'])

            for result in pick_results:
                p = result.get('p_arrival', None)
                s = result.get('s_arrival', None)
                sp = s - p if (p is not None and s is not None) else None
                writer.writerow([
                    result.get('station', ''),
                    f"{p:.3f}" if p is not None else '',
                    f"{s:.3f}" if s is not None else '',
                    f"{sp:.3f}" if sp is not None else ''
                ])
