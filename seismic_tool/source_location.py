"""
震源定位模块
包含多种地震定位算法和速度模型
"""

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial import distance


class VelocityModel:
    """速度模型类"""

    def __init__(self, model_type='homogeneous', vp=6.0, vs=3.5):
        """
        初始化速度模型

        参数:
            model_type: 模型类型 ('homogeneous', 'gradient', 'layered')
            vp: P波速度 (km/s)
            vs: S波速度 (km/s)
        """
        self.model_type = model_type
        self.vp = vp
        self.vs = vs
        self.layers = []

    def set_homogeneous(self, vp, vs):
        """设置均匀速度模型"""
        self.model_type = 'homogeneous'
        self.vp = vp
        self.vs = vs

    def set_layered(self, layers):
        """
        设置层状速度模型

        参数:
            layers: 层列表，每层为 (深度, vp, vs)
        """
        self.model_type = 'layered'
        self.layers = sorted(layers, key=lambda x: x[0])

    def get_vp(self, depth):
        """获取指定深度的P波速度"""
        if self.model_type == 'homogeneous':
            return self.vp
        elif self.model_type == 'layered':
            i = 0
            for layer in self.layers:
                if depth < layer[0]:
                    return self.layers[i-1][1] if i > 0 else layer[1]
                i += 1
            return self.layers[-1][1]
        return self.vp

    def get_vs(self, depth):
        """获取指定深度的S波速度"""
        if self.model_type == 'homogeneous':
            return self.vs
        elif self.model_type == 'layered':
            i = 0
            for layer in self.layers:
                if depth < layer[0]:
                    return self.layers[i-1][2] if i > 0 else layer[2]
                i += 1
            return self.layers[-1][2]
        return self.vs

    def travel_time(self, source_loc, station_loc, phase='P'):
        """
        计算走时

        参数:
            source_loc: 震源位置 (lat, lon, depth_km)
            station_loc: 台站位置 (lat, lon, elevation_km)
            phase: 'P' 或 'S'

        返回:
            走时 (秒)
        """
        dist = self.haversine_distance(
            source_loc[0], source_loc[1],
            station_loc[0], station_loc[1]
        )

        depth_diff = source_loc[2] + station_loc[2]

        dist_3d = np.sqrt(dist ** 2 + depth_diff ** 2)

        v = self.vp if phase == 'P' else self.vs
        return dist_3d / v

    @staticmethod
    def haversine_distance(lat1, lon1, lat2, lon2):
        """
        计算两点之间的地表距离 (km)

        使用Haversine公式
        """
        R = 6371.0

        lat1_rad = np.radians(lat1)
        lon1_rad = np.radians(lon1)
        lat2_rad = np.radians(lat2)
        lon2_rad = np.radians(lon2)

        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad

        a = np.sin(dlat / 2) ** 2 + \
            np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2) ** 2

        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

        return R * c


class LocationResult:
    """定位结果类"""

    def __init__(self):
        self.latitude = 0.0
        self.longitude = 0.0
        self.depth = 0.0
        self.origin_time = 0.0
        self.magnitude = 0.0
        self.error_x = 0.0
        self.error_y = 0.0
        self.error_z = 0.0
        self.rms = 0.0
        self.nsta = 0
        self.residuals = {}
        self.method = ""
        self.converged = False

    def __repr__(self):
        return (f"LocationResult(lat={self.latitude:.4f}, "
                f"lon={self.longitude:.4f}, "
                f"depth={self.depth:.2f}km, "
                f"rms={self.rms:.3f}s)")


class SourceLocator:
    """震源定位器"""

    def __init__(self, velocity_model=None):
        """
        初始化定位器

        参数:
            velocity_model: 速度模型对象
        """
        if velocity_model is None:
            self.velocity_model = VelocityModel()
        else:
            self.velocity_model = velocity_model

        self.stations = {}
        self.arrivals = []

    def add_station(self, name, latitude, longitude, elevation=0.0):
        """
        添加台站

        参数:
            name: 台站名
            latitude: 纬度
            longitude: 经度
            elevation: 海拔 (km)
        """
        self.stations[name] = {
            'latitude': latitude,
            'longitude': longitude,
            'elevation': elevation
        }

    def add_arrival(self, station_name, phase, time, weight=1.0):
        """
        添加到时数据

        参数:
            station_name: 台站名
            phase: 'P' 或 'S'
            time: 到时 (秒，相对于某个参考时间)
            weight: 权重
        """
        self.arrivals.append({
            'station': station_name,
            'phase': phase,
            'time': time,
            'weight': weight
        })

    def clear_arrivals(self):
        """清除所有到时数据"""
        self.arrivals = []

    def locate_geiger(self, initial_guess=None, max_iter=20, tolerance=1e-6):
        """
        Geiger方法定位（最小二乘迭代定位

        参数:
            initial_guess: 初始猜测 (lat, lon, depth, origin_time)
            max_iter: 最大迭代次数
            tolerance: 收敛容差

        返回:
            LocationResult对象
        """
        if len(self.arrivals) < 4:
            raise ValueError("至少需要4个到时数据才能定位")

        if initial_guess is None:
            initial_guess = self._get_initial_guess()

        try:
            result = least_squares(
                self._residuals,
                initial_guess,
                method='lm',
                max_nfev=max_iter * 10,
                ftol=tolerance,
                xtol=tolerance
            )

            loc_result = LocationResult()
            loc_result.latitude = result.x[0]
            loc_result.longitude = result.x[1]
            loc_result.depth = result.x[2]
            loc_result.origin_time = result.x[3]
            loc_result.rms = np.sqrt(np.mean(result.fun ** 2))
            loc_result.nsta = len(set([a['station'] for a in self.arrivals]))
            loc_result.method = "Geiger"
            loc_result.converged = result.success

            for i, arr in enumerate(self.arrivals):
                key = f"{arr['station']}_{arr['phase']}"
                loc_result.residuals[key] = result.fun[i]

            if hasattr(result, 'jac') and result.jac is not None:
                try:
                    cov = np.linalg.inv(result.jac.T @ result.jac)
                    errors = np.sqrt(np.diag(cov)) * loc_result.rms
                    loc_result.error_y = errors[0] * 111.0
                    loc_result.error_x = errors[1] * 111.0 * np.cos(np.radians(loc_result.latitude))
                    loc_result.error_z = errors[2]
                except Exception:
                    pass

            return loc_result

        except Exception as e:
            print(f"Geiger定位失败: {e}")
            raise

    def locate_grid_search(self, lat_range=None, lon_range=None, depth_range=None,
                         n_lat=20, n_lon=20, n_depth=10):
        """
        网格搜索法定位

        参数:
            lat_range: 纬度范围 (min, max)
            lon_range: 经度范围 (min, max)
            depth_range: 深度范围 (min, max) km
            n_lat: 纬度方向网格数
            n_lon: 经度方向网格数
            n_depth: 深度方向网格数

        返回:
            LocationResult对象
        """
        if lat_range is None or lon_range is None:
            lat_center, lon_center = self._get_center_station()
            lat_range = (lat_center - 2.0, lat_center + 2.0)
            lon_range = (lon_center - 2.0, lon_center + 2.0)

        if depth_range is None:
            depth_range = (0, 30)

        lats = np.linspace(lat_range[0], lat_range[1], n_lat)
        lons = np.linspace(lon_range[0], lon_range[1], n_lon)
        depths = np.linspace(depth_range[0], depth_range[1], n_depth)

        best_rms = np.inf
        best_loc = None

        for lat in lats:
            for lon in lons:
                for depth in depths:
                    source_loc = (lat, lon, depth)
                    origin_time = self._estimate_origin_time(source_loc)

                    rms = self._compute_rms(source_loc, origin_time)

                    if rms < best_rms:
                        best_rms = rms
                        best_loc = (lat, lon, depth, origin_time)

        loc_result = LocationResult()
        loc_result.latitude = best_loc[0]
        loc_result.longitude = best_loc[1]
        loc_result.depth = best_loc[2]
        loc_result.origin_time = best_loc[3]
        loc_result.rms = best_rms
        loc_result.nsta = len(set([a['station'] for a in self.arrivals]))
        loc_result.method = "Grid Search"
        loc_result.converged = True

        return loc_result

    def locate_simplex(self, initial_guess=None):
        """
        单纯形法定位 (Nelder-Mead)

        参数:
            initial_guess: 初始猜测

        返回:
            LocationResult对象
        """
        if initial_guess is None:
            initial_guess = self._get_initial_guess()

        def cost_func(params):
            source_loc = (params[0], params[1], params[2])
            origin_time = params[3]
            return self._compute_rms(source_loc, origin_time)

        result = minimize(
            cost_func,
            initial_guess,
            method='Nelder-Mead',
            options={'maxiter': 1000, 'xatol': 1e-6, 'fatol': 1e-6}
        )

        loc_result = LocationResult()
        loc_result.latitude = result.x[0]
        loc_result.longitude = result.x[1]
        loc_result.depth = result.x[2]
        loc_result.origin_time = result.x[3]
        loc_result.rms = result.fun
        loc_result.nsta = len(set([a['station'] for a in self.arrivals]))
        loc_result.method = "Simplex (Nelder-Mead)"
        loc_result.converged = result.success

        return loc_result

    def locate_t_pdifference(self):
        """
        S-P到时差定位法

        使用S-P波到时差进行定位

        返回:
            LocationResult对象
        """
        sp_pairs = []
        stations_used = set()

        p_arrivals = {}
        s_arrivals = {}

        for arr in self.arrivals:
            if arr['phase'] == 'P':
                p_arrivals[arr['station']] = arr['time']
            elif arr['phase'] == 'S':
                s_arrivals[arr['station']] = arr['time']

        for station in p_arrivals:
            if station in s_arrivals:
                sp_time = s_arrivals[station] - p_arrivals[station]
                sp_pairs.append({
                    'station': station,
                    'sp_time': sp_time,
                    'p_time': p_arrivals[station]
                })
                stations_used.add(station)

        if len(sp_pairs) < 3:
            raise ValueError("S-P定位至少需要3个台站的S-P到时差")

        vp = self.velocity_model.vp
        vs = self.velocity_model.vs

        def cost_func(params):
            lat, lon, depth = params
            residuals = []

            for pair in sp_pairs:
                station = self.stations[pair['station']]
                station_loc = (station['latitude'], station['longitude'], station['elevation'])
                source_loc = (lat, lon, depth)

                dist = self.velocity_model.haversine_distance(
                    lat, lon, station['latitude'], station['longitude']
                )
                dist_3d = np.sqrt(dist ** 2 + (depth + station['elevation']) ** 2)

                sp_calc = dist_3d / vs - dist_3d / vp
                residuals.append(pair['sp_time'] - sp_calc)

            return np.sum(np.array(residuals) ** 2)

        lat0, lon0 = self._get_center_station()
        initial_guess = [lat0, lon0, 10.0]

        result = minimize(
            cost_func,
            initial_guess,
            method='Nelder-Mead',
            options={'maxiter': 1000}
        )

        loc_result = LocationResult()
        loc_result.latitude = result.x[0]
        loc_result.longitude = result.x[1]
        loc_result.depth = result.x[2]

        first_p = min([p_arrivals[s] for s in stations_used])
        first_station = None
        for s in stations_used:
            if p_arrivals[s] == first_p:
                first_station = s
                break

        if first_station:
            station = self.stations[first_station]
            dist = self.velocity_model.haversine_distance(
                loc_result.latitude, loc_result.longitude,
                station['latitude'], station['longitude']
            )
            dist_3d = np.sqrt(dist ** 2 + (loc_result.depth + station['elevation']) ** 2)
            loc_result.origin_time = first_p - dist_3d / vp

        loc_result.rms = np.sqrt(result.fun / len(sp_pairs))
        loc_result.nsta = len(stations_used)
        loc_result.method = "S-P Difference"
        loc_result.converged = result.success

        return loc_result

    def locate(self, method='geiger', **kwargs):
        """
        综合定位接口

        参数:
            method: 定位方法
                'geiger' - Geiger最小二乘法
                'grid' - 网格搜索法
                'simplex' - 单纯形法
                'sp' - S-P到时差法
            **kwargs: 各方法的参数

        返回:
            LocationResult对象
        """
        if method == 'geiger':
            return self.locate_geiger(**kwargs)
        elif method == 'grid':
            return self.locate_grid_search(**kwargs)
        elif method == 'simplex':
            return self.locate_simplex(**kwargs)
        elif method == 'sp':
            return self.locate_t_pdifference(**kwargs)
        else:
            raise ValueError(f"不支持的定位方法: {method}")

    def _residuals(self, params):
        """计算残差向量"""
        source_loc = (params[0], params[1], params[2])
        origin_time = params[3]

        residuals = []
        for arr in self.arrivals:
            station = self.stations.get(arr['station'])
            if station is None:
                residuals.append(0.0)
                continue

            station_loc = (station['latitude'], station['longitude'], station['elevation'])
            tt = self.velocity_model.travel_time(source_loc, station_loc, arr['phase'])
            calc_time = origin_time + tt
            residual = (arr['time'] - calc_time) * arr['weight']
            residuals.append(residual)

        return np.array(residuals)

    def _compute_rms(self, source_loc, origin_time):
        """计算RMS残差"""
        residuals = []
        for arr in self.arrivals:
            station = self.stations.get(arr['station'])
            if station is None:
                continue

            station_loc = (station['latitude'], station['longitude'], station['elevation'])
            tt = self.velocity_model.travel_time(source_loc, station_loc, arr['phase'])
            calc_time = origin_time + tt
            residual = arr['time'] - calc_time
            residuals.append(residual)

        if len(residuals) == 0:
            return np.inf

        return np.sqrt(np.mean(np.array(residuals) ** 2))

    def _estimate_origin_time(self, source_loc):
        """估计发震时间"""
        ot_estimates = []
        for arr in self.arrivals:
            station = self.stations.get(arr['station'])
            if station is None:
                continue
            station_loc = (station['latitude'], station['longitude'], station['elevation'])
            tt = self.velocity_model.travel_time(source_loc, station_loc, arr['phase'])
            ot_estimates.append(arr['time'] - tt)

        if ot_estimates:
            return np.mean(ot_estimates)
        return 0.0

    def _get_initial_guess(self):
        """获取初始猜测位置"""
        lat, lon = self._get_center_station()
        depth = 10.0

        p_times = [arr['time'] for arr in self.arrivals if arr['phase'] == 'P']
        origin_time = min(p_times) - 5.0 if p_times else 0.0

        return np.array([lat, lon, depth, origin_time])

    def _get_center_station(self):
        """获取台站中心位置"""
        if not self.stations:
            return 0.0, 0.0

        lats = [s['latitude'] for s in self.stations.values()]
        lons = [s['longitude'] for s in self.stations.values()]

        return np.mean(lats), np.mean(lons)

    def compute_magnitude(self, location_result, data_list):
        """
        计算震级 (地方震级 ML

        参数:
            location_result: 定位结果
            data_list: 波形数据列表

        返回:
            震级
        """
        magnitudes = []

        for sd in data_list:
            if sd.station_name not in self.stations:
                continue

            station = self.stations[sd.station_name]
            dist = self.velocity_model.haversine_distance(
                location_result.latitude, location_result.longitude,
                station['latitude'], station['longitude']
            )

            max_amp = np.max(np.abs(sd.data))

            if max_amp > 0 and dist > 0:
                ml = np.log10(max_amp) + np.log10(dist) + 3.0
                magnitudes.append(ml)

        if magnitudes:
            location_result.magnitude = np.mean(magnitudes)
        else:
            location_result.magnitude = 0.0

        return location_result.magnitude


class LocationQuality:
    """定位质量评估"""

    @staticmethod
    def gap_angle(locator, location_result):
        """
        计算台站方位角间隙

        参数:
            locator: 定位器对象
            location_result: 定位结果

        返回:
            最大方位角间隙 (度)
        """
        angles = []
        for name, station in locator.stations.items():
            dlat = station['latitude'] - location_result.latitude
            dlon = station['longitude'] - location_result.longitude
            angle = np.degrees(np.arctan2(dlon, dlat))
            if angle < 0:
                angle += 360
            angles.append(angle)

        angles.sort()

        max_gap = 0.0
        n = len(angles)
        for i in range(n):
            gap = angles[(i + 1) % n] - angles[i]
            if gap < 0:
                gap += 360
            if gap > max_gap:
                max_gap = gap

        return max_gap

    @staticmethod
    def quality_grade(location_result, gap_angle=None, n_stations=None):
        """
        定位质量等级

        参数:
            location_result: 定位结果
            gap_angle: 方位角间隙
            n_stations: 台站数量

        返回:
            质量等级 (A/B/C/D)
        """
        rms = location_result.rms

        if n_stations is None:
            n_stations = location_result.nsta

        score = 0

        if rms < 0.5:
            score += 2
        elif rms < 1.0:
            score += 1

        if gap_angle is not None:
            if gap_angle < 90:
                score += 2
            elif gap_angle < 180:
                score += 1

        if n_stations >= 10:
            score += 2
        elif n_stations >= 6:
            score += 1

        if score >= 5:
            return 'A'
        elif score >= 3:
            return 'B'
        elif score >= 1:
            return 'C'
        else:
            return 'D'
