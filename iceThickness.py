import numpy as np
import matplotlib.pyplot as plt


if __name__ == '__main__':
    """
    海冰厚度估计系统 - 基于PINN的标量预测模型

    从目录读取遥感 .nc 文件，提取海冰厚度数据，
    构建时间序列，训练 LSTM + PINN 预测未来海冰厚度。

    物理方程基于海冰厚度热力学演变:
        dh/dt = F_growth - F_melt + F_thermodynamic

    可通过命令行参数调整目录、变量名、回溯步长和训练轮数。
    """
    import argparse
    import xarray as xr
    import logging
    import sys
    from datetime import datetime, timedelta
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras import backend as K
    try:
        from sklearn.preprocessing import MinMaxScaler
    except Exception:
        # Lightweight fallback for environments without scikit-learn
        class MinMaxScaler:
            def __init__(self):
                self.min_ = None
                self.scale_ = None

            def fit(self, X):
                arr = np.array(X, dtype=float)
                self.min_ = np.nanmin(arr, axis=0)
                mx = np.nanmax(arr, axis=0)
                self.scale_ = mx - self.min_
                # avoid division by zero
                self.scale_[self.scale_ == 0] = 1.0
                return self

            def transform(self, X):
                arr = np.array(X, dtype=float)
                return (arr - self.min_) / self.scale_

            def fit_transform(self, X):
                return self.fit(X).transform(X)

            def inverse_transform(self, X):
                arr = np.array(X, dtype=float)
                return arr * self.scale_ + self.min_

    def euclidean_distance_loss(y_true, y_pred):
        return K.sqrt(K.sum(K.square(y_pred - y_true), axis=-1, keepdims=True))

    def parse_date_from_filename(fn):
        # 尝试提取 YYYYMMDD
        import re
        m = re.search(r'(\d{8})', fn)
        return m.group(1) if m else None

    def safe_open_dataset(path):
        """Try opening a netCDF file with several safe options. Return xarray.Dataset or None on failure."""
        engines = []
        try:
            import h5netcdf
            engines.append('h5netcdf')
        except Exception:
            pass
        engines.append('netcdf4')
        engines.append(None)
        for eng in engines:
            try:
                if eng is None:
                    ds = xr.open_dataset(path, decode_times=False)
                else:
                    ds = xr.open_dataset(path, engine=eng, decode_times=False)
                return ds
            except Exception as e:
                # try next
                # close dataset if partially opened
                try:
                    ds.close()
                except Exception:
                    pass
                continue
        print(f'Warning: failed to open {path} with available engines; skipping')
        return None

    def list_nc_files(nc_dir):
        import os
        files = [f for f in os.listdir(nc_dir) if f.lower().endswith('.nc')]
        files.sort()
        return [os.path.join(nc_dir, f) for f in files]

    def get_recent_files(nc_dir, days=730):
        # 假设文件名包含日期并且按文件名排序即为时间顺序
        files = list_nc_files(nc_dir)
        if not files:
            return []
        # If days is None or non-positive, return all files
        if days is None or days <= 0:
            return files
        # Interpret `days` as the number of most recent files to keep
        n = min(len(files), int(days))
        return files[-n:]

    def get_lat_lon_indices(ds, target_lat, target_lon):
        """
        根据目标经纬度获取最近的网格索引
        返回: (lat_idx, lon_idx)
        """
        # 尝试获取经纬度坐标变量
        lat_var = None
        lon_var = None

        for name in ds.data_vars:
            var = ds[name]
            # 查找坐标维度
            if hasattr(var, 'dims') and 'lat' in str(var.dims).lower():
                lat_var = name
            if hasattr(var, 'dims') and 'lon' in str(var.dims).lower():
                lon_var = name

        # 备选方案：查找常见的经纬度变量名
        if lat_var is None:
            for name in ['lat', 'latitude', 'y', 'Y']:
                if name in ds.data_vars:
                    lat_var = name
                    break
        if lon_var is None:
            for name in ['lon', 'longitude', 'x', 'X']:
                if name in ds.data_vars:
                    lon_var = name
                    break

        # 如果找到坐标变量
        if lat_var and lon_var:
            lats = ds[lat_var].values
            lons = ds[lon_var].values

            # 处理一维坐标
            if lats.ndim == 1:
                lat_idx = np.argmin(np.abs(lats - target_lat))
                lon_idx = np.argmin(np.abs(lons - target_lon))
            elif lats.ndim == 2:
                # 二维坐标网格
                lat_idx = np.argmin(np.abs(lats[:, 0] - target_lat))
                lon_idx = np.argmin(np.abs(lons[0, :] - target_lon))
            else:
                return None, None

            return lat_idx, lon_idx

        # 如果没有找到坐标变量，返回 None
        return None, None

    def extract_point_data(ds, lat_idx, lon_idx, varnames):
        """
        从数据集中提取指定点的数据
        """
        values = []
        for var_name in varnames:
            if var_name in ds.data_vars:
                var = ds[var_name]
                # 获取数据
                data = var.values
                # 根据数据维度进行索引
                if data.ndim == 2:
                    val = data[lat_idx, lon_idx]
                elif data.ndim == 3:
                    # 假设第一个维度是时间，取最后一个时间步
                    val = data[-1, lat_idx, lon_idx]
                elif data.ndim == 4:
                    # 取最后一个时间步和第一个深度层
                    val = data[-1, 0, lat_idx, lon_idx]
                else:
                    val = np.nan
                values.append(float(val) if np.isfinite(val) else np.nan)
            else:
                values.append(np.nan)
        return values

    def build_ice_thickness_dataset(nc_dir, days=730, preferred_var=None, target_lat=None, target_lon=None):
        """
        构建海冰厚度数据集（标量预测）

        参数:
            nc_dir: nc文件目录
            days: 使用最近几天的数据
            preferred_var: 优先使用的变量
            target_lat: 目标纬度 (可选)
            target_lon: 目标经度 (可选)

        返回:
            thickness: 海冰厚度数组 (N,) - 标量
            dates: 对应的日期
        """
        files = get_recent_files(nc_dir, days=days)
        import os as _os
        if not files:
            raise FileNotFoundError(f'No .nc files found in {nc_dir} (checked { _os.path.abspath(nc_dir) })')

        import xarray as xr
        sample = safe_open_dataset(files[0])
        if sample is None:
            raise RuntimeError(f'Unable to open sample file: {files[0]}')
        varnames = list(sample.data_vars.keys())
        sample.close()

        # 搜索海冰厚度相关的变量名
        ice_thickness_candidates = ['Snow_Depth', 'snow_depth', 'SnowDepth',
                                     'Ice_Thickness', 'ice_thickness', 'sea_ice_thickness',
                                     'sit', 'h', 'thickness']

        # 选择合适的厚度变量
        thickness_var = None
        for cand in ice_thickness_candidates:
            if cand in varnames:
                thickness_var = cand
                break

        if thickness_var is None:
            # 使用第一个可用的2D变量
            sample = safe_open_dataset(files[0])
            if sample:
                for name, var in sample.data_vars.items():
                    if len(var.dims) == 2:
                        thickness_var = name
                        break
                sample.close()

        print(f"使用变量: {thickness_var}")

        # 如果指定了经纬度，提取指定点数据
        if target_lat is not None and target_lon is not None:
            print(f"\n正在提取经度 {target_lon}, 纬度 {target_lat} 的海冰厚度数据...")
            sample = safe_open_dataset(files[0])
            if sample is not None:
                lat_idx, lon_idx = get_lat_lon_indices(sample, target_lat, target_lon)
                sample.close()
                if lat_idx is not None and lon_idx is not None:
                    print(f"  找到网格索引: lat_idx={lat_idx}, lon_idx={lon_idx}")

                    thickness_data = []
                    dates = []
                    for fp in files:
                        ds = safe_open_dataset(fp)
                        if ds is None:
                            continue
                        try:
                            if thickness_var and thickness_var in ds.data_vars:
                                var = ds[thickness_var]
                                data = var.values
                                if data.ndim == 2:
                                    val = data[lat_idx, lon_idx]
                                elif data.ndim == 3:
                                    val = data[-1, lat_idx, lon_idx]
                                else:
                                    val = np.nan
                            else:
                                val = np.nan

                            if np.isfinite(val):
                                thickness_data.append(float(val))
                                dates.append(parse_date_from_filename(fp) or fp)
                        except Exception:
                            pass
                        finally:
                            ds.close()

                    if thickness_data:
                        print(f"  成功提取 {len(thickness_data)} 个时间点的数据")
                        return np.array(thickness_data), np.array(dates)
                    else:
                        print("  提取指定点数据失败，将使用空间平均值")

        # 使用空间平均值
        print("使用空间平均值作为特征...")
        thickness_data = []
        dates = []
        for fp in files:
            ds = safe_open_dataset(fp)
            if ds is None:
                continue
            try:
                if thickness_var and thickness_var in ds.data_vars:
                    mean_val = np.nanmean(ds[thickness_var].values)
                else:
                    # 使用第一个可用的2D变量
                    for name in ds.data_vars:
                        var = ds[name]
                        if len(var.dims) == 2:
                            mean_val = np.nanmean(var.values)
                            break
                    else:
                        mean_val = np.nan

                if np.isfinite(mean_val):
                    thickness_data.append(mean_val)
                    dates.append(parse_date_from_filename(fp) or fp)
            except Exception:
                pass
            finally:
                ds.close()

        if len(thickness_data) > 0:
            return np.array(thickness_data), np.array(dates)

        # 备用：生成伪冰厚数据
        print('使用伪海冰厚度数据...')
        return generate_pseudo_ice_thickness(files)


    def generate_pseudo_labels(filepaths, snow_var_candidates=('Snow_Depth', 'SnowDepth', 'snow_depth')):
        """
        从序列影像（例如雪深）生成伪标签：
        - 计算每帧的质心 -> 由质心位移估算 u,v (像素/时间步)
        - 通过阈值化雪深估算冰浓度 A (0-1)
        - 将雪深按比例映射为冰厚度 h（伪设）

        返回 feats (N,4) 列顺序为 [u, v, A, h] 与对应的 dates
        """
        import xarray as xr
        feats = []
        dates = []
        arrays = []
        for fp in filepaths:
            ds = safe_open_dataset(fp)
            # 尝试定位雪深变量
            sv = None
            for cand in snow_var_candidates:
                if cand in ds.data_vars:
                    sv = cand
                    break
            if ds is None:
                arrays.append(None)
                dates.append(parse_date_from_filename(fp) or fp)
                continue
            if sv is None:
                # fallback: 首个二维变量
                for name, var in ds.data_vars.items():
                    if getattr(var, 'ndim', None) == 2 or len(var.dims) == 2:
                        sv = name
                        break
            if sv is None:
                arr = None
            else:
                arr = ds[sv].values.astype(float)
            arrays.append(arr)
            dates.append(parse_date_from_filename(fp) or fp)
            ds.close()

        # 计算每帧的质心与派生量
        centroids = []
        A_list = []
        h_list = []
        for arr in arrays:
            if arr is None or not np.isfinite(arr).any():
                centroids.append((np.nan, np.nan))
                A_list.append(np.nan)
                h_list.append(np.nan)
                continue
            a = np.array(arr)
            thr = np.nanmax(a) * 0.2
            mask = np.isfinite(a) & (a >= thr)
            if np.any(mask):
                inds = np.argwhere(mask)
                centroid = inds.mean(axis=0)  # (row, col)
                centroids.append((centroid[1], centroid[0]))
            else:
                centroids.append((np.nan, np.nan))
            # A: 像素分数
            A_list.append(np.nanmean((a >= (np.nanmax(a) * 0.05)).astype(float)))
            # h: 简单按均值映射为厚度的伪值
            h_list.append(np.nanmean(a) * 0.1)

        # 由质心差分估算 u,v
        u = np.full(len(centroids), np.nan)
        v = np.full(len(centroids), np.nan)
        for i in range(1, len(centroids)):
            x0, y0 = centroids[i-1]
            x1, y1 = centroids[i]
            if np.isfinite(x0) and np.isfinite(x1):
                u[i] = x1 - x0
                v[i] = y1 - y0
        if len(centroids) > 1:
            u[0] = u[1]
            v[0] = v[1]

        feats = np.column_stack([u, v, np.array(A_list), np.array(h_list)])
        valid = np.isfinite(feats).all(axis=1)
        return feats[valid], np.array(dates)[valid]

    def create_sequences(data, look_back=12):
        X, Y = [], []
        for i in range(len(data) - look_back):
            X.append(data[i:i+look_back])
            Y.append(data[i+look_back])
        return np.array(X), np.array(Y)

    # ==================== 用户输入模块 ====================
    def get_user_input(default_lon=None, default_lat=None, default_steps=None, default_days=None):
        """
        获取用户的经纬度和预测参数输入
        参数:
            default_lon, default_lat, default_steps, default_days: 命令行传入的默认值
        返回: dict 包含 latitude, longitude, predict_steps, history_days
        """
        print("\n" + "="*50)
        print("海冰漂移预测系统 - 用户输入")
        print("="*50)

        # 获取经度（如果命令行已提供则显示默认值）
        prompt_lon = f"请输入经度 (默认: {default_lon}): " if default_lon is not None else "请输入经度 (longitude, -180~180 或 0~360): "
        while True:
            try:
                lon_str = input(prompt_lon).strip()
                if lon_str == "" and default_lon is not None:
                    lon = default_lon
                else:
                    lon = float(lon_str)
                if -180 <= lon <= 180 or 0 <= lon <= 360:
                    break
                print("经度应在 -180~180 或 0~360 范围内")
            except ValueError:
                print("请输入有效的数字")

        # 获取纬度
        prompt_lat = f"请输入纬度 (默认: {default_lat}): " if default_lat is not None else "请输入纬度 (latitude, -90~90): "
        while True:
            try:
                lat_str = input(prompt_lat).strip()
                if lat_str == "" and default_lat is not None:
                    lat = default_lat
                else:
                    lat = float(lat_str)
                if -90 <= lat <= 90:
                    break
                print("纬度应在 -90~90 范围内")
            except ValueError:
                print("请输入有效的数字")

        # 获取预测时间步数
        prompt_steps = f"请输入预测天数 (默认: {default_steps}): " if default_steps is not None else "请输入预测天数 (默认7天): "
        while True:
            try:
                steps_str = input(prompt_steps).strip()
                if steps_str == "":
                    steps = default_steps if default_steps else 7
                else:
                    steps = int(steps_str)
                if steps > 0:
                    break
                print("预测天数应为正整数")
            except ValueError:
                print("请输入有效的整数")

        # 获取历史数据天数（用于训练）
        prompt_days = f"请输入使用的历史数据天数 (默认: {default_days}): " if default_days is not None else "请输入使用的历史数据天数 (默认365天): "
        while True:
            try:
                days_str = input(prompt_days).strip()
                if days_str == "":
                    days = default_days if default_days else 365
                else:
                    days = int(days_str)
                if days > 0:
                    break
                print("历史数据天数应为正整数")
            except ValueError:
                print("请输入有效的整数")

        return {
            'longitude': lon,
            'latitude': lat,
            'predict_steps': steps,
            'history_days': days
        }

    def print_prediction_result(predictions, dates_pred, lon, lat):
        """打印预测结果"""
        print("\n" + "="*50)
        print(f"预测结果 - 经度: {lon}, 纬度: {lat}")
        print("="*50)
        print(f"{'日期':<12} {'u(东西向速度)':<18} {'v(南北向速度)':<18} {'A(冰密集度)':<15} {'h(冰厚度)':<15}")
        print("-"*80)
        for i, (pred, date) in enumerate(zip(predictions, dates_pred)):
            print(f"{date:<12} {pred[0]:<18.6f} {pred[1]:<18.6f} {pred[2]:<15.4f} {pred[3]:<15.4f}")
        print("-"*80)
        print("\n说明:")
        print("  u: 东西向漂移速度 (正值为东向)")
        print("  v: 南北向漂移速度 (正值为北向)")
        print("  A: 冰密集度 (0-1, 1表示完全被冰覆盖)")
        print("  h: 冰厚度 (单位: 米)")
    # ==================== 用户输入模块结束 ====================

    parser = argparse.ArgumentParser(description='Sea ice thickness estimation from .nc files using PINN')
    parser.add_argument('--nc_dir', default='E:/recurrent/AdaSA_Arctic_Snow_Depth_Product_v1/AdaSA_Snow_Depth_Data', help='Directory containing .nc files')
    parser.add_argument('--varname', default=None, help='Preferred variable name (optional)')
    parser.add_argument('--look_back', type=int, default=12)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--predict_steps', type=int, default=7, help='How many future steps to predict')
    parser.add_argument('--days', type=int, default=0, help='Number of historical days to use for training (0 = use all available data)')
    parser.add_argument('--target_date', type=str, default=None, help='Target prediction date (YYYYMMDD format, e.g., 20260327)')
    parser.add_argument('--predict_hours', type=int, default=24, help='Predict hours ahead from now (default: 24 hours)')
    parser.add_argument('--use_pinn', action='store_true', help='Enable PINN training alongside/data-driven training')
    parser.add_argument('--pinn_layers', type=int, default=8, help='Number of dense layers for PINN (6-8 recommended)')
    parser.add_argument('--pinn_width', type=int, default=64, help='Width of PINN hidden layers')
    parser.add_argument('--pinn_adam_epochs', type=int, default=200, help='Adam epochs for PINN')
    parser.add_argument('--pinn_lbfgs_iters', type=int, default=500, help='L-BFGS iterations for PINN')
    parser.add_argument('--pinn_bc_scale', type=float, default=50.0, help='Boundary/IC loss scale relative to interior residual')
    parser.add_argument('--pinn_collocation', type=int, default=1024, help='Number of collocation points for physics residual')
    parser.add_argument('--log_dir', default='logs', help='Directory to write training logs')
    parser.add_argument('--no_plot', action='store_true', help='Do not open interactive plot windows; save figures to log_dir instead')
    parser.add_argument('--interactive', action='store_true', help='启用交互式输入模式，获取用户指定的经纬度和预测参数')
    parser.add_argument('--lon', type=float, default=None, help='指定经度 (与 --interactive 配合使用)')
    parser.add_argument('--lat', type=float, default=None, help='指定纬度 (与 --interactive 配合使用)')
    args = parser.parse_args()

    # --- 处理用户输入 ---
    target_lat = None
    target_lon = None
    predict_steps = args.predict_steps
    target_date = args.target_date  # 用户指定的目标预测日期

    # 如果days=0，则使用所有可用数据（约30年）
    if args.days == 0:
        history_days = None  # get_recent_files会返回所有文件
    else:
        history_days = args.days

    # 判断是否有命令行指定的参数
    has_lonlat = args.lon is not None and args.lat is not None
    has_interactive = args.interactive

    if has_interactive:
        # 交互式输入模式（可与命令行参数结合）
        try:
            # 将命令行参数作为默认值传递给交互式输入
            user_input = get_user_input(
                default_lon=args.lon,
                default_lat=args.lat,
                default_steps=args.predict_steps,
                default_days=730
            )
            target_lon = user_input['longitude']
            target_lat = user_input['latitude']
            predict_steps = user_input['predict_steps']
            history_days = user_input['history_days']
        except KeyboardInterrupt:
            print("\n\n用户取消输入，将使用默认参数运行...")
            logging.info("交互式输入被取消，使用默认参数")
            # 如果命令行指定了经纬度则使用，否则使用默认值
            if has_lonlat:
                target_lon = args.lon
                target_lat = args.lat
            predict_steps = args.predict_steps
            history_days = 730
        except Exception as e:
            print(f"\n输入出错: {e}，将使用默认参数运行...")
            logging.warning(f"交互式输入出错: {e}")
            if has_lonlat:
                target_lon = args.lon
                target_lat = args.lat
            predict_steps = args.predict_steps
            history_days = 730
    elif has_lonlat:
        # 纯命令行参数模式
        target_lon = args.lon
        target_lat = args.lat

    # --- setup logging to file and console (tee) ---
    import os
    os.makedirs(args.log_dir, exist_ok=True)
    ts = datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
    logfile = os.path.join(args.log_dir, f'seaice_run_{ts}.log')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s', handlers=[logging.FileHandler(logfile), logging.StreamHandler(sys.stdout)])
    logging.info(f'Logging to {logfile}')

    # 打印用户请求的信息
    if target_lat is not None and target_lon is not None:
        logging.info(f'用户请求预测 - 经度: {target_lon}, 纬度: {target_lat}')
        logging.info(f'预测天数: {predict_steps}, 历史数据天数: {history_days}')

    logging.info('Loading recent files and extracting ice thickness data...')
    # 使用新的海冰厚度数据集构建函数
    data, dates = build_ice_thickness_dataset(args.nc_dir, days=history_days, preferred_var=args.varname,
                                               target_lat=target_lat, target_lon=target_lon)

    # 确保数据是一维的（标量预测）
    if data.ndim > 1:
        data = data.flatten()

    if len(data) < args.look_back + 2:
        raise RuntimeError('Not enough valid time steps after preprocessing')

    logging.info(f'数据形状: {data.shape}')
    logging.info(f'冰厚范围: {np.min(data):.4f} - {np.max(data):.4f}')
    logging.info(f'历史数据天数: {len(data)} 天 (使用{"全部" if args.days == 0 else args.days}天数据)')

    scaler = MinMaxScaler()
    # 对于标量数据，需要reshape
    scaled = scaler.fit_transform(data.reshape(-1, 1)).flatten()

    X, y = create_sequences(scaled, look_back=args.look_back)

    # 重塑为LSTM输入 [samples, timesteps, features]
    X = X.reshape(-1, args.look_back, 1)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    logging.info(f'Dataset shapes: X={X.shape}, y={y.shape}, train={X_train.shape}')

    # 构建LSTM模型 - 标量输出
    model = Sequential()
    model.add(LSTM(64, return_sequences=True, input_shape=(args.look_back, 1)))
    model.add(Dropout(0.3))
    model.add(LSTM(32, return_sequences=False))
    model.add(Dropout(0.3))
    model.add(Dense(1))  # 标量输出
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    # Log model summary to the logfile only (avoid printing to narrow consoles)
    try:
        model.summary(print_fn=lambda x: logging.info(x))
    except Exception as e:
        logging.warning('model.summary() failed: %s', e)

    # Keras callbacks: CSV logger + ModelCheckpoint
    from tensorflow.keras.callbacks import CSVLogger, ModelCheckpoint
    csv_log = os.path.join(args.log_dir, f'keras_metrics_{ts}.csv')
    ckpt_path = os.path.join(args.log_dir, f'model_checkpoint_{ts}.h5')
    callbacks = [CSVLogger(csv_log), ModelCheckpoint(ckpt_path, save_best_only=False)]
    # run training (will write metrics to CSV)
    history = model.fit(X_train, y_train, epochs=args.epochs, batch_size=16, validation_data=(X_test, y_test), callbacks=callbacks)
    logging.info(f'Keras history logged to {csv_log}; checkpoints to {ckpt_path}')

    # 预测并递归预测未来若干步（标量预测）
    last_seq = scaled[-args.look_back:]
    preds = []
    seq = last_seq.copy()
    for _ in range(predict_steps):
        inp = seq.reshape(1, seq.shape[0], 1)
        p = model.predict(inp, verbose=0)[0, 0]
        preds.append(p)
        seq = np.append(seq[1:], p)

    # 反归一化
    preds_inv = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
    logging.info('Predicted future (inverse-transformed):')
    logging.info(str(preds_inv))

    # --- 生成预测日期（使用北京时间）---
    # 获取当前北京时间
    predict_hours = args.predict_hours  # 预测未来多少小时
    beijing_tz = timedelta(hours=8)
    now_beijing = datetime.now() + beijing_tz - timedelta(hours=datetime.now().hour)  # 今天0点北京时间
    target_dt = now_beijing + timedelta(hours=predict_hours)  # 未来24小时的日期

    dates_pred = []

    # 计算目标时间与数据最后时间的间隔（用于模型输入）
    last_date_str = dates[-1] if len(dates) > 0 else None
    if last_date_str and len(last_date_str) == 8 and last_date_str.isdigit():
        try:
            last_data_date = datetime.strptime(last_date_str, '%Y%m%d')
            # 目标时间与数据最后时间的天数间隔（用于模型预测）
            days_diff = (target_dt.date() - last_data_date.date()).days
            logging.info(f'数据最后日期: {last_date_str}, 目标预测时间: {target_dt.strftime("%Y%m%d %H:%M")} (北京时间), 间隔天数: {days_diff}')
        except Exception:
            days_diff = 0
            logging.warning('无法计算日期间隔')
    else:
        days_diff = 0

    # 生成小时级别的预测日期
    for i in range(predict_steps):
        # 每步预测的小时数 = predict_hours / predict_steps
        hours_per_step = predict_hours / max(predict_steps, 1)
        pred_time = now_beijing + timedelta(hours=(i + 1) * hours_per_step)
        # 格式: YYYYMMDD HH
        dates_pred.append(pred_time.strftime('%Y%m%d %H:00'))

    logging.info(f'预测时间范围: {dates_pred[0]} - {dates_pred[-1]} (北京时间)')

    # 打印数据日期范围信息
    if len(dates) > 0:
        first_date = dates[0] if len(dates) > 0 else "Unknown"
        logging.info(f'数据日期范围: {first_date} - {last_date_str}, 共 {len(dates)} 天')

    # --- 打印格式化的预测结果 ---
    # 默认输出 - 海冰厚度
    print("\n" + "="*60)
    print(f"海冰厚度预测结果 - 位置: lat={target_lat}, lon={target_lon}")
    print("="*60)
    print(f"海冰厚度预测结果 - 基于历史30年数据")
    print("预测时间: 北京时间 (UTC+8)")
    print("="*60)
    print(f"{'时间':<18} {'预测冰厚(m)':<15}")
    print("-"*40)
    for i, (pred, date) in enumerate(zip(preds_inv, dates_pred)):
        print(f"{date:<18} {pred:.4f}")
    print("="*60)

    # --- 导出 JSON 用于前端可视化 ---
    import json
    import os

    # 构造历史 + 预测数据（标量：海冰厚度）
    history_points = data[-200:].tolist()  # 最近200个历史点
    predicted_points = preds_inv.tolist()   # 预测点

    # 转换为 {x, y} 格式（x为时间索引，y为冰厚值）
    def to_xy_list_scalar(arr):
        return [{"x": i, "y": float(v)} for i, v in enumerate(arr)]

    json_output = {
        "history": to_xy_list_scalar(history_points),
        "predicted": [{"x": len(history_points) + i, "y": float(v)} for i, v in enumerate(predicted_points)],
        "prediction_dates": dates_pred,
        "meta": {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "look_back": args.look_back,
            "predict_steps": predict_steps,
            "target_lon": target_lon,
            "target_lat": target_lat,
            "unit": "m",
            "variable": "ice_thickness"
        }
    }

    json_path = os.path.join(args.log_dir, f'ice_thickness_{ts}.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_output, f, indent=2)

    logging.info(f'Visualization data exported to: {json_path}')

    # 可视化历史与预测（标量：海冰厚度）
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(data)), data, 'b-', label='历史数据', alpha=0.7)
    plt.plot(range(len(data), len(data) + predict_steps),
             preds_inv, 'r--o', label='预测值')
    plt.xlabel('时间步')
    plt.ylabel('海冰厚度 (m)')
    plt.title(f'海冰厚度预测 - lat={target_lat}, lon={target_lon}')
    plt.legend()
    plt.grid(True, alpha=0.3)

    if args.no_plot:
        fig_path = os.path.join(args.log_dir, f'ice_thickness_{ts}.png')
        plt.savefig(fig_path)
        logging.info(f'Plot saved to {fig_path}')
        plt.close()
    else:
        try:
            plt.show()
        except KeyboardInterrupt:
            logging.info('Plot display interrupted by user; continuing.')
        finally:
            plt.close()

# 写入 latest.json
latest_json = os.path.join(args.log_dir, 'ice_thickness_latest.json')

try:
    with open(latest_json, 'w', encoding='utf-8') as f:
        json.dump(json_output, f, indent=2)
    logging.info(f'Latest visualization data updated: {latest_json}')
except Exception as e:
    logging.error(f'Failed to update latest.json: {e}')

# ================================================================
# PINN 部分 - 海冰厚度热力学物理方程
# ================================================================
if args.use_pinn:
        import tensorflow as tf

        print('Building PINN model for sea ice thickness...')

        class PINN(tf.keras.Model):
            """PINN模型用于海冰厚度标量预测"""
            def __init__(self, in_dim, layers=args.pinn_layers, width=args.pinn_width):
                super().__init__()
                self.input_dim = in_dim
                self.hidden = []
                for i in range(layers):
                    self.hidden.append(tf.keras.layers.Dense(width, activation='tanh'))
                self.out_layer = tf.keras.layers.Dense(1, activation=None)  # 标量输出

            def call(self, x):
                h = x
                # 残差连接
                for i, layer in enumerate(self.hidden):
                    h_old = h
                    h = layer(h)
                    if i % 2 == 1:
                        if h_old.shape[-1] != h.shape[-1]:
                            h_old = tf.keras.layers.Dense(h.shape[-1])(h_old)
                        h = h + h_old
                return self.out_layer(h)

        # 无量纲化：使用训练数据均值与标准差
        data_mean = float(data.mean())
        data_std = float(data.std()) + 1e-8

        # TF 常量版本
        try:
            import tensorflow as _tf
            data_tf = _tf.constant(data, dtype=_tf.float32)
        except Exception:
            data_tf = None

        # 时间索引标准化
        times = np.arange(len(data)).astype(float)
        t_mean, t_std = times.mean(), times.std() + 1e-8

        def make_pinn_inputs(idxs):
            """构建PINN输入: 时间索引归一化"""
            tt = (idxs - t_mean) / t_std
            return tt.reshape(-1, 1)

        pinn_in_dim = 1
        pinn = PINN(pinn_in_dim)

        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)

        # 初始条件
        h0 = data[0]

        # ==================== 海冰厚度热力学方程参数 ====================
        # 海冰厚度热力学方程: dh/dt = F_growth - F_melt + F_thermodynamic
        # 简化参数 (可根据实际数据调整)
        growth_rate = 0.05    # 结冰增长速率
        melt_rate = 0.03      # 融化速率
        equilibrium_h = 0.5  # 平衡冰厚
        thermal_coef = 0.02   # 热力学系数
        # ================================================================

        @tf.function
        def pinn_loss_fn(idxs_data, y_data, idxs_phys):
            """PINN损失函数 - 海冰厚度热力学"""

            # 数据损失
            if isinstance(idxs_data, (np.ndarray, list)):
                Xinp = tf.convert_to_tensor(make_pinn_inputs(np.array(idxs_data)), dtype=tf.float32)
            else:
                idxs_int = tf.cast(idxs_data, tf.int32)
                tt = (tf.cast(idxs_int, tf.float32) - tf.constant(t_mean, dtype=tf.float32)) / tf.constant(t_std, dtype=tf.float32)
                Xinp = tf.reshape(tt, [-1, 1])

            # 归一化目标值 - 处理numpy数组和Tensor
            if isinstance(y_data, np.ndarray):
                y_normalized = (y_data.astype(np.float32) - data_mean) / data_std
            else:
                y_normalized = (y_data - data_mean) / data_std
            y_true = tf.convert_to_tensor(y_normalized, dtype=tf.float32)
            y_pred = pinn(Xinp)

            # 确保形状匹配
            y_true = tf.reshape(y_true, [-1])
            y_pred = tf.reshape(y_pred, [-1])

            data_loss = tf.reduce_mean(tf.square(y_pred - y_true))

            # ================================================================
            # 海冰厚度热力学物理约束 (Sea Ice Thickness Thermodynamics)
            # ================================================================
            # 物理方程: dh/dt = F_growth - F_melt + F_thermal
            # 其中:
            #   - F_growth: 结冰增长项 (厚冰增长减慢)
            #   - F_melt: 融化项
            #   - F_thermal: 热力学平衡项
            # ================================================================

            # 获取物理方程所需的输入
            if isinstance(idxs_phys, (np.ndarray, list)):
                Xphys = tf.convert_to_tensor(make_pinn_inputs(np.array(idxs_phys)), dtype=tf.float32)
            else:
                idxs_int = tf.cast(idxs_phys, tf.int32)
                tt_p = (tf.cast(idxs_int, tf.float32) - tf.constant(t_mean, dtype=tf.float32)) / tf.constant(t_std, dtype=tf.float32)
                Xphys = tf.reshape(tt_p, [-1, 1])

            # 计算模型输出的时间导数
            with tf.GradientTape() as tape2:
                tape2.watch(Xphys)
                h_phys = pinn(Xphys)

            dh_dt = tape2.gradient(h_phys, Xphys)
            dh_dt = tf.reshape(dh_dt, [-1])

            # 归一化后的冰厚
            h_pred = tf.reshape(h_phys, [-1])

            # ----- 物理约束: 热力学方程 -----
            # 简化模型: dh/dt = growth - melt + thermal
            # 其中:
            #   - growth: 增长项，与(1-h)成正比，与h成反比
            #   - melt: 融化项，与h成正比
            #   - thermal: 热力学平衡项，趋向平衡冰厚

            growth = growth_rate * (1.0 - h_pred) / (h_pred + 0.1)
            melt = melt_rate * h_pred
            thermal = thermal_coef * (equilibrium_h - h_pred)

            # 物理残差
            thickness_residual = dh_dt - (growth - melt + thermal)

            phys_loss = tf.reduce_mean(tf.square(thickness_residual))

            # ----- 边界条件/初始条件 -----
            X0 = tf.constant([[0.0]], dtype=tf.float32)
            h0_pred = pinn(X0)
            h0_true = tf.constant([(h0 - data_mean) / data_std], dtype=tf.float32)
            bc_loss = tf.reduce_mean(tf.square(h0_pred - h0_true))

            # 总损失
            loss = data_loss + args.pinn_bc_scale * phys_loss + args.pinn_bc_scale * bc_loss

            return loss, data_loss, phys_loss, bc_loss

        # 采样 collocation 点函数
        def sample_collocation(n):
            return rng.integers(0, len(data), size=n)

        # Adam training with adaptive collocation sampling
        n_data = len(X)  # supervised sequence count
        data_idxs = np.arange(len(y))  # y corresponds to sequences starting at look_back

        # map supervised idxs to absolute time indices (we predict next-step positions)
        supervised_times = np.arange(args.look_back, args.look_back + len(y))

        # 随机数生成器
        rng = np.random.default_rng(12345)

        batch = 64
        collocation_n = args.pinn_collocation

        print('Starting PINN Adam training for ice thickness...')

        # 转换数据为float32以避免类型问题
        data_float32 = data.astype(np.float32)

        for epoch in range(args.pinn_adam_epochs):
            # sample supervised minibatch
            bidx = rng.integers(0, len(supervised_times), size=min(batch, len(supervised_times)))
            idxs_data = supervised_times[bidx]
            y_data = data_float32[idxs_data]

            # sample collocation points (with adaptive weighting)
            if epoch % 10 == 0 and epoch > 0:
                cand = np.arange(len(data_float32))
                Xcand = make_pinn_inputs(cand)
                preds_cand = pinn(tf.convert_to_tensor(Xcand, dtype=tf.float32)).numpy().flatten()
                # approximate residual using finite diff
                cand_next = np.minimum(cand + 1, len(data_float32) - 1)
                obs_v = data_float32[cand_next] - data_float32[cand]
                res = (preds_cand * data_std + data_mean - data_float32[cand]) - obs_v
                probs = np.abs(res)
                probs = probs / (probs.sum() + 1e-8)
                try:
                    idxs_phys = rng.choice(cand, size=collocation_n, p=probs)
                except Exception:
                    idxs_phys = sample_collocation(collocation_n)
            else:
                idxs_phys = sample_collocation(collocation_n)

            with tf.GradientTape() as tape:
                loss, d_loss, p_loss, b_loss = pinn_loss_fn(idxs_data, y_data, idxs_phys)
            grads = tape.gradient(loss, pinn.trainable_variables)
            optimizer.apply_gradients(zip(grads, pinn.trainable_variables))

            if epoch % 50 == 0:
                print(f'PINN Epoch {epoch}: loss={loss.numpy():.6f}, data={d_loss.numpy():.6f}, phys={p_loss.numpy():.6f}')

        # L-BFGS stage using tensorflow-probability if available
        # Attempt to run L-BFGS via tensorflow-probability; log and catch exceptions for diagnostics
        try:
            import tensorflow_probability as tfp
            logging.info('tensorflow-probability import OK, version=%s', getattr(tfp, '__version__', 'unknown'))
        except Exception as e:
            logging.info('tensorflow-probability import failed: %s; skipping L-BFGS', e)
            tfp = None

        if tfp is not None:
            logging.info('Starting PINN L-BFGS fine-tuning...')
            # Flatten trainable variables
            trainable_variables = pinn.trainable_variables

            def pack_vars():
                return tf.concat([tf.reshape(v, [-1]) for v in trainable_variables], axis=0)

            def unpack_vars(vec):
                out = []
                idx = 0
                for v in trainable_variables:
                    shape = v.shape
                    size = tf.reduce_prod(shape)
                    part = vec[idx: idx + size]
                    out.append(tf.reshape(part, shape))
                    idx += size
                return out

            def value_and_grad(x_vec):
                # x_vec is tf.Tensor (flattened trainable variables)
                vars_set = unpack_vars(x_vec)
                # assign values to the model variables
                for v, new in zip(trainable_variables, vars_set):
                    v.assign(new)
                # compute scalar loss on full supervised set (using a collocation sample)
                idxs_phys = sample_collocation(collocation_n)
                loss, _, _, _ = pinn_loss_fn(supervised_times, data[supervised_times], idxs_phys)
                # compute gradients w.r.t. trainable variables
                with tf.GradientTape() as tape:
                    # re-evaluate loss under tape to get proper gradients
                    loss_t, _, _, _ = pinn_loss_fn(supervised_times, data[supervised_times], idxs_phys)
                grads = tape.gradient(loss_t, trainable_variables)
                grads_flat = tf.concat([tf.reshape(g, [-1]) for g in grads], axis=0)
                return loss, grads_flat

            init_vars = pack_vars()
            # Ensure initial_position is float64 if tfp expects it
            try:
                init_vars = tf.cast(init_vars, dtype=tf.float64)
            except Exception:
                pass

            try:
                value_and_grad_fn = lambda x: tfp.math.value_and_grad(lambda v: value_and_grad(v))(x)
                results = tfp.optimizer.lbfgs_minimize(value_and_grad_fn, initial_position=init_vars, max_iterations=args.pinn_lbfgs_iters)
                logging.info('L-BFGS finished: %s', results)

                # save pinn weights after L-BFGS
                pinn_ckpt = os.path.join(args.log_dir, f'pinn_lbfgs_weights_{ts}.h5')
                try:
                    pinn.save_weights(pinn_ckpt)
                    logging.info('Saved PINN weights to %s', pinn_ckpt)
                except Exception as e:
                    logging.warning('Failed to save PINN weights: %s', e)
            except Exception as e:
                logging.exception('L-BFGS optimization failed: %s', e)

        # PINN 预测: 使用模型预测未来
        def pinn_predict(start_idx, steps):
            seq_idx = np.arange(start_idx, start_idx + steps)
            inp = make_pinn_inputs(seq_idx)
            pred = pinn(tf.convert_to_tensor(inp, dtype=tf.float32)).numpy()
            # 反归一化
            return pred * data_std + data_mean

        pinn_preds = pinn_predict(len(data) - args.predict_steps, args.predict_steps)
        print('PINN predicted future (inverse-transformed):')
        print(pinn_preds)


# --------------------------
# 交互式遥感影像查看器（可被其它脚本或交互式会话调用）
# 使用方法示例：
#   from seaice import interactive_viewer
#   interactive_viewer(nc_dir='.', varname=None)
# 要求：建议安装 xarray (pip install xarray netcdf4) 和 matplotlib
# --------------------------
def interactive_viewer(nc_dir='.', varname=None, cmap='viridis', interval=500):
    """
    交互式查看目录下按时间排列的 .nc 影像文件。
    - nc_dir: 包含 .nc 文件的目录
    - varname: 指定要显示的数据变量名（若为 None，会自动选择第一个二维变量）
    - cmap: matplotlib colormap
    - interval: 播放时两帧之间的毫秒间隔
    """
    import os
    import re
    try:
        import xarray as xr
    except Exception as e:
        raise ImportError('xarray is required for interactive viewer. pip install xarray netcdf4') from e
    from matplotlib.widgets import Slider, Button, TextBox

    # 列出目录下的 .nc 文件并排序
    files = [f for f in os.listdir(nc_dir) if f.lower().endswith('.nc')]
    if not files:
        raise FileNotFoundError(f'No .nc files found in {nc_dir}')
    files.sort()

    # 尝试从文件名中提取日期标识（YYYYMMDD），如果失败，则使用文件名
    dates = []
    date_re = re.compile(r'(\d{8})')
    for fn in files:
        m = date_re.search(fn)
        dates.append(m.group(1) if m else fn)

    filepaths = [os.path.join(nc_dir, f) for f in files]

    cache = {}

    def choose_variable(ds, preferred=None):
        # 选择第一个二维变量，或使用用户提供的 varname
        if preferred and preferred in ds.data_vars:
            return preferred
        for name, var in ds.data_vars.items():
            if getattr(var, 'ndim', None) == 2 or len(var.dims) == 2:
                return name
        # fallback: first data var
        return list(ds.data_vars.keys())[0]

    def load_image(idx):
        if idx in cache:
            return cache[idx]
        path = filepaths[idx]
        ds = xr.open_dataset(path)
        sel_var = varname or choose_variable(ds)
        da = ds[sel_var]
        # 如果有额外维度（例如 time, level），挑出二维切片
        if da.ndim > 2:
            # 尝试找到最后两个维度作为二维网格
            # 先 squeeze 再取第一个切片
            da_s = da.squeeze()
            while da_s.ndim > 2:
                da_s = da_s.isel({da_s.dims[0]: 0})
            arr = da_s.values
        else:
            arr = da.values
        # mask inf/nan
        import numpy as _np
        arr = _np.array(arr, dtype=float)
        arr[~_np.isfinite(arr)] = _np.nan
        # cache and return
        cache[idx] = (arr, sel_var)
        return cache[idx]

    # 预加载第一帧以确定色标
    arr0, var0 = load_image(0)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(arr0, origin='upper', cmap=cmap)
    cbar = fig.colorbar(im, ax=ax)
    ax.set_title(f'{dates[0]}  {var0}')

    axcolor = 'lightgoldenrodyellow'
    ax_slider = plt.axes([0.12, 0.02, 0.6, 0.03], facecolor=axcolor)
    slider = Slider(ax_slider, 'Index', 0, len(files) - 1, valinit=0, valstep=1)

    ax_prev = plt.axes([0.75, 0.02, 0.06, 0.03])
    ax_next = plt.axes([0.82, 0.02, 0.06, 0.03])
    ax_play = plt.axes([0.89, 0.02, 0.06, 0.03])
    btn_prev = Button(ax_prev, 'Prev')
    btn_next = Button(ax_next, 'Next')
    btn_play = Button(ax_play, 'Play')

    axbox = plt.axes([0.12, 0.06, 0.2, 0.03])
    textbox = TextBox(axbox, 'Jump (YYYYMMDD)', initial='')

    playing = {'state': False}
    timer = fig.canvas.new_timer(interval=interval)

    def update_frame(idx):
        arr, var = load_image(int(idx))
        im.set_data(arr)
        # 如果数据范围差异较大，更新vmin/vmax以便显示
        finite = arr[np.isfinite(arr)]
        if finite.size > 0:
            im.set_clim(finite.min(), finite.max())
        ax.set_title(f'{dates[int(idx)]}  {var}')
        fig.canvas.draw_idle()

    def on_slider(val):
        update_frame(val)

    def on_prev(event):
        val = int(slider.val)
        val = max(0, val - 1)
        slider.set_val(val)

    def on_next(event):
        val = int(slider.val)
        val = min(len(files) - 1, val + 1)
        slider.set_val(val)

    def on_play(event):
        if not playing['state']:
            playing['state'] = True
            btn_play.label.set_text('Pause')
            timer.start()
        else:
            playing['state'] = False
            btn_play.label.set_text('Play')
            timer.stop()

    def timer_step():
        if not playing['state']:
            return
        val = int(slider.val)
        val = (val + 1) % len(files)
        slider.set_val(val)

    def on_text(text):
        s = text.strip()
        if not s:
            return
        # 查找符合的日期或文件名
        try:
            idx = dates.index(s)
        except ValueError:
            # 尝试找到包含该子串的文件名
            matches = [i for i, fn in enumerate(files) if s in fn]
            if matches:
                idx = matches[0]
            else:
                print(f'No matching date or filename for "{s}"')
                return
        slider.set_val(idx)

    # 连接事件
    slider.on_changed(on_slider)
    btn_prev.on_clicked(on_prev)
    btn_next.on_clicked(on_next)
    btn_play.on_clicked(on_play)
    textbox.on_submit(on_text)

    # timer 回调
    timer.add_callback(timer_step)

    plt.show()