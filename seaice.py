import numpy as np
import matplotlib.pyplot as plt


if __name__ == '__main__':
    """
    从目录读取近两年的遥感 .nc 文件，提取漂移相关特征（优先使用 u/v 分量，
    否则通过影像质心估算漂移中心），构建时间序列，训练 LSTM 并预测未来若干步。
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

    def pinn_physics_loss(y_pred, y_true, physics_residual, pinn_weight=0.5):
        """
        PINN复合损失函数：结合数据驱动损失和物理约束损失
        
        参数:
        - y_pred: 模型预测值
        - y_true: 真实值
        - physics_residual: 物理方程残差（从PINN计算得到）
        - pinn_weight: PINN物理损失权重 (0-1)，默认0.5表示数据损失和物理损失各占50%
        
        损失函数设计原理:
        1. 数据驱动损失 (1-pinn_weight): 使用欧几里得距离衡量预测与真实值的差距
           - 原因：直接最小化预测误差，确保模型拟合训练数据
           - L2范数形式：||y_pred - y_true||^2
        
        2. 物理约束损失 (pinn_weight): 强制模型输出满足物理方程
           - 原因：海冰运动满足动量守恒、冰密集度守恒等物理定律
           - 残差形式：||physics_equation(pred)||^2
           - 物理方程包括：
             * 运动方程: m*du/dt = τ_air + τ_ocean - C*u - f*u
             * 冰密集度守恒: dA/dt = -∇·(u*A) + S
             * 冰厚变化: dh/dt = 产生 - 融化
        
        总损失 = (1-pinn_weight) * data_loss + pinn_weight * physics_loss
        
        这样设计的好处:
        - 保证数据拟合能力的同时，引入物理先验知识
        - 物理约束可以减少过拟合，提高泛化能力
        - 即使数据不足，也能通过物理方程进行合理预测
        """
        # 数据驱动损失 (L2距离)
        data_loss = K.sum(K.square(y_pred - y_true), axis=-1)
        
        # 物理约束损失 (物理方程残差)
        physics_loss = K.sum(K.square(physics_residual), axis=-1)
        
        # 加权复合损失
        combined_loss = (1 - pinn_weight) * data_loss + pinn_weight * physics_loss
        
        return combined_loss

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

    def build_dataset_from_dir(nc_dir, days=730, preferred_var=None, target_lat=None, target_lon=None):
        """
        构建数据集

        参数:
            nc_dir: nc文件目录
            days: 使用最近几天的数据
            preferred_var: 优先使用的变量
            target_lat: 目标纬度 (可选)
            target_lon: 目标经度 (可选)

        返回:
            feats: 特征数组 (N, 4) - [u, v, A, h]
            dates: 对应的日期
        """
        files = get_recent_files(nc_dir, days=days)
        import os as _os
        if not files:
            raise FileNotFoundError(f'No .nc files found in {nc_dir} (checked { _os.path.abspath(nc_dir) })')
        # 检查是否存在真实的 u,v,A,h 字段（用于后续替换为真实数据）
        import xarray as xr
        sample = safe_open_dataset(files[0])
        if sample is None:
            raise RuntimeError(f'Unable to open sample file: {files[0]}')
        varnames = list(sample.data_vars.keys())
        sample.close()

        # 如果指定了经纬度，尝试提取指定点的数据
        if target_lat is not None and target_lon is not None:
            print(f"\n正在提取经度 {target_lon}, 纬度 {target_lat} 的数据...")
            sample = safe_open_dataset(files[0])
            if sample is not None:
                lat_idx, lon_idx = get_lat_lon_indices(sample, target_lat, target_lon)
                sample.close()
                if lat_idx is not None and lon_idx is not None:
                    print(f"  找到网格索引: lat_idx={lat_idx}, lon_idx={lon_idx}")

                    # 检查是否存在 u,v,A,h
                    if all(v in varnames for v in ('u', 'v', 'A', 'h')):
                        feats = []
                        dates = []
                        for fp in files:
                            ds = safe_open_dataset(fp)
                            if ds is None:
                                continue
                            try:
                                vals = extract_point_data(ds, lat_idx, lon_idx, ['u', 'v', 'A', 'h'])
                                if all(np.isfinite(v) for v in vals):
                                    feats.append(vals)
                                    dates.append(parse_date_from_filename(fp) or fp)
                            except Exception:
                                pass
                            finally:
                                ds.close()
                        if feats:
                            feats = np.vstack(feats)
                            valid = np.isfinite(feats).all(axis=1)
                            print(f"  成功提取 {np.sum(valid)} 个时间点的数据")
                            return feats[valid], np.array(dates)[valid]
                        else:
                            print("  提取指定点数据失败，将使用空间平均值")

        # 如果数据中包含 u,v,A,h，则直接提取它们的空间平均值作为特征（用于快速验证流程）
        if all(v in varnames for v in ('u', 'v', 'A', 'h')):
            feats = []
            dates = []
            for fp in files:
                ds = safe_open_dataset(fp)
                if ds is None:
                    continue
                # TODO (REAL DATA INSERTION POINT): 在此处将均值替换为完整网格字段的读取与处理
                try:
                    u_mean = np.nanmean(ds['u'].values)
                    v_mean = np.nanmean(ds['v'].values)
                    A_mean = np.nanmean(ds['A'].values)
                    h_mean = np.nanmean(ds['h'].values)
                except Exception:
                    ds.close()
                    continue
                feats.append(np.array([u_mean, v_mean, A_mean, h_mean]))
                dates.append(parse_date_from_filename(fp) or fp)
                ds.close()
            feats = np.vstack(feats)
            valid = np.isfinite(feats).all(axis=1)
            return feats[valid], np.array(dates)[valid]

        # 否则，使用伪标签生成器从可用的二维变量（例如雪深）生成伪 u,v,A,h，用于验证模型结构
        print('Real u/v/A/h not found in files; generating pseudo-labels from available scalar fields (e.g., Snow_Depth).')
        return generate_pseudo_labels(files)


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

    parser = argparse.ArgumentParser(description='Sea ice drift prediction from .nc files')
    parser.add_argument('--nc_dir', default='E:/recurrent/AdaSA_Arctic_Snow_Depth_Product_v1/AdaSA_Snow_Depth_Data', help='Directory containing .nc files')
    parser.add_argument('--varname', default=None, help='Preferred variable name (optional)')
    parser.add_argument('--look_back', type=int, default=12)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--predict_steps', type=int, default=7, help='How many future steps to predict')
    parser.add_argument('--pinn_weight', type=float, default=0.5, help='Weight of PINN physics loss in total training loss (0-1)')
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
    history_days = 730  # 默认使用近两年数据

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

    logging.info('Loading recent files and extracting features...')
    data, dates = build_dataset_from_dir(args.nc_dir, days=history_days, preferred_var=args.varname,
                                          target_lat=target_lat, target_lon=target_lon)
    if len(data) < args.look_back + 2:
        raise RuntimeError('Not enough valid time steps after preprocessing')

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)

    X, y = create_sequences(scaled, look_back=args.look_back)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    logging.info(f'Dataset shapes: X={X.shape}, y={y.shape}, train={X_train.shape}')

    model = Sequential()
    model.add(LSTM(64, return_sequences=True, input_shape=(args.look_back, X.shape[-1])))
    model.add(Dropout(0.3))
    model.add(LSTM(32, return_sequences=False))
    model.add(Dropout(0.3))
    model.add(Dense(y.shape[-1]))
    model.compile(optimizer='adam', loss=euclidean_distance_loss, metrics=['mae'])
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

    # 预测并递归预测未来若干步
    last_seq = scaled[-args.look_back:]
    preds = []
    seq = last_seq.copy()
    for _ in range(predict_steps):
        inp = seq.reshape(1, seq.shape[0], seq.shape[1])
        p = model.predict(inp)[0]
        preds.append(p)
        seq = np.vstack([seq[1:], p])

    preds_inv = scaler.inverse_transform(np.vstack(preds))
    logging.info('Predicted future (inverse-transformed):')
    logging.info(str(preds_inv))

    # --- 生成预测日期 ---
    # 尝试从最后一个已知日期推算
    last_date_str = dates[-1] if len(dates) > 0 else None
    dates_pred = []
    if last_date_str and len(last_date_str) == 8 and last_date_str.isdigit():
        # 尝试解析为日期
        try:
            last_date = datetime.strptime(last_date_str, '%Y%m%d')
            for i in range(predict_steps):
                pred_date = last_date + timedelta(days=i+1)
                dates_pred.append(pred_date.strftime('%Y%m%d'))
        except Exception:
            # 如果解析失败，使用序号
            dates_pred = [f"Day_{i+1}" for i in range(predict_steps)]
    else:
        # 使用序号
        dates_pred = [f"Day_{i+1}" for i in range(predict_steps)]

    # --- 打印格式化的预测结果 ---
    if target_lat is not None and target_lon is not None:
        print_prediction_result(preds_inv, dates_pred, target_lon, target_lat)
    else:
        # 默认输出
        print("\n" + "="*50)
        print("预测结果（区域平均）")
        print("="*50)
        for i, (pred, date) in enumerate(zip(preds_inv, dates_pred)):
            print(f"{date}: u={pred[0]:.6f}, v={pred[1]:.6f}, A={pred[2]:.4f}, h={pred[3]:.4f}")

    # --- 新增：导出 JSON 用于前端可视化 ---
    import json
    import os

    # 构造历史 + 预测路径（确保维度 >=2）
    history_points = data[-200:].tolist()  # 最近200个历史点
    predicted_points = preds_inv.tolist()   # 预测点

    # 转换为 {x, y} 格式（假设第0列是 u/x，第1列是 v/y）
    def to_xy_list(arr):
        return [{"x": float(pt[0]), "y": float(pt[1])} for pt in arr if len(pt) >= 2]

    json_output = {
        "history": to_xy_list(history_points),
        "predicted": to_xy_list(predicted_points),
        "meta": {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "look_back": args.look_back,
            "predict_steps": predict_steps,
            "target_lon": target_lon,
            "target_lat": target_lat,
            "prediction_dates": dates_pred
        }
    }

    json_path = os.path.join(args.log_dir, f'drift_data_{ts}.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_output, f, indent=2)

    logging.info(f'Visualization data exported to: {json_path}')

    # 可视化历史与预测（仅针对 2D 特征）
    if data.shape[1] >= 2:
        plt.figure(figsize=(8, 6))
        # 画历史末尾 100 点
        hist = data[-200:]
        plt.plot(hist[:, 0], hist[:, 1], '-o', label='History')
        last = hist[-1]
        plt.plot([last[0]] + list(preds_inv[:, 0]), [last[1]] + list(preds_inv[:, 1]), '-xr', label='Predicted')
        plt.legend()
        plt.title('Sea Ice Drift: history and predicted steps')
        plt.xlabel('X (or mean U)')
        plt.ylabel('Y (or mean V)')
        if args.no_plot:
            # save figure to log dir instead of showing
            fig_path = os.path.join(args.log_dir, f'prediction_{ts}.png')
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

# ... [前面已有代码] ...

# 写入带时间戳的文件
json_path = os.path.join(args.log_dir, f'drift_data_{ts}.json')
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(json_output, f, indent=2)

logging.info(f'Visualization data exported to: {json_path}')

# === 新增：创建 latest.json 指向最新文件（跨平台）===
latest_json = os.path.join(args.log_dir, 'drift_data_latest.json')

# 方法：直接覆盖写入（最简单可靠，避免软链接权限问题）
try:
    with open(latest_json, 'w', encoding='utf-8') as f:
        json.dump(json_output, f, indent=2)
    logging.info(f'Latest visualization data updated: {latest_json}')
except Exception as e:
    logging.error(f'Failed to update latest.json: {e}')

# -------------------------
# PINN 部分 (强制执行)
# -------------------------
import tensorflow as tf

print('Building PINN model...')

class PINN(tf.keras.Model):
    def __init__(self, in_dim, out_dim, layers=args.pinn_layers, width=args.pinn_width):
        super().__init__()
        self.input_dim = in_dim
        self.out_dim = out_dim
        self.hidden = []
        for i in range(layers):
            self.hidden.append(tf.keras.layers.Dense(width, activation='tanh'))
        self.out_layer = tf.keras.layers.Dense(out_dim, activation=None)

    def call(self, x):
        h = x
        # 残差连接：每两层加跳连
        for i, layer in enumerate(self.hidden):
            h_old = h
            h = layer(h)
            if i % 2 == 1:
                # 若维度不匹配则投影
                if h_old.shape[-1] != h.shape[-1]:
                    h_old = tf.keras.layers.Dense(h.shape[-1])(h_old)
                h = h + h_old
        return self.out_layer(h)

# 无量纲化：使用训练数据均值与标准差
data_mean = data.mean(axis=0)
data_std = data.std(axis=0) + 1e-8

# TF 常量版本（在 @tf.function 中使用）
try:
    import tensorflow as _tf
    data_tf = _tf.constant(data, dtype=_tf.float32)
    data_mean_tf = _tf.constant(data_mean, dtype=_tf.float32)
    data_std_tf = _tf.constant(data_std, dtype=_tf.float32)
except Exception:
    data_tf = None
    data_mean_tf = None
    data_std_tf = None

def nd_scale(x):
    return (x - data_mean) / data_std

def nd_inverse(x):
    return x * data_std + data_mean

# 构建 PINN 的输入：时间索引标准化 + 强迫项 (观测 u,v 或 centroid)
# 我们将每帧的序号作为时间 t
times = np.arange(len(data)).astype(float)
t_mean, t_std = times.mean(), times.std() + 1e-8

def make_pinn_inputs(idxs):
    # idxs: array of integer time indices (numpy)
    tt = (idxs - t_mean) / t_std
    forcings = data[idxs]  # shape (N, feat)
    # 只使用 forcing（例如观测u,v或centroid）并将其无量纲化
    return np.column_stack([tt, (forcings - data_mean) / data_std])

pinn_in_dim = 1 + data.shape[1]
pinn_out_dim = data.shape[1]

pinn = PINN(pinn_in_dim, pinn_out_dim)

optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)

# 边界/初始条件：使用首帧位置
x0 = data[0]

# 采样 collocation 点
rng = np.random.default_rng(12345)

def sample_collocation(n):
    return rng.integers(0, len(data), size=n)

# ==================== 海冰动力学方程参数 ====================
# 海冰运动方程: m * du/dt = τ_air + τ_ocean - C * u
# 简化参数 (可根据实际数据调整)
ice_mass = 500.0  # 冰面质量 kg/m²
air_drag = 0.0012  # 空气拖曳系数
ocean_drag = 0.005  # 海洋拖曳系数
coriolis = 0.00014  # 科氏力参数 (f * u)
ice_strength = 25000.0  # 冰强度参数 N/m
# ============================================================

        @tf.function
        def pinn_loss_fn(idxs_data, y_data, idxs_phys):
            # supervised data loss
            # build inputs using TF ops when idxs are tensors
            if isinstance(idxs_data, (np.ndarray, list)):
                Xinp = tf.convert_to_tensor(make_pinn_inputs(np.array(idxs_data)), dtype=tf.float32)
            else:
                idxs_int = tf.cast(idxs_data, tf.int32)
                tt = (tf.cast(idxs_int, tf.float32) - tf.constant(t_mean, dtype=tf.float32)) / tf.constant(t_std, dtype=tf.float32)
                forcings = tf.gather(data_tf, idxs_int)
                normalized = (forcings - data_mean_tf) / data_std_tf
                Xinp = tf.concat([tf.expand_dims(tt, axis=1), normalized], axis=1)
            y_true = tf.convert_to_tensor((y_data - data_mean) / data_std, dtype=tf.float32)
            y_pred = pinn(Xinp)
            data_loss = tf.reduce_mean(tf.square(y_pred - y_true))

            # ================================================================
            # 海冰动力学物理约束 (Sea Ice Dynamics)
            # ================================================================
            # 1. 运动方程约束: m * du/dt = τ_air + τ_ocean - C * u - f*u
            # 2. 冰密集度守恒: dA/dt = -∇·(u*A) + S (源汇项)
            # 3. 冰厚变化: dh/dt = 产生 - 融化
            # ================================================================

            # 获取物理方程所需的输入
            if isinstance(idxs_phys, (np.ndarray, list)):
                Xphys = tf.convert_to_tensor(make_pinn_inputs(np.array(idxs_phys)), dtype=tf.float32)
            else:
                idxs_int = tf.cast(idxs_phys, tf.int32)
                tt_p = (tf.cast(idxs_int, tf.float32) - tf.constant(t_mean, dtype=tf.float32)) / tf.constant(t_std, dtype=tf.float32)
                forcings_p = tf.gather(data_tf, idxs_int)
                normalized_p = (forcings_p - data_mean_tf) / data_std_tf
                Xphys = tf.concat([tf.expand_dims(tt_p, axis=1), normalized_p], axis=1)

            # 计算模型输出的时间导数
            with tf.GradientTape() as tape2:
                tape2.watch(Xphys)
                y_phys = pinn(Xphys)
            y_phys_dt = tape2.gradient(y_phys, Xphys)[:, 0:pinn_out_dim]

            # 归一化后的时间步长
            dt_norm = t_std

            # ----- 物理约束1: 运动方程 (Ice Momentum Equation) -----
            # 简化的力平衡: du/dt ≈ (τ_air + τ_ocean - C*u - f*u) / m
            # 其中 u, v 分别为 y_phys 的第0和第1列
            # 假设风场强迫与当前速度成正比 (简化模型)
            u_pred = y_phys[:, 0]  # 归一化后的u
            v_pred = y_phys[:, 1]  # 归一化后的v
            du_dt = y_phys_dt[:, 0]
            dv_dt = y_phys_dt[:, 1]

            # 冰密集度 A (第2列)
            A_pred = y_phys[:, 2]

            # 归一化参数
            u_scale = data_std[0] if data_std[0] > 0 else 1.0
            v_scale = data_std[1] if data_std[1] > 0 else 1.0

            # 简化的海冰运动方程残差 (归一化坐标系)
            # 假设外力强迫与冰密集度、风场相关
            # 阻力项: -C * u, 科氏力: f * u
            air_forcing = 0.05 * A_pred  # 简化的风场强迫
            ocean_forcing = 0.02 * A_pred  # 简化的海流强迫
            drag_coef = 0.01  # 拖曳系数
            coriolis_coef = 0.005  # 科氏力系数

            # 运动方程: du/dt = (air + ocean - drag*u - coriolis*v) / mass
            momentum_residual_u = du_dt - (air_forcing - drag_coef * u_pred - coriolis_coef * v_pred)
            momentum_residual_v = dv_dt - (ocean_forcing - drag_coef * v_pred + coriolis_coef * u_pred)

            # ----- 物理约束2: 冰密集度守恒 (Ice Concentration Conservation) -----
            # dA/dt + ∇·(uA) = S (源汇项)
            # 简化为: dA/dt ≈ -u * ∇A (平流项) + S
            dA_dt = y_phys_dt[:, 2]
            # 简化的冰密集度变化率约束 (假设趋于稳定或缓慢变化)
            A_source = 0.001 * (1.0 - A_pred)  # 简化的源项 (新冰形成)
            concentration_residual = dA_dt - A_source

            # ----- 物理约束3: 冰厚变化 (Ice Thickness Evolution) -----
            # dh/dt = F_thermodynamic - F_melt
            dh_dt = y_phys_dt[:, 3]
            # 简化的热力学变化率 (假设冰厚趋于平衡)
            h_pred = y_phys[:, 3]
            thickness_rate = 0.002 * (1.0 - h_pred)  # 简化的厚度变化
            thickness_residual = dh_dt - thickness_rate

            # 合并物理残差
            phys_residual = (
                tf.reduce_mean(tf.square(momentum_residual_u)) +
                tf.reduce_mean(tf.square(momentum_residual_v)) +
                0.5 * tf.reduce_mean(tf.square(concentration_residual)) +
                0.5 * tf.reduce_mean(tf.square(thickness_residual))
            )

            # ----- 边界条件/初始条件 -----
            X0 = tf.convert_to_tensor(make_pinn_inputs(np.array([0])), dtype=tf.float32)
            y0_pred = pinn(X0)
            y0_true = tf.convert_to_tensor((x0 - data_mean) / data_std, dtype=tf.float32)
            bc_loss = tf.reduce_mean(tf.square(y0_pred - y0_true))

            loss = data_loss + args.pinn_bc_scale * phys_residual + args.pinn_bc_scale * bc_loss
            return loss, data_loss, phys_residual, bc_loss

        # Adam training with adaptive collocation sampling
        n_data = len(X)  # supervised sequence count
        data_idxs = np.arange(len(y))  # y corresponds to sequences starting at look_back

        # map supervised idxs to absolute time indices (we predict next-step positions)
        supervised_times = np.arange(args.look_back, args.look_back + len(y))

        batch = 64
        collocation_n = args.pinn_collocation

        print('Starting PINN Adam training...')
        for epoch in range(args.pinn_adam_epochs):
            # sample supervised minibatch
            bidx = rng.integers(0, len(supervised_times), size=min(batch, len(supervised_times)))
            idxs_data = supervised_times[bidx]
            y_data = data[idxs_data]

            # sample collocation points (with adaptive weighting: here simple uniform + occasional reweight)
            if epoch % 10 == 0 and epoch > 0:
                # compute residuals at candidate points to prefer high-residual areas
                cand = np.arange(len(data))
                Xcand = make_pinn_inputs(cand)
                preds_cand = pinn(tf.convert_to_tensor(Xcand, dtype=tf.float32)).numpy()
                # approximate residual using finite diff
                cand_next = np.minimum(cand + 1, len(data) - 1)
                obs_v = (data[cand_next] - data[cand])
                res = np.mean((preds_cand * data_std + data_mean - data[cand]) - obs_v, axis=1)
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
                print(f'PINN Adam epoch {epoch}: loss={loss.numpy():.6f}, data={d_loss.numpy():.6f}, phys={p_loss.numpy():.6f}, bc={b_loss.numpy():.6f}')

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

        # PINN 预测: 递归使用模型
        def pinn_predict(start_idx, steps):
            seq_idx = np.arange(start_idx, start_idx + steps)
            inp = make_pinn_inputs(seq_idx)
            pred = pinn(tf.convert_to_tensor(inp, dtype=tf.float32)).numpy()
            return nd_inverse(pred)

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
        finite = arr[_np.isfinite(arr)]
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