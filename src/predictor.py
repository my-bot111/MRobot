"""
预测模型模块 - 使用机器学习预测股票走势
支持多种模型：sklearn（默认）、xgboost（可选）、transformer（深度学习）
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
from pathlib import Path
from loguru import logger
import warnings
warnings.filterwarnings('ignore')

# 尝试导入xgboost，如果失败则使用sklearn
try:
    import xgboost as xgb
    HAS_XGBOOST = True
    logger.info("XGBoost可用，将使用XGBoost模型")
except ImportError:
    HAS_XGBOOST = False
    logger.info("XGBoost不可用，将使用sklearn模型")

# 导入Transformer
try:
    from src.transformer_predictor_v2 import TransformerPredictor, HAS_PYTORCH
except ImportError:
    try:
        from src.transformer_predictor import TransformerPredictor, HAS_PYTORCH
    except ImportError:
        HAS_PYTORCH = False
        TransformerPredictor = None
        logger.warning("Transformer模块不可用，Transformer模型将不可用")


class StockPredictor:
    """股票预测器"""

    def __init__(self, model_dir="models", model_type="sklearn"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()

        # 特征列
        self.feature_columns = None

        # Transformer模型实例
        self.transformer_model = None

        # 选择模型类型
        if model_type == "xgboost" and HAS_XGBOOST:
            self.use_xgboost = True
            self.use_transformer = False
        elif model_type == "transformer" and HAS_PYTORCH:
            self.use_xgboost = False
            self.use_transformer = True
        else:
            self.use_xgboost = False
            self.use_transformer = False

    def prepare_features(self, df, lookback=10):
        """
        准备特征数据

        Args:
            df: 包含技术指标的DataFrame
            lookback: 回看天数

        Returns:
            DataFrame: 特征数据
        """
        if df is None or df.empty or len(df) < lookback + 5:
            return None

        features_df = df.copy()

        # 1. 价格变化特征（添加安全检查）
        close_safe = features_df['close'].replace(0, np.nan)
        features_df['price_change_1d'] = close_safe.pct_change(1).replace([np.inf, -np.inf], 0)
        features_df['price_change_3d'] = close_safe.pct_change(3).replace([np.inf, -np.inf], 0)
        features_df['price_change_5d'] = close_safe.pct_change(5).replace([np.inf, -np.inf], 0)

        # 2. 技术指标特征（简化版，只使用原始指标）
        # 不使用pct_change和rolling，避免inf问题
        indicator_cols = [
            'RSI6', 'RSI12', 'RSI24',
            'K', 'D', 'J',
            'MACD', 'MACD_HIST',
            'ATR',
            'CCI',
            'WR10', 'WR6',
            'BOLL_WIDTH',
            'VOL_RATIO'
        ]

        # 只使用原始技术指标值，不进行派生计算
        for col in indicator_cols:
            if col in features_df.columns:
                # 填充NaN为0
                features_df[col] = features_df[col].fillna(0)

        # 3. 均线相对位置（添加安全检查）
        if 'MA5' in features_df.columns and 'MA20' in features_df.columns:
            # 避免除零
            ma20_safe = features_df['MA20'].replace(0, np.nan)
            features_df['ma_cross'] = features_df['MA5'] / ma20_safe
            features_df['price_vs_ma5'] = features_df['close'] / features_df['MA5']
            features_df['price_vs_ma20'] = features_df['close'] / ma20_safe

        if 'MA60' in features_df.columns:
            ma60_safe = features_df['MA60'].replace(0, np.nan)
            features_df['price_vs_ma60'] = features_df['close'] / ma60_safe

        # 4. 动量特征（添加安全检查）
        close_shifted_3 = features_df['close'].shift(3)
        close_shifted_5 = features_df['close'].shift(5)
        close_shifted_3_safe = close_shifted_3.replace(0, np.nan)
        close_shifted_5_safe = close_shifted_5.replace(0, np.nan)
        
        features_df['momentum_3'] = features_df['close'] / close_shifted_3_safe - 1
        features_df['momentum_5'] = features_df['close'] / close_shifted_5_safe - 1

        # 5. 波动率（添加安全检查）
        high_low_diff = (features_df['high'] - features_df['low']).replace(0, np.nan)
        features_df['volatility'] = high_low_diff / features_df['low'].replace(0, 1)
        features_df['volatility_ma5'] = features_df['volatility'].rolling(5).mean()

        # 6. 成交量特征（添加安全检查）
        if 'volume' in features_df.columns:
            volume_ma5 = features_df['volume'].rolling(5).mean()
            volume_ma5_safe = volume_ma5.replace(0, np.nan)
            features_df['volume_change'] = features_df['volume'].pct_change()
            features_df['volume_ratio_ma5'] = features_df['volume'] / volume_ma5_safe

        # 7. 布林带位置（添加安全检查）
        if all(col in features_df.columns for col in ['BOLL_UPPER', 'BOLL_LOWER', 'BOLL_MIDDLE']):
            boll_width = (features_df['BOLL_UPPER'] - features_df['BOLL_LOWER']).replace(0, np.nan)
            features_df['boll_position'] = (
                (features_df['close'] - features_df['BOLL_LOWER']) / boll_width
            )

        # 8. 价格位置（相对高低点）（添加安全检查）
        if all(col in features_df.columns for col in ['high', 'low']):
            high_low_diff = (features_df['high'] - features_df['low']).replace(0, np.nan)
            features_df['high_low_position'] = (
                (features_df['close'] - features_df['low']) / high_low_diff
            )

        # 9. 滚动特征（过去N天的统计）
        for window in [3, 5, 10]:
            features_df[f'close_ma{window}'] = features_df['close'].rolling(window=window).mean()
            features_df[f'close_std{window}'] = features_df['close'].rolling(window=window).std()

        # 10. 标签（次日涨跌）
        features_df['target'] = (features_df['close'].shift(-1) > features_df['close']).astype(int)

        # 删除包含NaN的行
        features_df = features_df.dropna()

        return features_df

    def create_model(self):
        """创建模型"""
        if self.use_xgboost:
            # XGBoost模型
            logger.info("创建XGBoost模型")
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                eval_metric='logloss'
            )
        elif self.use_transformer:
            # Transformer模型（在train方法中创建，需要知道输入维度）
            logger.info("将在训练时创建Transformer模型")
            self.model = None
        else:
            # 使用sklearn的GradientBoosting
            logger.info("创建sklearn GradientBoosting模型")
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                random_state=42
            )

        return self.model

    def train(self, df, lookback_days=30, test_size=0.2):
        """
        训练模型

        Args:
            df: 包含OHLCV和技术指标的数据
            lookback_days: 训练数据回看天数
            test_size: 测试集比例

        Returns:
            dict: 训练结果
        """
        # 准备特征
        features_df = self.prepare_features(df)
        if features_df is None:
            return {
                'error': '数据不足',
                'message': f'需要至少{lookback_days + 5}天数据'
            }

        # 选择特征列（简化版）
        self.feature_columns = [
            # 价格变化特征
            'price_change_1d', 'price_change_3d', 'price_change_5d',
            # 技术指标（原始值）
            'RSI6', 'RSI12', 'RSI24',
            'K', 'D', 'J',
            'MACD', 'MACD_HIST',
            'ATR',
            'CCI',
            'WR10', 'WR6',
            # 动量
            'momentum_3', 'momentum_5',
            # 波动率
            'volatility', 'volatility_ma5',
            # 成交量
            'volume_change', 'volume_ratio_ma5',
            # 布林带位置
            'boll_position',
            # 价格位置
            'high_low_position'
        ]

        # 过滤存在的列
        feature_cols = [col for col in self.feature_columns if col in features_df.columns]

        if len(feature_cols) < 5:
            return {
                'error': '特征不足',
                'message': f'只有{len(feature_cols)}个特征，至少需要5个'
            }

        logger.info(f"使用{len(feature_cols)}个特征进行训练")

        # 准备训练数据
        X = features_df[feature_cols].values
        y = features_df['target'].values

        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, shuffle=False
        )

        # 标准化特征
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # 创建并训练模型
        self.create_model()

        # Transformer模型训练
        if self.use_transformer:
            logger.info("使用Transformer模型训练...（增强版：参数x10）")

            # 创建Transformer模型（增强版）
            self.transformer_model = TransformerPredictor(
                input_dim=len(feature_cols),
                d_model=256,        # 4倍（64→256）
                nhead=8,            # 2倍（4→8）
                num_layers=4,        # 2倍（2→4）
                dim_feedforward=1024,# 4倍（256→1024）
                dropout=0.3,         # 增强（0.1→0.3）
                lr=0.001,
                weight_decay=0.01,   # 新增：L2正则
                batch_size=32,
                epochs=50,
                sequence_length=10,
                use_label_smoothing=True,  # 新增：Label Smoothing
                label_smoothing=0.1
            )

            # 训练Transformer
            try:
                train_result = self.transformer_model.train(
                    X_train_scaled,
                    y_train,
                    X_val=X_test_scaled,
                    y_val=y_test,
                    verbose=False
                )

                logger.info(f"Transformer训练完成，最终准确率: {train_result['final_train_acc']:.4f}")
                if train_result['final_val_acc']:
                    logger.info(f"验证准确率: {train_result['final_val_acc']:.4f}")

                return {
                    'accuracy': train_result['final_train_acc'],
                    'cv_mean': train_result['final_train_acc'],
                    'final_val_acc': train_result.get('final_val_acc'),
                    'feature_count': len(feature_cols),
                    'model_type': 'transformer_v2'
                }
            except Exception as e:
                logger.error(f"Transformer训练失败: {e}")
                return {
                    'error': '训练失败',
                    'message': str(e)
                }
        else:
            # 传统ML模型训练
            logger.info("开始训练...")
            self.model.fit(X_train_scaled, y_train)
            logger.info("训练完成")

            # 评估模型
            y_pred = self.model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)

            # 交叉验证
            cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5)
            cv_mean = cv_scores.mean()

            logger.info(f"准确率: {accuracy:.4f}")
            logger.info(f"交叉验证均值: {cv_mean:.4f}")

            return {
                'accuracy': accuracy,
                'cv_mean': cv_mean,
                'feature_count': len(feature_cols),
                'model_type': 'xgboost' if self.use_xgboost else 'sklearn'
            }

    def predict(self, df):
        """
        预测股票走势

        Args:
            df: 包含OHLCV和技术指标的数据

        Returns:
            dict: 预测结果
        """
        if self.model is None and self.transformer_model is None:
            return {
                'error': '模型未训练',
                'message': '请先训练模型'
            }

        # 准备特征
        features_df = self.prepare_features(df)
        if features_df is None or len(features_df) == 0:
            return {
                'error': '数据不足',
                'message': '无法提取特征'
            }

        # 过滤存在的列
        feature_cols = [col for col in self.feature_columns if col in features_df.columns]

        if len(feature_cols) == 0:
            return {
                'error': '特征缺失',
                'message': '特征数据不完整'
            }

        X = features_df[feature_cols].values

        # Transformer预测
        if self.use_transformer and self.transformer_model:
            try:
                X_scaled = self.scaler.transform(X)
                result = self.transformer_model.predict_with_confidence(X_scaled)
                logger.info(f"Transformer预测: {result['prediction']}, 置信度: {result['confidence']:.2%}")
                return result
            except Exception as e:
                logger.error(f"Transformer预测失败: {e}")
                return {
                    'error': '预测失败',
                    'message': str(e)
                }
        else:
            # 传统ML模型预测
            # 使用最后一行数据
            last_row = features_df.iloc[-1:]

            X = last_row[feature_cols].values
            X_scaled = self.scaler.transform(X)

            # 预测
            prediction = self.model.predict(X_scaled)[0]
            proba = self.model.predict_proba(X_scaled)[0]

            return {
                'prediction': 'up' if prediction == 1 else 'down',
                'confidence': proba[1],
                'signal': 'buy' if prediction == 1 and proba[1] > 0.6 else 'hold'
            }

    def save_model(self, stock_code):
        """保存模型"""
        if self.use_transformer and self.transformer_model:
            # Transformer模型
            model_path = self.model_dir / f"{stock_code}_transformer.pth"
            self.transformer_model.save(str(model_path))
            logger.info(f"Transformer模型已保存: {model_path}")
        elif self.model is not None:
            # 传统ML模型
            model_path = self.model_dir / f"{stock_code}_model.pkl"
            scaler_path = self.model_dir / f"{stock_code}_scaler.pkl"

            joblib.dump(self.model, model_path)
            joblib.dump(self.scaler, scaler_path)

            logger.info(f"模型已保存: {model_path}")
        else:
            logger.warning(f"无法保存模型{stock_code}，模型未初始化")
            return False

        return True

    def load_model(self, stock_code):
        """加载模型"""
        # 尝试加载Transformer模型
        transformer_path = self.model_dir / f"{stock_code}_transformer.pth"
        if transformer_path.exists():
            try:
                self.transformer_model = TransformerPredictor.load(str(transformer_path))
                self.model = None
                self.use_transformer = True
                logger.info(f"Transformer模型已加载: {stock_code}")
                return True
            except Exception as e:
                logger.warning(f"加载Transformer模型失败: {e}")

        # 尝试加载传统ML模型
        model_path = self.model_dir / f"{stock_code}_model.pkl"
        scaler_path = self.model_dir / f"{stock_code}_scaler.pkl"

        if not model_path.exists() or not scaler_path.exists():
            logger.warning(f"模型文件不存在: {model_path}")
            return False

        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)

            # 重新加载特征列
            meta_path = self.model_dir / f"{stock_code}_features.pkl"
            if meta_path.exists():
                self.feature_columns = joblib.load(meta_path)

            self.use_transformer = False
            logger.info(f"模型已加载: {stock_code}")
            return True
        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            return False


if __name__ == "__main__":
    # 测试代码
    import sys
    sys.path.append('..')
    from data_fetcher import DataFetcher

    fetcher = DataFetcher()
    df = fetcher.get_stock_history("600519", lookback_days=365)

    if df is not None:
        # 计算技术指标
        from indicators import TechnicalIndicators
        df = TechnicalIndicators.calculate_all(df)

        print("=" * 50)
        print("训练模型...")
        print("=" * 50)

        predictor = StockPredictor(model_type="sklearn")
        result = predictor.train(df)

        if 'error' not in result:
            print(f"✓ 模型类型: {result['model_type']}")
            print(f"✓ 准确率: {result['accuracy']:.2%}")
            print(f"✓ 交叉验证: {result['cv_mean']:.2%}")
            print(f"✓ 特征数: {result['feature_count']}")

            # 保存模型
            predictor.save_model("600519")

            # 测试预测
            print("\n" + "=" * 50)
            print("测试预测...")
            prediction = predictor.predict(df)

            if 'error' not in prediction:
                print(f"✓ 预测: {prediction['prediction']}")
                print(f"✓ 置信度: {prediction['confidence']:.2%}")
                print(f"✓ 信号: {prediction['signal']}")
