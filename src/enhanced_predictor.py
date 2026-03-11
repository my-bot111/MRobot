"""
增强版预测模型模块 - 支持半年数据+1月周期预测+政策因素
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
from pathlib import Path
from loguru import logger
import warnings
warnings.filterwarnings('ignore')

# 导入政策分析器
from src.policy_analyzer import PolicyAnalyzer

# 尝试导入xgboost
try:
    import xgboost as xgb
    HAS_XGBOOST = True
    logger.info("XGBoost可用")
except ImportError:
    HAS_XGBOOST = False
    logger.info("XGBoost不可用")

# 导入Transformer
try:
    from src.transformer_predictor import TransformerPredictor, HAS_PYTORCH
except ImportError:
    HAS_PYTORCH = False
    TransformerPredictor = None
    logger.warning("Transformer模块不可用")


class EnhancedStockPredictor:
    """增强版股票预测器 - 支持半年输入+1月预测+政策因素"""

    def __init__(self, model_dir="models", model_type="transformer", include_policy=True):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.include_policy = include_policy

        # 特征列
        self.feature_columns = None

        # 政策分析器
        self.policy_analyzer = PolicyAnalyzer() if include_policy else None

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

        logger.info(f"增强版预测器初始化 - 模型类型: {model_type}, 政策因素: {include_policy}")

    def prepare_features(self, df, stock_code=None, stock_name=None, policy_impact=None):
        """
        准备特征数据（增强版：包含政策因素）

        Args:
            df: 包含技术指标的DataFrame
            stock_code: 股票代码（用于政策分析）
            stock_name: 股票名称（用于政策分析）
            policy_impact: 预先计算的政策影响（可选）

        Returns:
            DataFrame: 特征数据
        """
        if df is None or df.empty or len(df) < 200:  # 需要至少200天数据（180天回看+20天预测）
            return None

        features_df = df.copy()

        # 1. 价格变化特征
        close_safe = features_df['close'].replace(0, np.nan)
        features_df['price_change_1d'] = close_safe.pct_change(1).replace([np.inf, -np.inf], 0)
        features_df['price_change_3d'] = close_safe.pct_change(3).replace([np.inf, -np.inf], 0)
        features_df['price_change_5d'] = close_safe.pct_change(5).replace([np.inf, -np.inf], 0)
        features_df['price_change_10d'] = close_safe.pct_change(10).replace([np.inf, -np.inf], 0)
        features_df['price_change_20d'] = close_safe.pct_change(20).replace([np.inf, -np.inf], 0)  # 1个月变化

        # 2. 技术指标特征（原始值）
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

        for col in indicator_cols:
            if col in features_df.columns:
                features_df[col] = features_df[col].fillna(0)

        # 3. 均线相对位置（中长期）
        if 'MA5' in features_df.columns and 'MA20' in features_df.columns and 'MA60' in features_df.columns:
            ma20_safe = features_df['MA20'].replace(0, np.nan)
            ma60_safe = features_df['MA60'].replace(0, np.nan)
            features_df['ma_cross'] = features_df['MA5'] / ma20_safe
            features_df['price_vs_ma5'] = features_df['close'] / features_df['MA5']
            features_df['price_vs_ma20'] = features_df['close'] / ma20_safe
            features_df['price_vs_ma60'] = features_df['close'] / ma60_safe
            features_df['ma20_vs_ma60'] = ma20_safe / ma60_safe

        # 4. 中长期动量特征（1-3个月）
        close_shifted_10 = features_df['close'].shift(10)
        close_shifted_20 = features_df['close'].shift(20)
        close_shifted_60 = features_df['close'].shift(60)

        close_shifted_10_safe = close_shifted_10.replace(0, np.nan)
        close_shifted_20_safe = close_shifted_20.replace(0, np.nan)
        close_shifted_60_safe = close_shifted_60.replace(0, np.nan)

        features_df['momentum_10'] = features_df['close'] / close_shifted_10_safe - 1
        features_df['momentum_20'] = features_df['close'] / close_shifted_20_safe - 1  # 1个月动量
        features_df['momentum_60'] = features_df['close'] / close_shifted_60_safe - 1  # 3个月动量

        # 5. 中长期波动率
        high_low_diff = (features_df['high'] - features_df['low']).replace(0, np.nan)
        features_df['volatility'] = high_low_diff / features_df['low'].replace(0, 1)
        features_df['volatility_ma10'] = features_df['volatility'].rolling(10).mean()
        features_df['volatility_ma20'] = features_df['volatility'].rolling(20).mean()

        # 6. 成交量特征（中长期）
        if 'volume' in features_df.columns:
            volume_ma10 = features_df['volume'].rolling(10).mean()
            volume_ma20 = features_df['volume'].rolling(20).mean()
            volume_ma10_safe = volume_ma10.replace(0, np.nan)
            volume_ma20_safe = volume_ma20.replace(0, np.nan)

            features_df['volume_change'] = features_df['volume'].pct_change()
            features_df['volume_ratio_ma10'] = features_df['volume'] / volume_ma10_safe
            features_df['volume_ratio_ma20'] = features_df['volume'] / volume_ma20_safe

        # 7. 布林带位置
        if all(col in features_df.columns for col in ['BOLL_UPPER', 'BOLL_LOWER', 'BOLL_MIDDLE']):
            boll_width = (features_df['BOLL_UPPER'] - features_df['BOLL_LOWER']).replace(0, np.nan)
            features_df['boll_position'] = (
                (features_df['close'] - features_df['BOLL_LOWER']) / boll_width
            )

        # 8. 价格位置（相对近期高低点）
        if all(col in features_df.columns for col in ['high', 'low']):
            features_df['high_low_position_10'] = (
                features_df['close'] - features_df['low'].rolling(10).min()
            ) / (features_df['high'].rolling(10).max() - features_df['low'].rolling(10).min()).replace(0, np.nan)

            features_df['high_low_position_20'] = (
                features_df['close'] - features_df['low'].rolling(20).min()
            ) / (features_df['high'].rolling(20).max() - features_df['low'].rolling(20).min()).replace(0, np.nan)

        # 9. 中长期滚动特征
        for window in [10, 20, 60]:
            features_df[f'close_ma{window}'] = features_df['close'].rolling(window).mean()
            features_df[f'close_std{window}'] = features_df['close'].rolling(window).std()
            features_df[f'volume_ma{window}'] = features_df['volume'].rolling(window).mean() if 'volume' in features_df.columns else 0

        # 10. 政策因素特征（新增）
        if self.include_policy:
            if policy_impact is None and stock_code and stock_name:
                # 获取政策影响
                policy_impact = self.policy_analyzer.analyze_stock_policy_impact(stock_code, stock_name)

            if policy_impact and policy_impact.get('has_policy', False):
                # 添加政策特征
                features_df['policy_score'] = policy_impact['score']

                # 政策类型编码
                policy_type_map = {'利好': 1.0, '中性': 0.0, '利空': -1.0}
                features_df['policy_type'] = policy_type_map.get(policy_impact.get('type', '中性'), 0.0)

                # 政策数量
                features_df['policy_count'] = len(policy_impact.get('policies', []))
            else:
                # 无政策影响
                features_df['policy_score'] = 0.0
                features_df['policy_type'] = 0.0
                features_df['policy_count'] = 0

        # 11. 标签：1个月周期预测（20个交易日）
        # 目标：未来20天的累计涨幅是否超过3%
        if len(features_df) > 20:
            future_return_20d = features_df['close'].shift(-20) / features_df['close'] - 1
            features_df['target'] = (future_return_20d > 0.03).astype(int)  # 超过3%涨幅为正样本
        else:
            features_df['target'] = 0

        # 删除包含NaN的行
        features_df = features_df.dropna()

        logger.debug(f"准备特征完成，数据量: {len(features_df)}")

        return features_df

    def create_model(self):
        """创建模型"""
        if self.use_xgboost:
            logger.info("创建XGBoost模型")
            self.model = xgb.XGBClassifier(
                n_estimators=200,  # 增加树的数量以适应更长的序列
                max_depth=8,
                learning_rate=0.05,  # 降低学习率
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                eval_metric='logloss'
            )
        elif self.use_transformer:
            logger.info("将在训练时创建Transformer模型")
            self.model = None
        else:
            logger.info("创建sklearn GradientBoosting模型")
            self.model = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42
            )

        return self.model

    def train(self, df, stock_code=None, stock_name=None, lookback_days=180, prediction_days=20, test_size=0.2):
        """
        训练模型（增强版：半年输入+1月预测+政策因素）

        Args:
            df: 包含OHLCV和技术指标的数据
            stock_code: 股票代码
            stock_name: 股票名称
            lookback_days: 训练数据回看天数（默认180天）
            prediction_days: 预测天数（默认20天）
            test_size: 测试集比例

        Returns:
            dict: 训练结果
        """
        # 准备特征
        features_df = self.prepare_features(df, stock_code, stock_name)
        if features_df is None:
            return {
                'error': '数据不足',
                'message': f'需要至少{lookback_days + prediction_days}天数据'
            }

        # 选择特征列（增强版）
        self.feature_columns = [
            # 价格变化特征
            'price_change_1d', 'price_change_3d', 'price_change_5d',
            'price_change_10d', 'price_change_20d',
            # 技术指标
            'RSI6', 'RSI12', 'RSI24',
            'K', 'D', 'J',
            'MACD', 'MACD_HIST',
            'ATR',
            'CCI',
            'WR10', 'WR6',
            # 动量（中长期）
            'momentum_10', 'momentum_20', 'momentum_60',
            # 波动率
            'volatility', 'volatility_ma10', 'volatility_ma20',
            # 成交量
            'volume_change', 'volume_ratio_ma10', 'volume_ratio_ma20',
            # 布林带位置
            'boll_position',
            # 价格位置
            'high_low_position_10', 'high_low_position_20',
            # 均线
            'ma_cross', 'price_vs_ma5', 'price_vs_ma20', 'price_vs_ma60',
            'ma20_vs_ma60'
        ]

        # 添加政策特征
        if self.include_policy:
            policy_features = ['policy_score', 'policy_type', 'policy_count']
            for feature in policy_features:
                if feature in features_df.columns:
                    self.feature_columns.append(feature)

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
            logger.info("使用Transformer模型训练（半年输入+1月预测+政策因素）...")

            # 创建Transformer模型（sequence_length=30，适配半年数据）
            self.transformer_model = TransformerPredictor(
                input_dim=len(feature_cols),
                d_model=128,  # 增大模型容量
                nhead=8,
                num_layers=4,
                dim_feedforward=512,
                dropout=0.1,
                lr=0.001,
                batch_size=32,
                epochs=100,  # 增加训练轮数
                sequence_length=30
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

                return {
                    'accuracy': train_result['final_train_acc'],
                    'cv_mean': train_result['final_train_acc'],
                    'feature_count': len(feature_cols),
                    'model_type': 'transformer',
                    'lookback_days': lookback_days,
                    'prediction_days': prediction_days,
                    'include_policy': self.include_policy
                }
            except Exception as e:
                logger.error(f"Transformer训练失败: {e}")
                return {
                    'error': '训练失败',
                    'message': str(e)
                }
        else:
            # 传统ML模型训练
            logger.info("开始训练（半年输入+1月预测+政策因素）...")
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
                'model_type': 'xgboost' if self.use_xgboost else 'sklearn',
                'lookback_days': lookback_days,
                'prediction_days': prediction_days,
                'include_policy': self.include_policy
            }

    def predict(self, df, stock_code=None, stock_name=None, policy_impact=None):
        """
        预测股票走势（增强版）

        Args:
            df: 包含OHLCV和技术指标的数据
            stock_code: 股票代码
            stock_name: 股票名称
            policy_impact: 政策影响（可选）

        Returns:
            dict: 预测结果
        """
        if self.model is None and self.transformer_model is None:
            return {
                'error': '模型未训练',
                'message': '请先训练模型'
            }

        # 准备特征
        features_df = self.prepare_features(df, stock_code, stock_name, policy_impact)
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
                return {
                    **result,
                    'prediction_days': 20,  # 1个月周期
                    'model_info': {
                        'lookback_days': 180,
                        'prediction_days': 20,
                        'include_policy': self.include_policy
                    }
                }
            except Exception as e:
                logger.error(f"Transformer预测失败: {e}")
                return {
                    'error': '预测失败',
                    'message': str(e)
                }
        else:
            # 传统ML模型预测
            last_row = features_df.iloc[-1:]
            X = last_row[feature_cols].values
            X_scaled = self.scaler.transform(X)

            # 预测
            prediction = self.model.predict(X_scaled)[0]
            proba = self.model.predict_proba(X_scaled)[0]

            return {
                'prediction': 'up' if prediction == 1 else 'down',
                'confidence': proba[1],
                'signal': 'buy' if prediction == 1 and proba[1] > 0.6 else 'hold',
                'prediction_days': 20,  # 1个月周期
                'model_info': {
                    'lookback_days': 180,
                    'prediction_days': 20,
                    'include_policy': self.include_policy
                }
            }

    def save_model(self, stock_code):
        """保存模型"""
        if self.use_transformer and self.transformer_model:
            model_path = self.model_dir / f"{stock_code}_enhanced_transformer.pth"
            self.transformer_model.save(str(model_path))
            logger.info(f"增强版Transformer模型已保存: {model_path}")
        elif self.model is not None:
            model_path = self.model_dir / f"{stock_code}_enhanced_model.pkl"
            scaler_path = self.model_dir / f"{stock_code}_enhanced_scaler.pkl"
            features_path = self.model_dir / f"{stock_code}_enhanced_features.pkl"

            joblib.dump(self.model, model_path)
            joblib.dump(self.scaler, scaler_path)
            joblib.dump(self.feature_columns, features_path)

            logger.info(f"增强版模型已保存: {model_path}")
        else:
            logger.warning(f"无法保存模型{stock_code}，模型未初始化")
            return False

        return True

    def load_model(self, stock_code):
        """加载模型"""
        # 尝试加载增强版Transformer模型
        transformer_path = self.model_dir / f"{stock_code}_enhanced_transformer.pth"
        if transformer_path.exists():
            try:
                self.transformer_model = TransformerPredictor.load(str(transformer_path))
                self.model = None
                self.use_transformer = True
                logger.info(f"增强版Transformer模型已加载: {stock_code}")
                return True
            except Exception as e:
                logger.warning(f"加载Transformer模型失败: {e}")

        # 尝试加载增强版传统ML模型
        model_path = self.model_dir / f"{stock_code}_enhanced_model.pkl"
        scaler_path = self.model_dir / f"{stock_code}_enhanced_scaler.pkl"
        features_path = self.model_dir / f"{stock_code}_enhanced_features.pkl"

        if not model_path.exists() or not scaler_path.exists():
            logger.warning(f"模型文件不存在: {model_path}")
            return False

        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)

            if features_path.exists():
                self.feature_columns = joblib.load(features_path)

            self.use_transformer = False
            logger.info(f"增强版模型已加载: {stock_code}")
            return True
        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            return False


if __name__ == "__main__":
    # 测试代码
    import sys
    sys.path.append('..')
    from src.real_data_fetcher import RealDataFetcher
    from src.indicators import TechnicalIndicators

    fetcher = RealDataFetcher(cache_dir="data")
    df = fetcher.get_stock_history("600887", lookback_days=365)  # 伊利股份

    if df is not None:
        # 计算技术指标
        df = TechnicalIndicators.calculate_all(df)

        print("=" * 50)
        print("训练增强版模型...")
        print("=" * 50)

        predictor = EnhancedStockPredictor(model_type="sklearn", include_policy=True)
        result = predictor.train(df, stock_code="600887", stock_name="伊利股份")

        if 'error' not in result:
            print(f"✓ 模型类型: {result['model_type']}")
            print(f"✓ 准确率: {result['accuracy']:.2%}")
            print(f"✓ 交叉验证: {result['cv_mean']:.2%}")
            print(f"✓ 特征数: {result['feature_count']}")
            print(f"✓ 回看天数: {result['lookback_days']}")
            print(f"✓ 预测天数: {result['prediction_days']}")
            print(f"✓ 政策因素: {result['include_policy']}")

            # 保存模型
            predictor.save_model("600887")

            # 测试预测
            print("\n" + "=" * 50)
            print("测试预测...")
            prediction = predictor.predict(df, stock_code="600887", stock_name="伊利股份")

            if 'error' not in prediction:
                print(f"✓ 预测: {prediction['prediction']}")
                print(f"✓ 置信度: {prediction['confidence']:.2%}")
                print(f"✓ 信号: {prediction['signal']}")
                print(f"✓ 预测周期: {prediction['prediction_days']}天")
