# 引入 CatBoost 分类模型和专用数据结构 Pool
from catboost import CatBoostClassifier, Pool
# 用于日志打印
from loguru import logger
# 分类评估指标
from sklearn.metrics import classification_report, precision_recall_fscore_support


# 项目配置（集中管理超参数）
from recsys.config import settings


class RankingModelFactory:
    """
    Ranking 模型工厂类
    -------------------
    负责统一构建 CatBoost 排序/点击预测模型，
    将所有超参数从 settings 中读取，避免硬编码。
    """
    @classmethod
    def build(cls) -> CatBoostClassifier:
        """
        构建 CatBoostClassifier 实例

        返回:
            CatBoostClassifier 对象
        """
        return CatBoostClassifier(
            # 学习率（控制每棵树的更新步长）
            learning_rate=settings.RANKING_LEARNING_RATE,
            # 最大迭代次数（树的数量）
            iterations=settings.RANKING_ITERATIONS,
            # 树深度（模型复杂度）
            depth=10,
            # 类别不平衡处理参数
            # 通常用于 CTR / 点击预测 / 转化预测等正负样本比例极不平衡场景
            scale_pos_weight=settings.RANKING_SCALE_POS_WEIGHT,
            # 早停轮数（若验证集指标在 N 轮内未提升则停止）
            early_stopping_rounds=settings.RANKING_EARLY_STOPPING_ROUNDS,
            # 使用验证集表现最好的模型
            use_best_model=True,
        )


class RankingModelTrainer:
    """
    Ranking 模型训练器
    -------------------
    封装训练、评估、特征重要性计算等流程，
    将数据处理与模型逻辑解耦。
    """
    def __init__(self, model, train_dataset, eval_dataset) -> None:
        """
        初始化训练器

        参数:
            model: CatBoostClassifier 实例
            train_dataset: (X_train, y_train)
            eval_dataset: (X_val, y_val)
        """
        self._model = model

        # 保存原始训练/验证数据（用于后续 feature importance）

        self._X_train, self._y_train = train_dataset
        self._X_val, self._y_val = eval_dataset


        # 初始化 CatBoost 专用 Pool 数据结构
        # Pool 能更高效处理类别特征
        self._train_dataset, self._eval_dataset = self._initialize_dataset(
            train_dataset, eval_dataset
        )

    def get_model(self):
        """
        返回训练后的模型对象
        """
        return self._model

    def _initialize_dataset(self, train_dataset, eval_dataset):
        """
        构建 CatBoost 的 Pool 数据格式

        CatBoost 需要使用 Pool 来：
        - 显式指定类别特征
        - 提高训练效率
        - 支持高级功能（例如分组、权重）

        返回:
            pool_train, pool_val
        """

        X_train, y_train = train_dataset
        X_val, y_val = eval_dataset

        # 自动识别类别特征
        # object / string 类型会被视为类别变量
        cat_features = list(X_train.select_dtypes(include=["string", "object"]).columns)

        # 构建训练集 Pool
        pool_train = Pool(X_train, y_train, cat_features=cat_features)
        
        # 构建验证集 Pool
        pool_val = Pool(X_val, y_val, cat_features=cat_features)

        return pool_train, pool_val

    def fit(self):
        """
        训练模型

        使用：
            - 训练集
            - 验证集（用于 early stopping）

        返回:
            训练完成后的模型
        """
        self._model.fit(
            self._train_dataset,
            eval_set=self._eval_dataset,
        )

        return self._model

    def evaluate(self, log: bool = False):
        """
        在验证集上评估模型表现

        参数:
            log: 是否打印 classification_report

        返回:
            dict 包含 precision / recall / fscore
        """
        preds = self._model.predict(self._eval_dataset)

        precision, recall, fscore, _ = precision_recall_fscore_support(
            self._y_val, preds, average="binary"
        )

        if log:
            logger.info(classification_report(self._y_val, preds))

        return {
            "precision": precision,
            "recall": recall,
            "fscore": fscore,
        }

    def get_feature_importance(self) -> dict:
        """
        获取特征重要性

        CatBoost 的 feature_importances_ 是基于：
            - split gain
            - loss reduction

        返回:
            按重要性排序后的 dict {feature: score}
        """

        # 将特征名与重要性分数绑定
        feat_to_score = {
            feature: score
            for feature, score in zip(
                self._X_train.columns,
                self._model.feature_importances_,
            )
        }
        # 按重要性从高到低排序
        feat_to_score = dict(
            sorted(
                feat_to_score.items(),
                key=lambda item: item[1],
                reverse=True,
            )
        )

        return feat_to_score
