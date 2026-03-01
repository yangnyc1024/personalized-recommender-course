import logging
from datetime import datetime

import hopsworks
import nest_asyncio

nest_asyncio.apply()
import pandas as pd

class Transformer(object):
    """
    EN:
    Transformer for online/batch inference request shaping:
    - Connects to Hopsworks project, Feature Store, and Model Serving.
    - Retrieves customer features and computes on-demand features (month_sin/cos)
      via the 'ranking' Feature View batch-scoring server.
    - Returns a payload compatible with the ranking model deployment.

    中文：
    用于在线/批量推理请求预处理与后处理的 Transformer：
    - 连接 Hopsworks 项目、Feature Store 和 Model Serving。
    - 拉取 customer 特征，并通过 'ranking' Feature View 的 batch scoring server
      计算按需特征（month_sin / month_cos）。
    - 输出与 ranking 模型 deployment 兼容的请求 payload。
    """
    def __init__(self) -> None:
        """
        EN:
        Initialize connections and load dependencies:
        - Log into Hopsworks project
        - Get Model Serving handle
        - Retrieve secrets (e.g., model deployment name/type)
        - Get Feature Views needed for feature enrichment
        - Initialize batch scoring server for on-demand transformations
        - Locate ranking model deployment in Model Serving

        中文：
        初始化连接与依赖：
        - 登录 Hopsworks 项目
        - 获取 Model Serving 句柄
        - 读取 secret（比如模型 deployment 名称/类型）
        - 获取用于特征补全的 Feature Views
        - 初始化 batch scoring server（用于按需特征转换）
        - 在 Model Serving 中获取 ranking 模型 deployment
        """
        # EN: Connect to the Hopsworks project (uses configured credentials).
        # 中文：连接到 Hopsworks 项目（使用已配置的认证信息）。
        # Connect to the Hopsworks
        project = hopsworks.login()
        # EN: Access Model Serving API to fetch deployments and run predictions.
        # 中文：访问 Model Serving API，用于获取 deployment 并进行预测调用。
        ms = project.get_model_serving()


        # EN: Retrieve secret configuration (model type/name, etc.).
        # 中文：读取 secret 配置（模型类型/名称等）。
        self._retrieve_secrets()

        # Retrieve the 'customers' feature view
        # EN: Access Feature Store for retrieving Feature Views.
        # 中文：访问 Feature Store，用于获取 Feature View。
        fs = project.get_feature_store()

        # EN: Feature View for customer-level features (e.g., age).
        # 中文：客户维度的 Feature View（例如 age）。
        self.customer_fv = fs.get_feature_view(
            name="customers",
            version=1,
        )

        # Retrieve  the "ranking" feature view and initialize the batch scoring server.
        # EN: Feature View for ranking features and on-demand transformations.
        # 中文：用于 ranking 的 Feature View（包含按需转换特征）。
        self.ranking_fv = fs.get_feature_view(name="ranking", version=1)
        
        # EN: Initialize batch scoring server (required for compute_on_demand_features).
        # 中文：初始化 batch scoring server（compute_on_demand_features 依赖它）。
        self.ranking_fv.init_batch_scoring(1)

        # Retrieve the ranking deployment
        # EN: Retrieve the ranking deployment by name/type from secrets.
        # 中文：根据 secret 中的名称/类型获取 ranking deployment。
        self.ranking_server = ms.get_deployment(self.ranking_model_type)

    def _retrieve_secrets(self):
        """
        EN:
        Retrieve secrets from Hopsworks Secrets API.
        - Expected secret: RANKING_MODEL_TYPE (used as deployment name)
        - If missing, default to "ranking"

        中文：
        从 Hopsworks Secrets API 读取配置：
        - 期望 secret：RANKING_MODEL_TYPE（通常对应 deployment name）
        - 若读取失败，则默认使用 "ranking"
        """
        # EN: NOTE - This performs another login; could be optimized by reusing the project
        # object from __init__, but we keep logic unchanged here.
        # 中文：注意：这里会再次 login；可以通过复用 __init__ 的 project 进行优化，
        # 但这里按“保持逻辑不改”的原则不动原结构。
        project = hopsworks.login()
        secrets_api = hopsworks.get_secrets_api()
        try:
            # EN: Deployment identifier (often used to select which model is served).
            # 中文：deployment 标识（常用于选择当前 serving 的模型）。
            self.ranking_model_type = secrets_api.get_secret("RANKING_MODEL_TYPE").value
        except Exception as e:
            # EN: Log and fall back to default.
            # 中文：记录错误并回退到默认值。
            logging.error(e)
            logging.error("Could not retrieve secret RANKING_MODEL_TYPE, defaulting to ranker")
            self.ranking_model_type = "ranking"

    def preprocess(self, inputs):

        """
        EN:
        Preprocess request payload for ranking inference:
        1) Normalize request format: accept either {"instances": [...]} or raw list/dict.
        2) Extract customer_id and transaction_date.
        3) Fetch customer features (e.g., age) from customer Feature View.
        4) Compute on-demand features (month_sin, month_cos) using ranking Feature View's
           batch scoring server with request_parameters {"month": <month_int>}.
        5) Return {"instances": [enriched_inputs]}.

        中文：
        ranking 推理请求的预处理：
        1) 统一输入格式：兼容 {"instances": [...]} 或者直接 list/dict。
        2) 抽取 customer_id 与 transaction_date。
        3) 从 customer Feature View 拉取客户特征（例如 age）。
        4) 通过 ranking Feature View 的 batch scoring server，使用 request_parameters
           {"month": <月份整数>} 计算按需特征（month_sin, month_cos）。
        5) 返回 {"instances": [补全后的 inputs]}。
        """
        # EN: Support both serving-style payload and direct payload.
        # 中文：兼容 serving 风格 payload 与直接传入的数据结构。
        # Check if the input data contains a key named "instances"
        # and extract the actual data if present
        inputs = inputs["instances"] if "instances" in inputs else inputs
        # EN: This code assumes a single instance request; take the first record.
        # 中文：这里假设一次请求只处理一条样本；取第 1 条。
        inputs = inputs[0]

        # Extract customer_id and transaction_date from the inputs
        # EN: Extract identifiers needed for feature lookup and time transformation.
        # 中文：抽取用于特征查询与时间转换的字段。
        customer_id = inputs["customer_id"]
        transaction_date = inputs["transaction_date"]

        # Extract month from the transaction_date
        # EN: Parse transaction_date from ISO format; this line currently parses but the
        # variable is overwritten later (kept unchanged).
        # 中文：从 ISO 格式解析 transaction_date；该变量稍后会被覆盖（保持原逻辑不改）。
        month_of_purchase = datetime.fromisoformat(inputs.pop("transaction_date"))

        # Get customer features
        # EN: Retrieve customer features (returns a pandas DataFrame).
        # 中文：获取客户特征（返回 pandas DataFrame）。
        customer_features = self.customer_fv.get_feature_vector(
            {"customer_id": customer_id},
            return_type="pandas",
        )

        # Enrich inputs with customer age
        # EN: Enrich inputs with customer age from the feature vector.
        # 中文：将客户 age 写回 inputs 作为特征补全。
        inputs["age"] = customer_features.age.values[0]

        # Calculate the sine and cosine of the month_of_purchase
        # EN: Extract the month as an integer using a fixed datetime pattern.
        # 中文：用固定的 datetime pattern 提取月份整数。
        #
        # EN: Potential pitfall: this expects transaction_date format exactly:
        # "%Y-%m-%dT%H:%M:%S.%f"
        # If upstream sends "Z" suffix or no microseconds, parsing may fail.
        # 中文：潜在坑点：这里要求 transaction_date 严格匹配
        # "%Y-%m-%dT%H:%M:%S.%f"。若上游带 "Z"、或没有微秒，会解析失败。
        month_of_purchase = datetime.strptime(
            transaction_date, "%Y-%m-%dT%H:%M:%S.%f"
        ).month

        # Calculate the sine and cosine components for the month_of_purchase using on-demand transformation present in "ranking" feature view.
        # EN: Compute on-demand features. The ranking Feature View must define on-demand
        # transformation that uses request_parameters["month"] to produce month_sin/cos.
        # 中文：计算按需特征。ranking Feature View 中需要定义按需转换逻辑，
        # 且通过 request_parameters["month"] 生成 month_sin/month_cos。
        feature_vector = self.ranking_fv._batch_scoring_server.compute_on_demand_features(
            feature_vectors=pd.DataFrame([inputs]), request_parameters={"month": month_of_purchase}
        ).to_dict(orient="records")[0]


        # EN: Attach computed time-cyclical features to inputs.
        # 中文：将周期性时间特征写回 inputs。
        inputs["month_sin"] = feature_vector["month_sin"]
        inputs["month_cos"] = feature_vector["month_cos"]


        # EN: Return in Model Serving compatible format.
        # 中文：按 Model Serving 兼容格式返回。
        return {"instances": [inputs]}

    def postprocess(self, outputs):
        """
        EN:
        Postprocess step:
        - Forward the preprocessed/enriched payload to the ranking deployment.
        - Return prediction results from the model serving endpoint.

        中文：
        后处理：
        - 将 preprocess 生成的 payload 转发给 ranking deployment。
        - 返回 serving endpoint 的预测结果。
        """
        # EN: Predict with the deployed ranking model.
        # 中文：调用已部署的 ranking 模型进行预测。
        # Return ordered ranking predictions
        return self.ranking_server.predict(inputs=outputs)
