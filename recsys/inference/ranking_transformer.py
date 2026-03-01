import logging

import hopsworks
import pandas as pd

import nest_asyncio
nest_asyncio.apply()

# ----------------------------
# EN: Allow nested event loops (common in notebooks) so async operations inside
#     some client libraries won't crash with "event loop already running".
# ZH: 允许在 Notebook 中嵌套 event loop，避免某些异步 client 调用报错
#     “event loop already running”。
# ----------------------------

class Transformer(object):
    """
    EN (Product-level):
    This Transformer is an inference-time feature assembly + retrieval + ranking adapter.
    It:
      1) Connects to Hopsworks Feature Store
      2) Retrieves feature sources (transactions FG, articles FV, customers FV, candidate_embeddings FV)
      3) Loads a ranking model + its Feature View schema to know required input feature columns
      4) In preprocess():
           - does ANN / vector neighbor search to retrieve candidate article_ids
           - filters out already purchased items for a given customer
           - fetches item features (articles FV) and user features (customers FV)
           - builds a ranking feature matrix exactly matching the model’s expected schema
      5) In postprocess():
           - sorts items by ranking scores and returns final ranked list

    ZH（产品级说明）：
    这个 Transformer 是在线/批量推理时的“特征组装 + 召回 + 排序”适配层：
      1）连接 Hopsworks Feature Store
      2）读取特征来源（transactions Feature Group、articles Feature View、customers Feature View、
         candidate_embeddings Feature View）
      3）从 Model Registry 加载排序模型，并通过其 Feature View schema 得到模型需要的特征列清单
      4）preprocess()：
           - 通过向量近邻搜索召回候选 article_id
           - 过滤掉该用户已经买过的商品
           - 拉取 item 侧特征（articles FV）和 user 侧特征（customers FV）
           - 构造严格匹配模型输入 schema 的特征矩阵
      5）postprocess()：
           - 将分数与 article_id 合并并按分数降序输出最终排序结果
    """
    def __init__(self):
        """
        EN:
        Initialize connections and handles to feature sources and model artifacts.
        This is intentionally done once per process/container to avoid repeated setup cost.

        ZH:
        初始化特征源与模型句柄。通常在服务进程/容器启动时执行一次，
        避免每次请求都重复连接与拉取元数据带来的开销。
        """
        # ----------------------------
        # EN: Connect to Hopsworks project and get Feature Store handle.
        # ZH: 登录 Hopsworks 项目并获取 Feature Store 句柄。
        # ----------------------------
        project = hopsworks.login()


        self.fs = project.get_feature_store()

        # Retrieve 'transactions' feature group.
        # ----------------------------
        # EN: Feature Group (FG) is typically a table-like store of features.
        #     "transactions" FG is used here to look up which items a user already bought.
        # ZH: Feature Group（特征组）本质上是表结构的特征存储。
        #     这里的 transactions FG 用于查询用户已经购买过哪些 article_id。
        # ----------------------------
        self.transactions_fg = self.fs.get_feature_group("transactions", 1)

        # Retrieve the 'articles' feature view
        # ----------------------------
        # EN: Feature View (FV) defines a curated feature set + join logic on top of FG(s).
        #     "articles" FV provides item-side features keyed by article_id.
        # ZH: Feature View（特征视图）在 FG 之上定义了可复用的特征集合与（可选）join 逻辑。
        #     articles FV 提供 item 侧特征，主键通常是 article_id。
        # ----------------------------
        self.articles_fv = self.fs.get_feature_view(
            name="articles",
            version=1,
        )

        # Get list of feature names for articles
        # ----------------------------
        # EN: Cache article feature column names for constructing DataFrame later.
        # ZH: 缓存 article 侧的特征列名，后面构造 DataFrame 时用于指定 columns 顺序。
        # ----------------------------
        self.articles_features = [feat.name for feat in self.articles_fv.schema]

        # Retrieve the 'customers' feature view
        # ----------------------------
        # EN: "customers" FV provides user-side features keyed by customer_id.
        #     init_serving(...) sets up serving resources for low-latency feature retrieval.
        # ZH: customers FV 提供 user 侧特征，主键通常是 customer_id。
        #     init_serving(...) 用于初始化在线服务相关资源，降低特征查询延迟。
        # ----------------------------
        self.customer_fv = self.fs.get_feature_view(
            name="customers",
            version=1,
        )

        self.customer_fv.init_serving(1)

        # Retrieve the 'candidate_embeddings' feature view
        # ----------------------------
        # EN: "candidate_embeddings" FV is used as an ANN index (vector search)
        #     to retrieve top-k candidate items given a query embedding.
        # ZH: candidate_embeddings FV 作为向量索引（ANN）使用：
        #     给定 query embedding，召回 top-k 候选 items。
        # ----------------------------
        self.candidate_index = self.fs.get_feature_view(
            name="candidate_embeddings",
            version=1,
        )

        # Retrieve ranking model

        # ----------------------------
        # EN: Load ranking model from Model Registry.
        #     The model is associated with a Feature View schema used for batch scoring.
        # ZH: 从 Model Registry 读取排序模型。
        #     模型通常绑定了一个 Feature View schema，用于 batch scoring 时校验/对齐输入列。
        # ----------------------------
        mr = project.get_model_registry()
        model = mr.get_model(
            name="ranking_model",
            version=1,
        )


        # ----------------------------
        # EN: The ranking Feature View describes the expected input feature schema.
        #     init_batch_scoring(...) prepares resources for offline/batch scoring.
        # ZH: ranking_fv 描述排序模型所需的输入特征 schema。
        #     init_batch_scoring(...) 初始化批量打分需要的资源。
        # ----------------------------
        self.ranking_fv = model.get_feature_view(init=False)
        self.ranking_fv.init_batch_scoring(1)

        # Get the names of features expected by the ranking model
        # ----------------------------
        # EN: Extract model feature names, excluding the training label column.
        #     This list is used to select the exact columns/order for model inputs.
        # ZH: 提取模型需要的特征列名（排除 label 训练标签列）。
        #     后续用这个清单来选择并对齐输入特征矩阵的列与顺序。
        # ----------------------------
        self.ranking_model_feature_names = [
            feature.name 
            for feature 
            in self.ranking_fv.schema 
            if feature.name != 'label'
        ]

    def preprocess(self, inputs):
        # Extract the input instance
        """
        EN:
        Convert a request payload into model-ready ranking features.
        Expected input contract (example):
          inputs = {
            "instances": [
              {
                "customer_id": "...",
                "query_emb": [...],
                "month_sin": ...,
                "month_cos": ...
              }
            ]
          }

        Returns:
          {
            "inputs": [
              {
                "ranking_features": [[...], [...], ...],  # 2D list aligned to ranking_model_feature_names
                "article_ids": ["...", "...", ...]
              }
            ]
          }

        ZH:
        将请求 payload 转换成可直接输入排序模型的特征。
        期望的输入格式（示例）：
          inputs = {
            "instances": [
              {
                "customer_id": "...",
                "query_emb": [...],
                "month_sin": ...,
                "month_cos": ...
              }
            ]
          }

        返回：
          {
            "inputs": [
              {
                "ranking_features": [[...], [...], ...],  # 二维数组，列顺序对齐 ranking_model_feature_names
                "article_ids": ["...", "...", ...]
              }
            ]
          }
        """
        # ----------------------------
        # EN: Some serving frameworks wrap payload under inputs["instances"] (batch).
        #     Here we take the first instance (single-request inference).
        # ZH: 一些 serving 框架会把请求放在 inputs["instances"] 里（可支持 batch）。
        #     这里取第一个 instance（单条请求推理）。
        # ----------------------------
        inputs = inputs["instances"][0]

        # ----------------------------
        # EN: Extract user key used to fetch user features and transactions.
        # ZH: 提取 customer_id，用于查询用户特征和历史交易（已购买商品）。
        # ----------------------------
        customer_id = inputs["customer_id"]

        # ----------------------------
        # EN: Candidate retrieval via ANN search using query embedding.
        #     k=100 returns top-100 nearest neighbors in embedding space.
        #     neighbors is typically a list of tuples (id, distance/score, ...),
        #     so neighbor[0] extracts the item id.
        # ZH: 使用 query_emb 做向量近邻搜索召回候选集。
        #     k=100 表示召回 100 个近邻候选。
        #     neighbors 往往是 (id, distance/score, ...) 的结构，所以取 neighbor[0] 作为 item id。
        # ----------------------------
        neighbors = self.candidate_index.find_neighbors(
            inputs["query_emb"],
            k=100,
        )
        neighbors = [neighbor[0] for neighbor in neighbors]

        # ----------------------------
        # EN: Pull items already purchased by this customer from transactions FG,
        #     so we can exclude them from recommendations.
        #     Note: values.reshape(-1).tolist() flattens DataFrame values to a 1D Python list.
        # ZH: 从 transactions FG 查询该用户已经买过的 article_id，
        #     用于推荐时过滤掉“已购买”商品。
        #     values.reshape(-1).tolist() 是把 DataFrame 值拍平成一维 list。
        # ----------------------------
        already_bought_items_ids = (
            self.transactions_fg.select("article_id").filter(self.transactions_fg.customer_id==customer_id).read(dataframe_type="pandas").values.reshape(-1).tolist()
        )

        # ----------------------------
        # EN: Filter neighbors to keep only items not previously bought.
        #     Convert item ids to string to match downstream join key type (article_id).
        # ZH: 过滤候选集：只保留用户没买过的 item。
        #     同时把 item_id 转成字符串，便于与下游 article_id 的类型一致（常见为 string）。
        # ----------------------------
        item_id_list = [
            str(item_id)
            for item_id in neighbors
            if str(item_id) not in already_bought_items_ids
        ]

        # ----------------------------
        # EN: Build a DataFrame of candidate item ids (used as join key).
        # ZH: 构建候选 item_id 的 DataFrame（后面与 item 特征做 join）。
        # ----------------------------
        item_id_df = pd.DataFrame({"article_id": item_id_list})

        # Retrieve Article data for candidate items
        # ----------------------------
        # EN: Fetch article feature vectors for each candidate item.
        #     get_feature_vector({"article_id": item_id}) returns feature values aligned to FV schema.
        #     This is a per-item call; in production, consider batch retrieval if available
        #     to reduce latency.
        # ZH: 对每个候选 item 拉取 articles FV 的特征向量。
        #     get_feature_vector({"article_id": item_id}) 返回与 FV schema 对齐的特征值。
        #     这里是逐 item 调用；生产环境可考虑使用批量接口降低延迟（如果支持）。
        # ----------------------------
        articles_data = [
            self.articles_fv.get_feature_vector({"article_id": item_id})
            for item_id in item_id_list
        ]

        logging.info("✅ Articles Data Retrieved!")

        # ----------------------------
        # EN: Convert returned feature vectors into a DataFrame with explicit column names.
        #     Ensure columns ordering matches self.articles_features.
        # ZH: 把特征向量列表转成 DataFrame，并显式指定列名，
        #     保证列顺序与 self.articles_features 一致。
        articles_df = pd.DataFrame(
            data=articles_data,
            columns=self.articles_features,
        )

        # ----------------------------
        # EN: Join item ids with their item-side features.
        #     inner join ensures only items with available feature vectors remain.
        # ZH: 将 item_id 与 item 侧特征做 join。
        #     inner join 确保只保留“确实取到特征”的候选商品。
        # ----------------------------
        # Join candidate items with their features
        ranking_model_inputs = item_id_df.merge(
            articles_df,
            on="article_id",
            how="inner",
        )

        logging.info("✅ Inputs are almost ready!")

        # Add customer features
        # ----------------------------
        # EN: Fetch user feature vector from customers FV.
        #     return_type="pandas" returns a DataFrame-like object (often 1-row).
        # ZH: 从 customers FV 拉取用户特征向量。
        #     return_type="pandas" 通常返回 1 行的 pandas DataFrame。
        # ----------------------------
        customer_features = self.customer_fv.get_feature_vector(
                {"customer_id": customer_id},
                return_type="pandas",
            )


        # ----------------------------
        # EN: Add user features and contextual features to each candidate row.
        #     - age is a user feature
        #     - month_sin/month_cos are time context features passed from upstream
        # ZH: 把用户特征与上下文特征补到每一条候选 item 上：
        #     - age：用户特征
        #     - month_sin/month_cos：上游传入的时间上下文特征（周期性编码）
        # ----------------------------
        ranking_model_inputs["age"] = customer_features.age.values[0]
        ranking_model_inputs["month_sin"] = inputs["month_sin"]
        ranking_model_inputs["month_cos"] = inputs["month_cos"]

        # Select only the features required by the ranking model
        # ----------------------------
        # EN: Select only the features required by the ranking model,
        #     and enforce the exact column order to match training/inference schema.
        # ZH: 只保留排序模型需要的特征列，
        #     并强制列顺序与训练/推理 schema 完全一致（非常关键）。
        # ----------------------------
        ranking_model_inputs = ranking_model_inputs[self.ranking_model_feature_names]

        logging.info("✅ Inputs are ready!")


        # ----------------------------
        # EN: Build the output payload expected by the next stage (ranking model).
        #     ranking_features: 2D list (num_candidates x num_features)
        #     article_ids: aligned list of candidate ids in same row order
        # ZH: 构造下游排序模型所需的输入 payload：
        #     ranking_features：二维 list（候选数 × 特征数）
        #     article_ids：与特征行顺序一致的候选 id 列表
        # ----------------------------
        return {
            "inputs": [
                {
                    "ranking_features": ranking_model_inputs.values.tolist(),
                    "article_ids": item_id_list,
                }
            ]
        }

    def postprocess(self, outputs):
        """
        EN:
        Convert model outputs into a sorted ranking.
        Expected output contract (example):
          outputs = {
            "scores": [0.93, 0.12, ...],
            "article_ids": ["123", "456", ...]
          }

        Returns:
          { "ranking": [(score, article_id), ...] } sorted desc by score.

        ZH:
        将模型输出转换成最终排序结果。
        期望 outputs 格式（示例）：
          outputs = {
            "scores": [0.93, 0.12, ...],
            "article_ids": ["123", "456", ...]
          }

        返回：
          { "ranking": [(score, article_id), ...] }，按 score 降序排列。
        """
        logging.info("✅ Predictions are ready!")

        # Merge prediction scores and corresponding article IDs into a list of tuples
        # ----------------------------
        # EN: Pair each score with its corresponding article_id.
        # ZH: 将每个预测分数与对应的 article_id 配对。
        # ----------------------------
        ranking = list(zip(outputs["scores"], outputs["article_ids"]))

        # Sort the ranking list by score in descending order
        # ----------------------------
        # EN: Sort by score descending (tuple compare uses first element by default).
        # ZH: 按分数降序排序（tuple 默认先比较第一个元素，即 score）。
        # ----------------------------
        ranking.sort(reverse=True)

        # Return the sorted ranking list
        # ----------------------------
        # EN: Return final ranked list.
        # ZH: 返回最终排序列表。
        # ----------------------------
        return {
            "ranking": ranking,
        }
