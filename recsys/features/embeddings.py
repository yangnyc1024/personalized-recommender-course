import pandas as pd
import tensorflow as tf


def preprocess(train_df: pd.DataFrame, candidate_features: list) -> pd.DataFrame:
    """
    EN:
    Preprocess the training dataset to construct a unique candidate item table.
    
    This function selects relevant candidate features from the training DataFrame
    and removes duplicate items based on `article_id`. The output is intended to 
    serve as the item catalog for embedding generation.

    CN:
    该函数用于从训练数据中构建唯一的候选物品表。
    
    它会从训练数据中选取候选特征列，并基于 `article_id` 去重，
    生成用于 embedding 计算的 item catalog。

    Parameters
    ----------
    train_df : pd.DataFrame
        EN: Full training dataset containing interaction-level records.
        CN: 包含交互级别数据的完整训练数据。

    candidate_features : list
        EN: List of feature column names used for candidate representation.
        CN: 用于构建候选物品特征表示的列名列表。

    Returns
    -------
    pd.DataFrame
        EN: Deduplicated candidate item DataFrame.
        CN: 去重后的候选物品表。
    """

    # EN: Select only the columns needed for candidate modeling.
    # CN: 仅保留候选建模所需的特征列，避免不必要的数据占用内存。
    item_df = train_df[candidate_features]

    # EN:
    # Remove duplicate items to ensure each article_id appears only once.
    # This is critical in recommendation systems where item embeddings
    # should be computed once per unique item.
    #
    # CN:
    # 基于 article_id 去重，确保每个物品只计算一次 embedding。
    # 在推荐系统中，item embedding 通常是“物品级别”的，而不是“交互级别”的。
    #
    # ⚠ Production Note:
    # Using inplace=True modifies the original slice view. In production systems,
    # it is often safer to assign the result explicitly to avoid SettingWithCopy warnings.
    item_df = item_df.drop_duplicates(subset="article_id")

    return item_df


def embed(df: pd.DataFrame, candidate_model) -> pd.DataFrame:
    """
    EN:
    Generate embeddings for candidate items using a TensorFlow model.

    This function converts a Pandas DataFrame into a TensorFlow Dataset,
    performs batched inference through the candidate model, and returns
    a DataFrame containing article_id and corresponding embedding vectors.

    CN:
    使用 TensorFlow 模型为候选物品生成 embedding。

    该函数会将 Pandas DataFrame 转换为 TensorFlow Dataset，
    进行 batch 推理计算 embedding，最终返回包含 article_id
    和对应 embedding 向量的 DataFrame。

    Parameters
    ----------
    df : pd.DataFrame
        EN: Candidate item DataFrame (unique items only).
        CN: 候选物品表（必须为去重后的物品级数据）。

    candidate_model :
        EN: A trained TensorFlow model that maps feature dictionary → embedding vector.
        CN: 已训练好的 TensorFlow 模型，输入特征字典，输出 embedding 向量。

    Returns
    -------
    pd.DataFrame
        EN: DataFrame with columns ["article_id", "embeddings"].
        CN: 包含 ["article_id", "embeddings"] 两列的 DataFrame。
    """

    # EN:
    # Convert pandas DataFrame into a TensorFlow Dataset.
    # Each column is converted into a tensor and packed as a feature dictionary.
    #
    # CN:
    # 将 Pandas DataFrame 转换为 TensorFlow Dataset。
    # 每一列会被转为 Tensor，并构造成模型所需的特征字典输入格式。
    ds = tf.data.Dataset.from_tensor_slices({col: df[col] for col in df})

    # EN:
    # Perform batched inference.
    #
    # batch(2048):
    #   Controls memory usage and inference throughput.
    #   2048 is typically chosen as a trade-off between GPU/CPU utilization and memory.
    #
    # map():
    #   For each batch, return a tuple:
    #   (article_id, embedding_vector)
    #
    # CN:
    # 进行批量推理计算。
    #
    # batch(2048):
    #   控制内存与吞吐量平衡。
    #   2048 是常见的生产推理 batch size（需根据硬件调整）。
    #
    # map():
    #   对每个 batch 输出：
    #   (article_id, embedding 向量)
    #
    # ⚠ Production Note:
    # For very large catalogs, consider adding:
    #   - prefetch(tf.data.AUTOTUNE)
    #   - num_parallel_calls=tf.data.AUTOTUNE
    candidate_embeddings = ds.batch(2048).map(
        lambda x: (x["article_id"], candidate_model(x))
    )

    # Concatenate all batches into a single tensor.
    # This step materializes the entire embedding table in memory.
    #
    # CN:
    # 将所有 batch 拼接为一个完整张量。
    # 该步骤会将所有 embedding 加载到内存中。
    #
    # ⚠ For extremely large item catalogs, streaming write to storage
    #    (e.g., parquet / vector DB) would be safer.
    all_article_ids = tf.concat([batch[0] for batch in candidate_embeddings], axis=0)
    all_embeddings = tf.concat([batch[1] for batch in candidate_embeddings], axis=0)

    # EN:
    # Convert TensorFlow tensors to NumPy arrays for Pandas compatibility.
    #
    # CN:
    # 将 TensorFlow Tensor 转换为 NumPy，
    # 以便构建 Pandas DataFrame。
    all_article_ids = all_article_ids.numpy().astype(int).tolist()
    all_embeddings = all_embeddings.numpy().tolist()

    # EN:
    # Construct the final embedding table.
    #
    # embeddings column contains dense vector representations,
    # typically used for:
    #   - ANN indexing (Faiss / ScaNN)
    #   - Retrieval systems
    #   - Two-tower candidate serving
    #
    # CN:
    # 构建最终 embedding 表。
    #
    # embeddings 列为稠密向量表示，
    # 通常用于：
    #   - 向量检索（Faiss / ScaNN）
    #   - 召回系统
    #   - Two-Tower 候选召回服务
    embeddings_df = pd.DataFrame(
        {
            "article_id": all_article_ids,
            "embeddings": all_embeddings,
        }
    )

    return embeddings_df
