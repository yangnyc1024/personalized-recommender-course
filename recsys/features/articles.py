# =========================
# Imports / 依赖导入
# =========================
import contextlib
import io
import sys

import polars as pl
from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer


# =========================
# Feature helpers / 特征辅助函数
# =========================
def get_article_id(df: pl.DataFrame) -> pl.Series:
    """
    EN:
    Ensure `article_id` is treated as a string (Utf8). This is important because:
      - IDs may have leading zeros (string-safe)
      - We later build URLs and do string slicing (e.g., first two chars for folder)
      - Some datasets store IDs as int; casting avoids schema drift in downstream ops

    ZH:
    将 `article_id` 统一转换为字符串（Utf8），原因包括：
      - ID 可能有前导 0（用字符串更安全）
      - 后续要拼接图片 URL、做字符串切片（例如取前两位作为 folder）
      - 原始数据可能是 int，统一 cast 可以避免下游 schema 不一致

    Args / 参数:
      df: Polars DataFrame containing `article_id`.

    Returns / 返回:
      pl.Series: `article_id` as Utf8 strings.
    """
    return df["article_id"].cast(pl.Utf8)


def create_prod_name_length(df: pl.DataFrame) -> pl.Series:
    """
    EN:
    Compute the character length of `prod_name` (not bytes). This creates a simple
    textual feature that can be used for:
      - quality checks (e.g., empty or extremely long names)
      - modeling / ranking (sometimes length correlates with specificity)
      - debugging / analytics

    ZH:
    计算 `prod_name` 的字符长度（按字符，不按字节）。这个特征常用于：
      - 数据质量检查（空值/过短/异常过长）
      - 建模特征（长度有时与描述具体程度相关）
      - 分析与调试

    Note / 注意:
      - `.str.len_chars()` counts unicode characters, safer for non-ASCII.

    Args / 参数:
      df: Polars DataFrame containing `prod_name`.

    Returns / 返回:
      pl.Series: Character length of `prod_name`.
    """
    return df["prod_name"].str.len_chars()

# =========================
# Text construction / 文本构造
# =========================
def create_article_description(row):
    """
    EN:
    Build a multi-line natural-language description for one article. This is used as
    the input text to the embedding model. The goal is to pack important categorical
    attributes into a readable template, improving semantic retrieval/search.

    ZH:
    为单条商品构建多行的自然语言描述，用于 embedding 模型输入。
    目标是把关键的分类属性以可读模板拼起来，从而提升语义检索/召回效果。

    Input contract / 输入契约:
      `row` is expected to behave like a dict with keys matching dataframe columns.
      It is produced by `pl.struct(...).map_elements(...)`.

    Common pitfalls / 常见坑:
      - Missing keys => KeyError (ensure columns exist upstream)
      - Null handling: here we only conditionally add `detail_desc` if truthy.
        If `detail_desc` is None/"" it won't be appended.

    Returns / 返回:
      str: Multi-line description.
    """
    # EN: A short "title - type in group" header line
    # ZH: 第一行：标题 - 类型 - 组
    description = f"{row['prod_name']} - {row['product_type_name']} in {row['product_group_name']}"
    
    # EN: Add appearance / color / category blocks (human-readable prompts)
    # ZH: 加入外观/颜色/类目等信息（类似 prompt 模板）
    description += f"\nAppearance: {row['graphical_appearance_name']}"
    description += f"\nColor: {row['perceived_colour_value_name']} {row['perceived_colour_master_name']} ({row['colour_group_name']})"
    description += f"\nCategory: {row['index_group_name']} - {row['section_name']} - {row['garment_group_name']}"


    # EN: Optionally include free-text details if present.
    # ZH: 如果有更细的描述（detail_desc），则追加
    if row["detail_desc"]:
        description += f"\nDetails: {row['detail_desc']}"

    return description



# =========================
# Article feature pipeline / 商品特征处理流水线
# =========================

def compute_features_articles(df: pl.DataFrame) -> pl.DataFrame:
    """
    EN:
    Create derived features for the articles table:
      1) Normalize `article_id` to string
      2) Create `prod_name_length`
      3) Create `article_description` for embedding
      4) Add `image_url`
      5) Drop columns that contain ANY nulls (strict cleaning)
      6) Drop selected columns (detail_desc, detail_desc_length) if present

    ZH:
    为商品表生成特征：
      1) `article_id` 统一为字符串
      2) 生成 `prod_name_length`
      3) 生成用于 embedding 的 `article_description`
      4) 生成 `image_url`
      5) 严格清洗：任何包含 null 的列都会被删除
      6) 删除指定列（detail_desc, detail_desc_length），如果存在

    Important behavior / 重要行为说明:
      - Step (5) is *very aggressive*: if a column has *any* null across rows,
        the entire column is removed. This may drop useful features unexpectedly.
      - This function currently evaluates null-ness column by column with `df[col]`,
        which can be heavy on wide tables.

    Args / 参数:
      df: Input Polars DataFrame containing article attributes.

    Returns / 返回:
      pl.DataFrame: Feature-enriched and cleaned dataframe.
    """
    # EN: Add derived columns in a single with_columns call for clarity.
    # ZH: 用一次 with_columns 加入派生列，便于维护
    df = df.with_columns(
        [
            # EN: Normalize id type
            # ZH: 统一 ID 类型
            get_article_id(df).alias("article_id"),

            # EN: Simple text length feature
            # ZH: 商品名长度特征
            create_prod_name_length(df).alias("prod_name_length"),

            # EN: Build an embedding-ready description (per row)
            # ZH: 构造可用于 embedding 的描述文本（逐行）
            pl.struct(df.columns)
            .map_elements(create_article_description)
            .alias("article_description"),
        ]
    )

    # EN: Add full image URLs derived from article_id.
    # ZH: 通过 article_id 拼接图片 URL
    # Note: `get_image_url` is defined later; Python allows referencing it as long
    # as the function is defined before runtime execution hits this line.
    df = df.with_columns(image_url=pl.col("article_id").map_elements(get_image_url))

    # EN: Drop any column that contains at least one null value (strict cleanup).
    # ZH: 删除“存在任意 null”的列（非常严格）
    df = df.select([col for col in df.columns if not df[col].is_null().any()])

    # EN: Explicitly remove columns we do not want to keep (if they exist).
    # ZH: 显式剔除不需要保留的列（若存在）
    columns_to_drop = ["detail_desc", "detail_desc_length"]
    existing_columns = df.columns
    columns_to_keep = [col for col in existing_columns if col not in columns_to_drop]

    return df.select(columns_to_keep)

# =========================
# Embedding generation / 生成向量特征
# =========================
def generate_embeddings_for_dataframe(
    df: pl.DataFrame, text_column: str, model: SentenceTransformer, batch_size: int = 32
) -> pl.DataFrame:
    """
    EN:
    Generate embeddings for a text column in a Polars DataFrame using a SentenceTransformer.
    The function:
      - converts the text column to a Python list
      - batches inference calls to `model.encode`
      - stores embeddings back into a new Polars column named `embeddings`

    ZH:
    使用 SentenceTransformer 对 Polars DataFrame 中的文本列生成向量：
      - 先把文本列转成 Python list
      - 按 batch 调用 `model.encode`
      - 把向量写回 DataFrame 的新列 `embeddings`

    Production notes / 生产级注意点:
      1) Memory / 内存：
         `texts = df[text_column].to_list()` 会把整列拉到 driver 内存，
         对超大表不适合。大规模场景建议分块读取或用惰性/流式方案。
      2) Embedding type / 向量类型：
         `model.encode` 通常返回 numpy array；这里 `.tolist()` 转成嵌套 list，
         Polars 会以 List 列存储（便于后续写 parquet/向量库）。
      3) Logging noise / 日志噪音：
         HuggingFace/transformers 有时会输出 stdout，这里用 contextmanager 抑制。
      4) Device / 设备：
         这里使用 `device=model.device`，假设 model 已正确放到 cuda/cpu。
      5) Column name / 列名：
         新列名是 `embeddings`（复数）。如果你下游约定是 `embedding`，需要一致。

    Args / 参数:
      df: Input Polars DataFrame.
      text_column: Column containing the text to embed.
      model: SentenceTransformer model instance.
      batch_size: How many rows per encode call.

    Returns / 返回:
      pl.DataFrame: Original df + `embeddings` column.
    """

    @contextlib.contextmanager
    def suppress_stdout():
        """
        EN:
        Temporarily redirect stdout to a buffer to suppress noisy prints from
        downstream libraries.

        ZH:
        临时把 stdout 重定向到缓冲区，用来屏蔽底层库的噪音输出。
        """
        new_stdout = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = new_stdout
        try:
            yield new_stdout
        finally:
            sys.stdout = old_stdout
    
    # EN: Progress bar over total rows for better UX in notebooks/jobs.
    # ZH: 进度条，提升 notebook/作业可观测性
    total_rows = len(df)
    pbar = tqdm(total=total_rows, desc="Generating embeddings")

    # EN: Convert text column to Python list for batching.
    # ZH: 把文本列拉到本地 list，方便 batch 推理（注意大表内存）
    texts = df[text_column].to_list()

    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        # EN: Slice a batch
        # ZH: 切一个 batch
        batch_texts = texts[i : i + batch_size]

        # EN: Suppress stdout during encode to avoid noisy logs.
        # ZH: 推理时屏蔽 stdout，避免输出污染日志
        with suppress_stdout():
            batch_embeddings = model.encode(
                batch_texts, device=model.device, show_progress_bar=False # EN: We already use tqdm outside / ZH: 外层已有进度条
            )
        # EN: Ensure embeddings are JSON/Polars-friendly by converting to Python lists.
        # ZH: 转成 Python list，便于 Polars/JSON/Parquet 存储
        all_embeddings.extend(batch_embeddings.tolist())
        pbar.update(len(batch_texts))
    
    # EN: Attach embeddings as a new Series column.
    # ZH: 将 embedding 写回 DataFrame 新列
    df_with_embeddings = df.with_columns(embeddings=pl.Series(all_embeddings))

    pbar.close()

    return df_with_embeddings



# =========================
# Image URL builder / 图片 URL 构造
# =========================
def get_image_url(article_id):
    """
    EN:
    Convert an article_id into the full image URL used by the dataset repository.

    URL pattern / URL 模式:
      {url_start}{folder}/0{image_name}.jpg
    where:
      - folder = first 2 chars of article_id string

    ZH:
    将 article_id 转为数据集仓库中的图片 URL。
    规则：
      {url_start}{folder}/0{image_name}.jpg
    其中：
      - folder = article_id 字符串前两位

    Assumptions / 假设:
      - article_id can be safely stringified
      - article_id has at least 2 characters (otherwise folder slicing is short)

    Returns / 返回:
      str: image URL
    """
    url_start = "https://repo.hops.works/dev/jdowling/h-and-m/images/0"

    # EN: Convert to string to support slicing and concatenation.
    # ZH: 转成字符串，便于切片/拼接
    article_id_str = str(article_id)

    # EN: Folder is the first 2 digits/characters.
    # ZH: 目录是前两位
    folder = article_id_str[:2]


    # EN: The filename uses the full id.
    # ZH: 文件名使用完整 id
    image_name = article_id_str

    return f"{url_start}{folder}/0{image_name}.jpg"
