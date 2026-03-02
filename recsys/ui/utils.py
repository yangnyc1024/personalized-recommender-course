import re
from io import BytesIO

import requests
import streamlit as st
from PIL import Image, UnidentifiedImageError

from recsys import hopsworks_integration
from recsys.config import settings

def print_header(text, font_size=22):
    """
    EN:
    Render a styled header in the Streamlit UI using HTML-based markdown.
    This function is primarily used for product-level UI presentation
    to ensure consistent typography across recommendation sections.

    Parameters:
    - text (str): The header text to render.
    - font_size (int): Font size in pixels (default: 22).

    Design Notes:
    - Uses unsafe_allow_html=True for richer styling control.
    - Should not be used for untrusted user input (XSS risk in production).

    CN:
    使用 HTML Markdown 在 Streamlit 页面中渲染带样式的标题。
    该函数用于产品级 UI 展示，确保推荐模块之间的标题风格统一。

    参数：
    - text (str): 要展示的标题文本
    - font_size (int): 字体大小（默认 22 像素）

    设计说明：
    - 使用 unsafe_allow_html=True 以支持样式控制
    - 生产环境中避免渲染未经清洗的用户输入（防止 XSS 风险）
    """ 
    res = f'<span style="font-size: {font_size}px;">{text}</span>'
    st.markdown(res, unsafe_allow_html=True)


@st.cache_data()
def fetch_and_process_image(image_url, width=200, height=300):
    """
    EN:
    Fetch an image from a remote URL and resize it for UI display.

    This function is cached using st.cache_data to:
    - Avoid repeated network calls
    - Reduce latency in recommendation page rendering
    - Improve frontend responsiveness

    Processing Steps:
    1. HTTP GET request to fetch the image
    2. Convert bytes into PIL Image object
    3. Resize using high-quality LANCZOS resampling

    Returns:
    - PIL.Image object (resized)
    - None if the image cannot be retrieved or processed

    Production Considerations:
    - Handles corrupted image formats
    - Handles network errors gracefully
    - Prevents UI crash due to broken images

    CN:
    从远程 URL 获取商品图片并进行尺寸缩放，用于推荐界面展示。

    使用 st.cache_data 缓存的原因：
    - 避免重复网络请求
    - 降低页面加载延迟
    - 提升推荐页面交互体验

    处理流程：
    1. 发送 HTTP 请求获取图片
    2. 将字节流转换为 PIL Image 对象
    3. 使用 LANCZOS 高质量算法进行缩放

    返回：
    - 处理后的 PIL 图片对象
    - 若失败则返回 None

    生产环境考虑：
    - 捕获损坏图片异常
    - 捕获网络异常
    - 防止图片错误导致 UI 崩溃
    """
    try:
        response = requests.get(image_url)
        img = Image.open(BytesIO(response.content))
        img = img.resize((width, height), Image.LANCZOS)
        return img
    except (UnidentifiedImageError, requests.RequestException, IOError):
        return None


def process_description(description):
    """
    EN:
    Extract structured product details from a raw text description.

    This function uses regex parsing to isolate the section starting
    with "Details:" in the product description.

    Use Case in Recommender System:
    - Improve product card readability
    - Extract meaningful structured snippet for ranking explanation
    - Support UI-level summarization

    Returns:
    - Extracted details string
    - Default fallback message if pattern not found

    CN:
    从原始商品描述中提取结构化的“Details”部分内容。

    使用正则表达式匹配以 “Details:” 开头的段落。

    在推荐系统中的用途：
    - 优化商品卡片展示内容
    - 提取可用于解释模型推荐的商品特征片段
    - 提升用户可读性

    返回：
    - 提取出的细节字符串
    - 若未匹配到则返回默认提示
    """
    details_match = re.search(r"Details: (.+?)(?:\n|$)", description)
    return details_match.group(1) if details_match else "No details available."


def get_item_image_url(item_id, articles_fv):
    """
    EN:
    Retrieve the image URL for a given item from Hopsworks Feature View.

    Parameters:
    - item_id: Article identifier
    - articles_fv: FeatureView instance (Hopsworks)

    Workflow:
    1. Query feature store by primary key (article_id)
    2. Retrieve feature vector
    3. Return image_url (assumed to be the last feature)

    Production Note:
    - If schema changes (e.g., image_url position changes),
      this logic must be updated.
    - Ideally, explicit column selection is safer than relying on index.

    CN:
    从 Hopsworks Feature View 中获取指定商品的图片 URL。

    参数：
    - item_id: 商品 ID
    - articles_fv: Hopsworks FeatureView 实例

    处理流程：
    1. 使用 article_id 查询特征向量
    2. 返回 feature vector 中的图片 URL（当前假设为最后一个字段）

    生产环境注意：
    - 若 Feature View schema 发生变更，索引可能失效
    - 建议生产中使用显式字段名而非位置索引
    """
    article_feature_view = articles_fv.get_feature_vector({"article_id": item_id})
    if not article_feature_view:
        return None

    return article_feature_view[-1]


@st.cache_resource()
def get_deployments():
    """
    EN:
    Initialize and retrieve model serving deployments for the recommendation pipeline.

    This function performs the following:
    1. Connects to Hopsworks project and feature store
    2. Loads the 'articles' feature view
    3. Retrieves:
        - Query Tower model deployment
        - Ranking model deployment
    4. Starts both deployments if not already running

    Caching Strategy:
    - Uses st.cache_resource because model serving connections
      are heavy-weight resources.
    - Ensures models are initialized once per Streamlit session.

    Architectural Context:
    - Query Model (Two-Tower): Generates candidate embeddings
    - Ranking Model: Re-ranks retrieved candidates
    - Feature Store: Provides consistent online feature retrieval

    This function is the core integration bridge between:
    UI layer → Feature Store → Online Model Serving

    CN:
    初始化并获取推荐系统线上部署的模型服务实例。

    执行步骤：
    1. 连接 Hopsworks 项目和 Feature Store
    2. 加载 articles Feature View
    3. 获取：
        - Two-Tower Query 模型部署
        - Ranking 模型部署
    4. 启动模型服务（若未运行）

    缓存策略：
    - 使用 st.cache_resource 缓存重量级资源
    - 避免每次页面刷新重复初始化模型连接

    系统架构角色：
    - Query 模型：生成候选商品 embedding
    - Ranking 模型：对候选商品重新排序
    - Feature Store：提供一致性的在线特征

    该函数是 UI → 特征存储 → 在线模型服务 的核心桥梁
    """
    project, fs = hopsworks_integration.get_feature_store()

    ms = project.get_model_serving()

    articles_fv = fs.get_feature_view(
        name="articles",
        version=1,
    )

    query_model_deployment = ms.get_deployment(
        hopsworks_integration.two_tower_serving.HopsworksQueryModel.deployment_name
    )

    ranking_deployment = ms.get_deployment(
        settings.RANKING_MODEL_TYPE
    )

    ranking_deployment.start(await_running=180)
    query_model_deployment.start(await_running=180)

    return articles_fv, ranking_deployment, query_model_deployment
