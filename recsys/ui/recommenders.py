import time
from datetime import datetime

import streamlit as st
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from sentence_transformers import SentenceTransformer

from recsys.config import settings

from .feature_group_updater import get_fg_updater
from .interaction_tracker import get_tracker
from .utils import (
    fetch_and_process_image,
    get_item_image_url,
    print_header,
    process_description,
)


def initialize_llm_state():
    """
    Initialize all necessary Streamlit session state variables used by the LLM recommender UI.

    EN:
    - Streamlit's `st.session_state` persists across reruns within the same user session.
    - This function ensures required keys exist, avoiding KeyError and enabling idempotent reruns.

    ZH:
    - Streamlit 的 `st.session_state` 会在同一用户会话的多次 rerun 之间持久化。
    - 该函数确保关键字段存在，避免 KeyError，并保证多次 rerun 下逻辑可重复执行（幂等）。
    """
    # EN: Store the displayed LLM recommendations grouped by category (emoji, category, list-of-items).
    # ZH: 存放 LLM 推荐结果（按类别组织：emoji、category、items 列表）。
    if "llm_recommendations" not in st.session_state:
        st.session_state.llm_recommendations = []

    # EN: A short, user-facing summary/tips string returned by the LLM.
    # ZH: LLM 返回的穿搭总结/建议（面向用户展示）。
    if "outfit_summary" not in st.session_state:
        st.session_state.outfit_summary = ""

    # EN: Extra candidate items used for replacement when a displayed item is purchased/removed.
    # ZH: 备用候选集：当某个展示 item 被购买/移除时，用于补位。
    if "llm_extra_items" not in st.session_state:
        st.session_state.llm_extra_items = {}


def display_item(item_id, score, articles_fv, customer_id, tracker, source):
    """
    Display a single recommended item card for the customer-based recommender flow.

    EN:
    - Renders item image, score, and interactive actions (View Details / Buy).
    - Logs user interactions via `tracker` and, on purchase, writes a transaction to the feature store.

    ZH:
    - 渲染单个推荐商品卡片：图片、分数以及交互按钮（查看详情 / 购买）。
    - 通过 `tracker` 记录用户行为；购买时写入 feature store 的交易记录。
    """
    # EN: Resolve the image URL from the feature vector store and fetch the image.
    # ZH: 从特征向量存储中解析商品图片 URL，并拉取/处理图片。
    image_url = get_item_image_url(item_id, articles_fv)
    img = fetch_and_process_image(image_url)


    # EN: Only render UI if image fetch succeeded (keeps layout clean).
    # ZH: 仅在图片成功获取时渲染 UI（避免空白占位影响布局）。
    if img:
        st.image(img, use_column_width=True)
        st.write(f"**🎯 Score:** {score:.4f}")

        # -------------------------
        # View Details interaction
        # -------------------------
        # EN: Use a unique button key to avoid Streamlit key collisions across repeated components.
        # ZH: 使用唯一 key，避免 Streamlit 在重复组件场景下的 key 冲突。
        details_key = f"{source}_details_{item_id}"
        if st.button("📝 View Details", key=details_key):
            # EN: Track click/view intent.
            # ZH: 记录点击/查看详情行为。
            tracker.track(customer_id, item_id, "click")
            with st.expander("Item Details", expanded=True):
                # EN: Retrieve the article feature vector and take the description field (index -2).
                #     NOTE: This indexing depends on your FeatureView schema; keep stable across versions.
                # ZH: 获取 article 的特征向量，并取描述字段（索引 -2）。
                #     注意：该索引依赖 FeatureView 的 schema，需要版本稳定。
                description = process_description(
                    articles_fv.get_feature_vector({"article_id": item_id})[-2]
                )
                st.write(description)


        # -------------------------
        # Buy interaction
        # -------------------------
        buy_key = f"{source}_buy_{item_id}"
        if st.button("🛒 Buy", key=buy_key):
            # EN: Track purchase event immediately (even if feature-store write fails).
            # ZH: 先记录购买行为（即便后续写入 feature store 失败也保留行为日志）。
            tracker.track(customer_id, item_id, "purchase")

            # EN: Insert a transaction into the feature group for downstream training / analytics.
            # ZH: 写入交易记录到 feature group，用于后续训练 / 分析。
            fg_updater = get_fg_updater()
            purchase_data = {"customer_id": customer_id, "article_id": item_id}

            if fg_updater.insert_transaction(purchase_data):
                # EN: Rerun to refresh UI (e.g., remove purchased item from display).
                # ZH: rerun 刷新页面（例如将已购买商品从展示中移除）。
                st.success(f"✅ Item {item_id} purchased!")
                st.experimental_rerun()
            else:
                # EN: Interaction is still tracked, but the transaction write failed.
                # ZH: 行为已记录，但交易写入失败。
                st.error("Failed to record transaction, but purchase was tracked")


def customer_recommendations(
    articles_fv,
    ranking_deployment,
    query_model_deployment,
    customer_id,
    max_retries: int = 5,
    retry_delay: int = 30,
):
    """
    Render and manage the customer-based (two-tower / ranking) recommendation flow.

    EN:
    - Pulls ranked recommendations from `query_model_deployment`.
    - Uses retry to handle cold-start scaling (deployment scaling from 0).
    - Filters out items already purchased, tracks exposure (shown items), and renders a 3x4 grid.

    ZH:
    - 从 `query_model_deployment` 获取排序后的推荐结果。
    - 通过重试机制处理“冷启动扩容”（实例从 0 扩容导致的短期不可用）。
    - 过滤已购买商品，记录曝光（展示的 items），并以 3x4 网格渲染。
    """
    tracker = get_tracker()


    # EN: Initialize state for customer recommendations and timing metadata.
    # ZH: 初始化 session state：用户推荐列表与预测时间戳。
    if "customer_recs" not in st.session_state:
        st.session_state.customer_recs = []
        st.session_state.prediction_time = None

    # EN: Fetch new recommendations when:
    #   1) user clicks the button, OR
    #   2) there are no cached recommendations, OR
    #   3) customer_id changed since last run.
    # ZH: 在以下情况下重新拉取推荐：
    #   1) 点击按钮；或
    #   2) 还没有缓存推荐；或
    #   3) customer_id 发生变化。
    if (
        st.sidebar.button("Get Recommendations", key="get_recommendations_button")
        or not st.session_state.customer_recs
        or "last_customer_id" not in st.session_state
        or st.session_state.last_customer_id != customer_id
    ):
        with st.spinner("🔮 Getting recommendations..."):
            # EN: Use ISO-like timestamp with microseconds to reflect precise request time.
            # ZH: 使用带微秒的时间戳，便于精确记录本次请求时间。
            current_time = datetime.now()
            formatted_timestamp = current_time.strftime("%Y-%m-%dT%H:%M:%S.%f")

            st.session_state.prediction_time = formatted_timestamp
            st.session_state.last_customer_id = customer_id

            # EN: Construct deployment input. Some deployments may use transaction_date as contextual feature.
            # ZH: 构造部署输入。有些服务会将 transaction_date 作为上下文特征。
            deployment_input = [
                {"customer_id": customer_id, "transaction_date": formatted_timestamp}
            ]
            warning_placeholder = None

            # EN: Retry loop for transient failures (e.g., deployment scaling).
            # ZH: 重试循环处理短暂失败（例如服务扩容期间不可用）。
            for attempt in range(max_retries):
                try:
                    # EN: Expected schema: {"predictions": {"ranking": [(score, item_id), ...]}}
                    # ZH: 期望返回结构：{"predictions": {"ranking": [(score, item_id), ...]}}
                    prediction = query_model_deployment.predict(
                        inputs=deployment_input
                    )["predictions"]["ranking"]
                    if warning_placeholder:
                        warning_placeholder.empty()
                    break
                except Exception as e:
                    if attempt < max_retries - 1:
                        warning_placeholder = st.warning(
                            f"⚠️ Failed to call the H&M recommender deployment. It's probably scaling from 0 to +1 instances, which may take 1-2 minutes. Retrying in {retry_delay} seconds..."
                        )
                        time.sleep(retry_delay)
                    else:
                        st.error(
                            f"❌ Failed to get predictions after {max_retries} retries"
                        )
                        raise e

            # EN: Filter out items already purchased (or otherwise suppressed by business rules).
            # ZH: 过滤已购买（或被业务规则抑制）的商品。
            available_items = [
                (item_id, score)
                for score, item_id in prediction
                if tracker.should_show_item(customer_id, item_id)
            ]

            # EN: Persist top-N display items; keep extras for replacement.
            # ZH: 保存前 N 个用于展示；其余保留用于补位替换。
            st.session_state.customer_recs = available_items[:12]
            st.session_state.extra_recs = available_items[12:]

            # EN: Track exposure for displayed items (impressions).
            # ZH: 记录曝光（展示给用户的 items）。
            tracker.track_shown_items(
                customer_id,
                [(item_id, score) for item_id, score in st.session_state.customer_recs],
            )

            st.sidebar.success("✅ Got new recommendations")

    # EN: Render header and empty-state message.
    # ZH: 渲染标题与空结果提示。
    print_header("📝 Top 12 Recommendations:")

    if not st.session_state.customer_recs:
        st.warning(
            "No recommendations available. Click 'Get Recommendations' to start."
        )
        return

    # EN: Display items in a 3x4 grid (12 slots).
    # ZH: 以 3x4 网格展示（12 个位置）。
    for row in range(3):
        cols = st.columns(4)
        for col in range(4):
            idx = row * 4 + col
            if idx < len(st.session_state.customer_recs):
                item_id, score = st.session_state.customer_recs[idx]
                # EN: Double-check suppression (in case purchase happened since fetching).
                # ZH: 再次检查是否应展示（可能在拉取之后发生购买）。
                if tracker.should_show_item(customer_id, item_id):
                    with cols[col]:
                        display_item(
                            item_id,
                            score,
                            articles_fv,
                            customer_id,
                            tracker,
                            "customer",
                        )
                else:
                    # EN: Replace purchased/suppressed item with next extra candidate if available.
                    # ZH: 若该 item 已购买/被抑制，则用备用候选补位。
                    if st.session_state.extra_recs:
                        new_item = st.session_state.extra_recs.pop(0)
                        st.session_state.customer_recs.append(new_item)

                    # EN: Remove the suppressed item and rerun to repaint the grid correctly.
                    # ZH: 移除被抑制 item，并 rerun 以正确重绘网格。
                    st.session_state.customer_recs.pop(idx)
                    st.experimental_rerun()


def get_fashion_chain(api_key):
    """
    Build a LangChain LLMChain for fashion-item generation.

    EN:
    - Uses OpenAI chat model with a strongly formatted prompt for deterministic parsing.
    - Output format is constrained: "<emoji> <category> @ <description> | ... | <summary>"

    ZH:
    - 构建用于“生成穿搭必备单品”的 LangChain LLMChain。
    - 通过强约束输出格式，方便后续解析："<emoji> <category> @ <description> | ... | <summary>"
    """
    # EN: Initialize the chat model; keep temperature moderate for diversity while maintaining structure.
    # ZH: 初始化 Chat 模型；temperature 适中，兼顾多样性与结构稳定性。
    model = ChatOpenAI(
        model_name=settings.OPENAI_MODEL_ID,
        temperature=0.7,
        openai_api_key=api_key,
    )
    # EN: Prompt designed to:
    #   1) encode user intent + gender,
    #   2) generate 3-5 items,
    #   3) produce parseable, embedding-friendly descriptions,
    #   4) end with a styling summary.
    # ZH: Prompt 设计目标：
    #   1) 融合用户需求与性别，
    #   2) 生成 3-5 个单品，
    #   3) 描述足够细致（便于 embedding 检索），
    #   4) 最后输出穿搭总结与建议。
    template = """
    You are a fashion recommender for H&M. 
    
    Customer request: {user_input}
    
    Gender: {gender}
    
    Generate 3-5 necessary fashion items with detailed descriptions, tailored for an H&M-style dataset and appropriate for the specified gender. 
    Each item description should be specific, suitable for creating embeddings, and relevant to the gender. 
    
    STRICTLY FOLLOW the next response format:
    <emoji> <item 1 category> @ <item 1 description> | <emoji> <item 2 category> @ <item 2 description> | <emoji> <item 3 category> @ <item 3 description> | <Additional items if necessary> | <BRIEF OUTFIT SUMMARY AND STYLING TIPS WITH EMOJIS>
    
    Example for male gender:
    👖 Pants @ Slim-fit dark wash jeans with subtle distressing | 👕 Top @ Classic white cotton polo shirt with embroidered logo | 👟 Footwear @ Navy canvas sneakers with white soles | 🧥 Outerwear @ Lightweight olive green bomber jacket | 🕶️👔 Versatile casual look! Mix and match for various occasions. Add accessories for personal flair! 💼⌚
    
    Example for female gender:
    👗 Dress @ Floral print wrap dress with flutter sleeves | 👠 Footwear @ Strappy nude block heel sandals | 👜 Accessory @ Woven straw tote bag with leather handles | 🧥 Outerwear @ Cropped denim jacket with raw hem | 🌸👒 Perfect for a summer day out! Layer with the jacket for cooler evenings. Add a wide-brim hat for extra style! 💃🏻🕶️
    
    Ensure each item category has a relevant emoji, each item description is detailed, unique, and appropriate for the specified gender. 
    Make sure to take into account the gender when selecting items and descriptions. 
    The final section should provide a brief summary and styling tips with relevant emojis. Tailor your recommendations to the specified gender.
    """

    # EN: PromptTemplate defines variables; LLMChain binds model + prompt into a runnable chain.
    # ZH: PromptTemplate 定义变量；LLMChain 将 model + prompt 组合为可运行链路。
    prompt = PromptTemplate(
        input_variables=["user_input", "gender"],
        template=template,
    )
    fashion_chain = LLMChain(llm=model, prompt=prompt, verbose=True)
    return fashion_chain


def get_fashion_recommendations(user_input, fashion_chain, gender):
    """
    Call LLMChain, parse the structured response into (emoji, category, description) tuples.

    EN:
    - Parses items separated by " | ".
    - Splits each item with " @ " into "<emoji> <category>" and "<description>".
    - Robust to minor formatting drift with a fallback tuple.

    ZH:
    - 使用 " | " 分割条目。
    - 每条用 " @ " 分割为 "<emoji> <category>" 与 "<description>"。
    - 对少量格式漂移做容错处理，避免解析失败导致整体崩溃。
    """
    response = fashion_chain.run(user_input=user_input, gender=gender)
    items = response.strip().split(" | ")

    # EN: The last segment is expected to be the outfit summary & styling tips.
    # ZH: 最后一段期望为穿搭总结与建议。
    outfit_summary = items[-1] if len(items) > 1 else "No summary available."
    item_descriptions = items[:-1] if len(items) > 1 else items

    parsed_items = []
    for item in item_descriptions:
        try:
            emoji_category, description = item.split(" @ ", 1)
            emoji, category = emoji_category.split(" ", 1)
            parsed_items.append((emoji, category, description))
        except ValueError:
            parsed_items.append(("🔷", "Item", item))

    return parsed_items, outfit_summary


def display_llm_item(item_data, col, articles_fv, customer_id, tracker):
    """
    Display a single LLM-driven recommendation item (nearest neighbor from embeddings) and handle interactions.

    EN:
    - `item_data` is (description, item), where `item` comes from `articles_fv.find_neighbors`.
    - Renders image, details, and buy flow; returns True if purchased to trigger replacement logic.

    ZH:
    - `item_data` 结构为 (description, item)，其中 item 来自 `articles_fv.find_neighbors` 的近邻结果。
    - 渲染图片、详情与购买流程；若购买成功则返回 True，便于上层触发补位逻辑。
    """
    description, item = item_data
    
    # EN: Neighbor items typically have a schema like (article_id, distance/score, ...).
    #     Here we assume item[0] is article_id (as used elsewhere in this file).
    # ZH: 近邻结果常见结构类似 (article_id, distance/score, ...)。
    #     这里假设 item[0] 是 article_id（与本文件其他地方一致）。
    
    item_id = str(item[0])

    image_url = get_item_image_url(item_id, articles_fv)
    img = fetch_and_process_image(image_url)
    
    # EN: If no image, skip rendering this card (caller will keep/replace accordingly).
    # ZH: 图片缺失则跳过渲染（由上层决定是否保留/替换）。
    if not img:
        return False

    col.image(img, use_column_width=True)

    # View Details button
    if col.button("📝 View Details", key=f"llm_details_{item_id}"):
        tracker.track(customer_id, item_id, "click")
        with col.expander("Item Details", expanded=True):
            col.write(process_description(item[-2]))

    # -------------------------
    # Buy interaction
    # -------------------------
    if col.button("🛒 Buy", key=f"llm_buy_{item_id}"):
        # Track interaction
        tracker.track(customer_id, item_id, "purchase")

        # Insert transaction
        fg_updater = get_fg_updater()
        purchase_data = {"customer_id": customer_id, "article_id": item_id}

        if fg_updater.insert_transaction(purchase_data):
            st.success(f"✅ Item {item_id} purchased!")
            return True
        else:
            st.error("Failed to record transaction, but purchase was tracked")

    return False


def display_category_items(emoji, category, items, articles_fv, customer_id, tracker):
    """
    Display a category block for LLM recommendations (5 items per row) and handle purchase reruns.

    EN:
    - Intended as a reusable helper: show header + recommended description + grid of items.
    - Returns:
        (need_rerun, remaining_items)
      where `need_rerun` becomes True if any item was purchased.

    ZH:
    - 用于渲染“某一类别”的 LLM 推荐：标题 + 推荐理由(描述) + 网格展示。
    - 返回：
        (need_rerun, remaining_items)
      若发生购买则 need_rerun=True，remaining_items 是仍需保留展示的 items。
    """
    st.markdown(f"## {emoji} {category}")

    if items:
        # EN: `items[0][0]` is the LLM-generated description associated with this category.
        # ZH: `items[0][0]` 是该类别对应的 LLM 生成描述（推荐理由/语义描述）。
        st.write(f"**Recommendation: {items[0][0]}**")

        # EN: Layout config: show 5 items per row.
        # ZH: 布局配置：每行展示 5 个商品。
        items_per_row = 5
        num_rows = (len(items) + items_per_row - 1) // items_per_row

        need_rerun = False
        remaining_items = []

        # EN: Render row by row to keep a consistent grid.
        # ZH: 按行渲染，保持稳定网格结构。
        for row in range(num_rows):
            start_idx = row * items_per_row
            end_idx = min(start_idx + items_per_row, len(items))
            row_items = items[start_idx:end_idx]

            cols = st.columns(items_per_row)

            for idx, item_data in enumerate(row_items):
                if tracker.should_show_item(customer_id, item_data[1][0]):
                    with cols[idx]:
                        if display_llm_item(
                            item_data, cols[idx], articles_fv, customer_id, tracker
                        ):
                            need_rerun = True
                        else:
                            remaining_items.append(item_data)

        st.markdown("---")
        return need_rerun, remaining_items
    return False, []


def llm_recommendations(articles_fv, api_key, customer_id):
    """
    Main UI entry for LLM-based recommendations + embedding-based retrieval of similar H&M items.

    EN (end-to-end flow):
    1) User selects gender + a predefined prompt (or custom input)
    2) LLM generates 3-5 item "slots" with embedding-friendly descriptions
    3) For each description, embed it (SentenceTransformer) and fetch kNN from `articles_fv`
    4) Display top-5 per slot; keep extras for replacement if user purchases an item
    5) Track shown items (impressions) and user interactions (click/purchase)

    ZH（端到端流程）：
    1) 用户选择性别 + 选择预设需求（或自定义输入）
    2) LLM 生成 3-5 个“单品槽位”，每个带适合做 embedding 的详细描述
    3) 对每个描述做向量化（SentenceTransformer），并在 `articles_fv` 上做近邻检索
    4) 每个槽位展示 top-5；其余作为备用候选，用于购买后的补位
    5) 记录曝光（shown items）与交互（点击/购买）
    """
    st.write("🤖 LLM Fashion Recommender")

    # Initialize session state
    # EN: Ensure all required keys exist before any UI logic.
    # ZH: 在 UI 逻辑开始前，确保 session_state 字段齐全。
    initialize_llm_state()

    tracker = get_tracker()
    # EN: Local embedding model used to convert LLM descriptions into vectors for similarity search.
    # ZH: 本地 embedding 模型：将 LLM 的描述转为向量，用于相似检索。
    embedding_model = SentenceTransformer(settings.FEATURES_EMBEDDING_MODEL_ID)

    # EN: Gender is passed to the LLM prompt to tailor categories/descriptions.
    # ZH: 性别会传给 LLM，用于定制推荐类别与描述。
    gender = st.selectbox("Select gender:", ("Male", "Female"))


    # EN: Provide UX-friendly preset prompts; allow custom input as well.
    # ZH: 提供预设场景便于体验，也允许自定义输入。
    input_options = [
        "I'm going to the beach for a week-long vacation. What items do I need?",
        "I have a formal winter wedding to attend next month. What should I wear?",
        "I'm starting a new job at a tech startup with a casual dress code. What items should I add to my wardrobe?",
        "Custom input",
    ]

    selected_input = st.selectbox(
        "Choose your fashion need or enter a custom one:", input_options
    )

    user_request = ""
    if selected_input == "Custom input":
        user_request = st.text_input("Enter your custom fashion need:")
    else:
        user_request = selected_input

    # EN: Only run generation when user clicks button AND there is a request string.
    # ZH: 仅在点击按钮且输入非空时触发生成。
    if st.button("Get LLM Recommendations") and user_request:
        with st.spinner("Generating recommendations..."):
            try:
                fashion_chain = get_fashion_chain(api_key)
                item_recommendations, summary = get_fashion_recommendations(
                    user_request, fashion_chain, gender
                )

                # EN: Clear previous results to avoid mixing old and new UI state.
                # ZH: 清空上一次推荐结果，避免新旧混杂。
                st.session_state.llm_recommendations = []
                st.session_state.llm_extra_items = {}
                st.session_state.outfit_summary = summary

                # EN: For each (emoji, category, description) slot, retrieve similar items.
                # ZH: 对每个（emoji、category、description）槽位做相似检索，拿到候选商品。
                for emoji, category, description in item_recommendations:
                    similar_items = get_similar_items(
                        description, embedding_model, articles_fv
                    )
                    shown_items = []
                    extra_items = []

                    # EN: Split retrieved items into those displayed now (top 5) and extras (for replacement).
                    # ZH: 将检索结果分成：展示（最多 5 个）与备用（补位用）。
                    for item in similar_items:
                        if len(shown_items) < 5 and tracker.should_show_item(
                            customer_id, item[0]
                        ):
                            shown_items.append((description, item))
                        elif tracker.should_show_item(customer_id, item[0]):
                            extra_items.append((description, item))

                    if shown_items:
                        st.session_state.llm_recommendations.append(
                            (emoji, category, shown_items)
                        )
                        st.session_state.llm_extra_items[category] = extra_items

                        # Track shown items
                        tracker.track_shown_items(
                            customer_id, [(item[1][0], 0.0) for item in shown_items]
                        )

            except Exception as e:
                # EN: Surface error in UI; keep session state unchanged to avoid partial corruption.
                # ZH: 在 UI 中显示错误；尽量不破坏 session_state，避免半成品状态污染。
                st.error(f"An error occurred: {str(e)}")
                return

    # EN: Show outfit summary (LLM-generated) if available.
    # ZH: 如果有穿搭总结则展示。
    if st.session_state.outfit_summary:
        st.markdown("## 🎨 Outfit Summary")
        st.markdown(
            f"<h3 style='font-size: 20px;'>{st.session_state.outfit_summary}</h3>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

    # EN: Render recommendations grouped by category; support replacement when purchase occurs.
    # ZH: 按类别渲染推荐；购买后支持从备用候选中补位。
    updated_recommendations = []
    need_rerun = False

    for emoji, category, items in st.session_state.llm_recommendations:
        if not items:
            continue

        st.markdown(f"## {emoji} {category}")
        st.write(f"**Recommendation: {items[0][0]}**")

        # EN: Grid columns: up to 5 columns to match top-5 display target.
        # ZH: 网格列数：最多 5 列，对齐“每类最多展示 5 个”的目标。
        n_items = len(items)
        n_cols = min(5, n_items)
        cols = st.columns(n_cols)

        # Track which items to keep
        remaining_items = []
        category_updated = False

        # EN: Display items; if purchased, attempt to replace from extras for this category.
        # ZH: 展示 items；若购买成功，则从该类别的备用候选中补位。
        for idx, item_data in enumerate(items):
            item_id = item_data[1][0]

            # Only show if not purchased
            if tracker.should_show_item(customer_id, item_id):
                with cols[idx % n_cols]:
                    # Display and handle purchase
                    was_purchased = display_llm_item(
                        item_data, cols[idx % n_cols], articles_fv, customer_id, tracker
                    )

                    if was_purchased:
                        # Item was purchased, try to get replacement
                        category_updated = True
                        extra_items = st.session_state.llm_extra_items.get(category, [])

                        if extra_items:
                            # Add replacement item from extras
                            new_item = extra_items.pop(0)
                            remaining_items.append(new_item)
                            st.session_state.llm_extra_items[category] = extra_items
                    else:
                        # Keep the item in display
                        remaining_items.append(item_data)

        # EN: Keep category if it still has items to show after filtering/replacements.
        # ZH: 若该类别仍有可展示 items，则保留到更新后的推荐集中。
        if remaining_items:
            updated_recommendations.append((emoji, category, remaining_items))

        if category_updated:
            need_rerun = True

        st.markdown("---")

    # EN: Apply updated state and rerun once to refresh layout after purchases.
    # ZH: 应用更新后的 state，并在发生购买时 rerun 一次以刷新布局。
    if need_rerun:
        st.session_state.llm_recommendations = updated_recommendations
        st.experimental_rerun()


def get_similar_items(description, embedding_model, articles_fv):
    """
    Retrieve similar H&M items using vector similarity against article embeddings.

    EN:
    - Encodes the LLM-generated description into an embedding.
    - Queries the feature view / vector index for k nearest neighbors.

    ZH:
    - 将 LLM 生成的描述编码成向量 embedding。
    - 在 feature view / 向量索引中执行 kNN 近邻查询，返回最相似的商品。
    """
    # EN: `encode` returns a dense vector; ensure model matches the embeddings stored in `articles_fv`.
    # ZH: `encode` 返回稠密向量；需要保证与 `articles_fv` 中存储的 embedding 模型一致。
    description_embedding = embedding_model.encode(description)

    # EN: Return top-k neighbors; downstream code expects item[0] to be article_id.
    # ZH: 返回 top-k 近邻；下游代码假设 item[0] 为 article_id。
    return articles_fv.find_neighbors(description_embedding, k=25)
