import logging

import hopsworks
from langchain import PromptTemplate, LLMChain
from langchain_core.output_parsers import BaseOutputParser
from langchain_openai import ChatOpenAI


class ScoreOutputParser(BaseOutputParser[float]):
    """
    EN: Parse the LLM output and extract a purchase probability in [0, 1].
    ZH: 解析 LLM 的输出，并提取一个位于 [0, 1] 区间内的购买概率。

    EN: This parser expects the LLM to respond using the format:
        "Probability: <float>"
    ZH: 该解析器要求 LLM 使用如下格式返回：
        "Probability: <float>"

    EN: Why a custom parser?
        - Enforces a strict output contract between LLM and downstream ranking logic.
        - Fails fast when the model responds with unexpected text.
    ZH: 为什么要自定义解析器？
        - 强制约束 LLM 与下游排序逻辑之间的输出契约（Output Contract）。
        - 当模型输出不符合预期时尽早报错，避免静默错误污染结果。
    """
    def parse(self, output) -> float:
        """
        EN: Extract the numeric probability from the LLM response and validate it.
        ZH: 从 LLM 响应中抽取数值概率并校验其合法性。

        Args:
            output:
                EN: The raw output object returned by LangChain invocation.
                    Usually a dict-like object containing a 'text' field.
                ZH: LangChain 调用返回的原始输出对象。
                    通常是一个包含 'text' 字段的类字典对象。

        Returns:
            EN: A float probability in the range [0.0, 1.0].
            ZH: 一个位于 [0.0, 1.0] 的浮点概率。

        Raises:
            ValueError:
                EN: If the expected label is missing, parsing fails, or value is out of range.
                ZH: 若缺少标签、解析失败或数值越界，则抛出异常。
        """
        # EN: LangChain commonly returns a dict with key 'text' for the generated response.
        # ZH: LangChain 常见返回结构为 dict，并用 'text' 存储生成文本。
        
        text = output['text']
        # Extract the numeric part after "Probability:"
        # EN: Contract check: we require the label "Probability:" to exist.
        # ZH: 输出契约检查：必须包含 "Probability:" 这个标签。
        if "Probability:" not in text:
            raise ValueError("Text does not contain 'Probability:' label.")
        

        # EN: Take everything after the label and strip whitespace.
        # ZH: 截取标签之后的内容，并去掉前后空白。
        probability_str = text.split("Probability:")[1].strip()

       # EN: Convert the extracted substring into a float.
        # ZH: 将抽取的字符串转换为 float。
        probability = float(probability_str)

        # Ensure the probability is in the valid range [0, 1]
        # EN: Validate numeric range to prevent invalid scores from entering ranking pipeline.
        # ZH: 校验数值范围，避免无效分数进入排序流水线。
        if not (0.0 <= probability <= 1.0):
            raise ValueError("Probability value must be between 0 and 1.")

        return probability


# EN: Prompt used to instruct the LLM to output a single probability for purchase likelihood.
# ZH: Prompt 用于指导 LLM 输出“购买概率”这一单一数值。
PROMPT_TEMPLATE = """
            You are a helpful assistant specialized in predicting customer behavior. Your task is to analyze the features of a product and predict the probability of it being purchased by a customer.

            ### Instructions:
            1. Use the provided features of the product to make your prediction.
            2. Consider the following numeric and categorical features:
               - Numeric features: These are quantitative attributes, such as numerical identifiers or measurements.
               - Categorical features: These describe qualitative aspects, like product category, color, and material.
            3. Your response should only include the probability of purchase for the positive class (e.g., likelihood of being purchased), as a value between 0 and 1.

            ### Product and User Features:
            Numeric features:
            - Age: {age}
            - Month Sin: {month_sin}
            - Month Cos: {month_cos}

            Categorical features:
            - Product Type: {product_type_name}
            - Product Group: {product_group_name}
            - Graphical Appearance: {graphical_appearance_name}
            - Colour Group: {colour_group_name}
            - Perceived Colour Value: {perceived_colour_value_name}
            - Perceived Colour Master Value: {perceived_colour_master_name}
            - Department Name: {department_name}
            - Index Name: {index_name}
            - Department: {index_group_name}
            - Sub-Department: {section_name}
            - Group: {garment_group_name}

            ### Your Task:
            Based on the features provided, predict the probability that the customer will purchase this product to 4-decimals precision. Provide the output in the following format:
            Probability: 
        """


class Predict(object):
    """
    EN: Online inference wrapper that:
        1) Loads the OpenAI API key from Hopsworks Secrets
        2) Builds a LangChain LLMChain with a structured prompt
        3) Converts candidate feature vectors into prompt variables
        4) Calls the LLM to score each candidate item
        5) Returns per-item probabilities aligned with article_ids

    ZH: 在线推理封装器，用于：
        1）从 Hopsworks Secrets 中加载 OpenAI API Key
        2）构建基于结构化 Prompt 的 LangChain LLMChain
        3）将候选物品的特征向量转换为 Prompt 的输入变量
        4）调用 LLM 给每个候选物品打分（概率）
        5）返回与 article_ids 对齐的逐条概率分数

    EN: Typical usage in a recommender system:
        - Upstream retrieval/candidate generation produces top-N candidate items.
        - This predictor re-ranks those candidates using an LLM-based scoring function.
        - The output "scores" can be fused with other rankers or used directly.

    ZH: 在推荐系统中的典型使用方式：
        - 上游召回（retrieval / candidate generation）生成 Top-N 候选集。
        - 该 predictor 使用基于 LLM 的打分函数对候选集进行重排（re-rank）。
        - 输出的 "scores" 可与其它排序模型融合，或直接用于排序。
    """
    def __init__(self):
        """
        EN: Initialize runtime dependencies: feature schema, secret retrieval, chain build, parser.
        ZH: 初始化运行时依赖：特征 schema、密钥加载、链路构建、输出解析器。
        """
        # EN: Defines the exact order of features expected in each candidate feature vector.
        # ZH: 定义每条候选特征向量中，各特征的固定顺序（用于 zip 映射）。
        self.input_variables = ["age", "month_sin", "month_cos", "product_type_name", "product_group_name",
                                "graphical_appearance_name", "colour_group_name", "perceived_colour_value_name",
                                "perceived_colour_master_name", "department_name", "index_name", "index_group_name",
                                "section_name", "garment_group_name"]
        

        # EN: Retrieve OpenAI API key from Hopsworks Secrets.
        # ZH: 从 Hopsworks Secrets 中读取 OpenAI API key。
        self._retrieve_secrets()

        # EN: Build the LangChain LLM pipeline (prompt + model).
        # ZH: 构建 LangChain 推理链路（prompt + model）。
        self.llm = self._build_lang_chain()

        # EN: Output parser that enforces "Probability: <float>" format.
        # ZH: 输出解析器，强制要求 "Probability: <float>" 格式。
        self.parser = ScoreOutputParser()

    def _retrieve_secrets(self):
        """
        EN: Login to Hopsworks and read secret values needed at inference time.
        ZH: 登录 Hopsworks 并读取推理阶段所需的 secret 配置。

        EN: Security note:
            - Secrets should never be hard-coded in code or logged.
            - Using Hopsworks Secrets API allows secure rotation and management.

        ZH: 安全说明：
            - 不应将密钥硬编码在代码中，也不应写入日志。
            - 使用 Hopsworks Secrets API 可以更安全地管理与轮转密钥。
        """
        # EN: Establish an authenticated session to the Hopsworks project.
        # ZH: 建立到 Hopsworks 项目的认证会话。
        project = hopsworks.login()

        # EN: Obtain the secrets API client.
        # ZH: 获取 secrets API 客户端。
        secrets_api = hopsworks.get_secrets_api()
        
        # EN: Read the secret by name (must exist in the Hopsworks project secrets).
        # ZH: 按名称读取 secret（需预先在 Hopsworks 项目中配置）。
        self.openai_api_key = secrets_api.get_secret("OPENAI_API_KEY").value

    def predict(self, inputs):
        """
        EN: Score up to 20 candidate items using the LLM and return scores aligned with article_ids.
        ZH: 使用 LLM 对最多 20 个候选物品打分，并返回与 article_ids 对齐的分数列表。

        Args:
            inputs:
                EN: A list-like payload (often from a model serving runtime).
                    Expected structure (by convention in this code):
                    inputs[0] is a dict with:
                      - "ranking_features": List[List[feature_values...]]
                      - "article_ids": List[str|int]
                ZH: 服务端传入的 list-like 输入（常见于在线模型服务框架）。
                    该实现约定 inputs[0] 是一个 dict，包含：
                      - "ranking_features": 候选特征矩阵（二维 list）
                      - "article_ids": 候选物品 id 列表

        Returns:
            EN: A dict with:
                - "scores": List[float], predicted purchase probabilities
                - "article_ids": List, the corresponding IDs (same truncation as scores)
            ZH: 返回 dict：
                - "scores": 购买概率列表（float）
                - "article_ids": 对应的物品 ID（与 scores 一致的截断长度）

        EN: Performance note:
            - LLM calls are network-bound and relatively slow.
            - This implementation caps candidates at 20 to avoid request timeouts.
        ZH: 性能说明：
            - LLM 调用通常是网络瓶颈且相对耗时。
            - 这里将候选数限制为 20，避免超时导致服务端断开连接。
        """
        logging.info(f"✅ Inputs: {inputs}")

        # Extract ranking features and article IDs from the inputs limit to 20 candidates because otherwise the
        # inference time is over 60 seconds and the predict endpoint closes the socket
        # EN: Extract and truncate candidates to limit inference latency.
        # ZH: 提取候选并截断数量，以控制推理耗时。
        #
        # EN: Why pop?
        #     - Removes keys from inputs[0] to avoid accidentally passing large payloads downstream.
        #     - But note: this mutates the input object in-place.
        # ZH: 为什么用 pop？
        #     - 从 inputs[0] 中移除字段，避免后续流程携带过大的 payload。
        #     - 但注意：pop 会原地修改 inputs（in-place mutation）。
        features = inputs[0].pop("ranking_features")[:20]
        article_ids = inputs[0].pop("article_ids")[:20]

        # Preprocess features for OpenAI model input
        # EN: Convert raw feature vectors into prompt input dicts.
        # ZH: 将原始特征向量转换成 prompt 输入参数字典。
        preprocessed_features_candidates = self._preprocess_features(features)
        logging.info(f"predict -> Preprocessed features: {preprocessed_features_candidates}")
        logging.info(f"Article IDs: {article_ids}")

        logging.info(f"🦅 Predicting with OpenAI model for {len(features)} instances")


        # EN: Iterate candidates and invoke the LLM one-by-one.
        # ZH: 逐个候选调用 LLM（当前实现为串行）。
        scores = []
        for candidate in preprocessed_features_candidates:
            try:
                # EN: Invoke the LangChain chain; returns a dict-like output (e.g., {"text": "..."}).
                # ZH: 调用 LangChain chain；通常返回类似 {"text": "..."} 的结构。
                text = self.llm.invoke(candidate)
                # EN: Parse and validate the probability from model output.
                # ZH: 从模型输出中解析并校验概率。
                score = self.parser.parse(text)
            except Exception as exception:
                # EN: Defensive behavior: log error and assign a minimum score.
                # ZH: 防御式处理：记录错误，并给一个最小默认分。
                #
                # EN: Note: using 0 as fallback may affect ranking quality if failures are frequent.
                # ZH: 注意：若失败频繁，使用 0 作为兜底可能显著影响排序质量。
                logging.error(exception)
                # Add minimum default score in case of error
                score = 0
            scores.append(score)

        logging.info(f"LLM Scores: {scores}")
        
        # EN: Return scores and IDs for downstream ranker/serving to consume.
        # ZH: 返回分数和 ID，供下游排序/服务消费。
        return {
            "scores": scores,
            "article_ids": article_ids,
        }

    def _preprocess_features(self, features):
        """
        EN: Convert each candidate's feature vector into a dict of prompt variables.
        ZH: 将每个候选的特征向量转换为 prompt 变量字典。

        Args:
            features:
                EN: List of feature vectors (each vector is ordered to match self.input_variables).
                ZH: 特征向量列表（每条向量的顺序需与 self.input_variables 对齐）。

        Returns:
            EN: List[dict], each dict can be directly fed into PromptTemplate.format(**dict).
            ZH: List[dict]，每个 dict 可直接用于 PromptTemplate.format(**dict)。

        EN: Key assumption:
            - len(feature_set) must equal len(self.input_variables).
            - The ordering must be consistent with training / upstream feature generation.
        ZH: 关键假设：
            - len(feature_set) 必须等于 len(self.input_variables)
            - 特征顺序必须与训练/上游特征生成保持一致，否则语义会错位。
        """
        """
        Convert ranking features into a natural language description
        suitable for OpenAI model input.
        """

        # EN: Accumulate processed candidate dicts here.
        # ZH: 将处理后的候选字典累积到该列表。
        preprocessed = []
        for feature_set in features:
            # Example: Create a descriptive string for each feature set
            # EN: Build a dict mapping variable name -> value for the prompt.
            # ZH: 构建 prompt 所需的变量名 -> 值 的映射字典。
            query_parameters = {}

            # EN: zip enforces positional mapping: ith variable name matches ith feature value.
            # ZH: zip 通过位置对齐：第 i 个变量名对应第 i 个特征值。
            for key, value in zip(self.input_variables, feature_set):
                query_parameters[key] = value
            preprocessed.append(query_parameters)
        return preprocessed

    def _build_lang_chain(self):
        """
        EN: Build the LangChain LLMChain (model + prompt).
        ZH: 构建 LangChain 的 LLMChain（模型 + Prompt）。

        Returns:
            EN: An LLMChain that can be invoked with prompt variables.
            ZH: 可用 prompt 变量调用的 LLMChain。

        EN: Model configuration notes:
            - model_name selects the OpenAI chat model.
            - temperature controls randomness (higher => more variance in output).
            - openai_api_key is injected from secrets.

        ZH: 模型配置说明：
            - model_name 指定 OpenAI 的 chat 模型版本。
            - temperature 控制随机性（越高输出越不稳定）。
            - openai_api_key 从 secrets 注入，避免硬编码。
        """
        # EN: Instantiate OpenAI chat model wrapper used by LangChain.
        # ZH: 初始化 LangChain 的 OpenAI Chat 模型封装。
        model = ChatOpenAI(
            model_name='gpt-4o-mini-2024-07-18',
            temperature=0.7,
            openai_api_key=self.openai_api_key,
        )
        # EN: PromptTemplate defines how structured variables are rendered into the final prompt text.
        # ZH: PromptTemplate 定义结构化变量如何渲染为最终 prompt 文本。
        prompt = PromptTemplate(
            input_variables=self.input_variables,
            template=PROMPT_TEMPLATE,
        )
        # EN: LLMChain binds the model and prompt into a callable unit.
        # ZH: LLMChain 将 model 与 prompt 绑定成一个可调用单元。
        #
        # EN: verbose=True logs chain execution details (be cautious in production logs).
        # ZH: verbose=True 会输出更详细的链路日志（生产环境需谨慎，避免日志过多或泄露信息）。
        langchain = LLMChain(
            llm=model,
            prompt=prompt,
            verbose=True
        )
        return langchain
