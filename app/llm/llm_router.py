from openai import OpenAI

class LLMRouter:
    def __init__(self):
        self.model_type = "None"
        self.current_api_model_id = None
        self.client = None
        
        # 预设的供应商 Base URL 字典
        self.default_urls = {
            "deepseek": "https://api.deepseek.com",
            "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "kimi": "https://api.moonshot.cn/v1",
            "doubao": "https://ark.cn-beijing.volces.com/api/v3",
            "zhipu": "https://open.bigmodel.cn/api/paas/v4/"
        }

    def update_setup(self, vendor: str, api_key: str, model_id: str):
        """
        更新 API 配置
        vendor: 供应商 Key (如 'deepseek')
        api_key: 用户输入的密钥
        model_id: 用户输入的具体模型 ID (如 'deepseek-reasoner')
        """
        self.model_type = vendor
        self.current_api_model_id = model_id
        
        target_url = self.default_urls.get(vendor)

        if target_url and api_key:
            self.client = OpenAI(
                api_key=api_key,
                base_url=target_url
            )
            print(f"已连接至 {vendor} | 模型: {model_id}")
        else:
            print(f" 配置不完整: Vendor={vendor}, HasKey={bool(api_key)}")

    def __call__(self, messages):
        """统一调用接口"""
        if not self.client or not self.current_api_model_id:
            return "请先在上方配置 API Key 和模型名称并点击初始化。"
        
        try:
            response = self.client.chat.completions.create(
                model=self.current_api_model_id,
                messages=messages
            )
            # 打印 Token 消耗（可选，方便调试）
            if hasattr(response, 'usage'):
                print(f"Token 消耗: {response.usage.total_tokens}")
                
            return response.choices[0].message.content
        
        except Exception as e:
            return f"❌ API 调用失败: {str(e)}"