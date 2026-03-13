import os  
current_dir = os.path.dirname(os.path.abspath(__file__))
css_path = os.path.join(current_dir, "css.css")
import gradio as gr
import time
import threading
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import json 

LLMRouter = None
MemoryManager = None
ChatEngine = None
CONFIG_FILE = "model_config.json"

def save_config(vendor, api_key, model_id):
    config = {}
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config = json.load(f)
    
    config[vendor] = {
        "api_key": api_key,
        "model_id": model_id
    }
    
    with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4)

def load_config(vendor):
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config = json.load(f)
            return config.get(vendor, {"api_key": "", "model_id": ""})
    return {"api_key": "", "model_id": ""}

@dataclass
class AppState:
    llm_router: Optional[object] = None
    memory_manager: Optional[object] = None
    chat_engine: Optional[object] = None
    current_model: Optional[str] = None
    session_start_time: str = time.strftime("%Y-%m-%d %H:%M:%S")
    lock: threading.Lock = threading.Lock()

class MemoryRAGApp:
    
    def __init__(self):
       
        self.state = AppState()
        self.state.llm_router = self._init_llm_router()
        self.demo = self._build_ui()
        
    def _init_llm_router(self) -> object:

        global LLMRouter
        if LLMRouter is None:
            from app.llm import LLMRouter
        return LLMRouter()
    
    def _lazy_import_modules(self):

        global MemoryManager, ChatEngine
        if MemoryManager is None or ChatEngine is None:
            from app.memory import MemoryManager
            from app.chat import ChatEngine
    
    def _init_system_components(self, model_name: str) -> Tuple[bool, str, str, str]:

        with self.state.lock:

            if not model_name or model_name == "请选择模型":
                return (
                    False,
                    "🟡 请选择一个模型供应商以启动系统",
                    "### ⏳ 等待初始化\n\n请先选择供应商并输入 API 配置。",
                    ""
                )
            
            try:

                self._lazy_import_modules()
                

                self.state.current_model = model_name
                

                self.state.memory_manager = MemoryManager(self.state.llm_router)
                self.state.chat_engine = ChatEngine(
                    self.state.llm_router, 
                    self.state.memory_manager
                )
                
                status_msg = f"🟢 系统就绪 | 供应商：{model_name}"
                system_info = self._get_welcome_message(model_name)
                logs = self._format_memory_logs(realtime_mode=False)
                
                return True, status_msg, system_info, logs
                
            except Exception as e:
                error_detail = str(e)
                status_msg = f"❌ 初始化失败: {error_detail}"
                system_info = self._get_error_message(error_detail)
                return False, status_msg, system_info, ""
    
    def load_css(self) -> str:
        css_file = os.path.join(os.path.dirname(__file__), "css.css")
        with open(css_file, encoding="utf-8") as f:
            return f.read()
        
    def _get_welcome_message(self, model_name: str) -> str:
        """生成欢迎消息"""
        return f"""# 🎉 系统初始化完成！
        **📅 会话开始时间**：{self.state.session_start_time}
        **🤖 当前模型**：{model_name}\n
        **🧠 记忆系统**：已启用
        **💬 对话引擎**：已准备就绪
        """
    
    def _get_error_message(self, error_detail: str) -> str:
        """生成错误消息"""
        return f"""# ❌ 初始化失败

        **错误详情**：{error_detail}

        **建议操作**：
        1. 检查模型文件路径是否正确
        2. 确认有足够的显存/内存
        3. 重新选择模型并尝试再次初始化"""
    
    def _format_memory_logs(self, realtime_mode: bool = False, max_logs: int = 20) -> str:
        """格式化记忆日志"""
        if self.state.memory_manager is None:
            return "🧠 记忆系统未初始化"
        
        try:
            logs = self.state.memory_manager.get_memory_logs(realtime_mode=realtime_mode)
            if not logs:
                return "📝 暂无记忆日志"
            
            recent_logs = logs[-max_logs:]
            formatted = [f"• {log}" for log in recent_logs]
            
            return "\n".join(formatted)
        
        except Exception as e:
            return f"⚠️ 日志加载错误: {str(e)}"
    
    def init_system(self, model_name: str, api_key: str, model_id: str) -> Tuple[str, str, str]:
        if not api_key or not model_id:
            return "⚠️ 请填写完整的 Key 和模型名称", "### ❌ 初始化失败", ""
        clean_key = api_key.strip().replace('"', '').replace("'", "")
        clean_id = model_id.strip().replace('"', '').replace("'", "")
        self.state.llm_router.update_setup(
            vendor=model_name,
            api_key=api_key,
            model_id=model_id
        )
        _, status_msg, system_info, logs = self._init_system_components(model_name)

        save_config(model_name, clean_key, clean_id)
        return status_msg, system_info, logs
    
    def handle_chat(self, user_input: str, history: List[Dict[str, str]]) -> Tuple[List[Dict[str, str]], str]:

        if self.state.chat_engine is None:
            init_prompt = (
                "🔧 **请先在上方选择并初始化模型！**\n\n"
                "1. 从下拉菜单中选择一个模型类型\n"
                "2. 系统将自动初始化\n"
                "3. 完成后即可开始对话"
            )
            if not history:
                history = [{"role": "assistant", "content": init_prompt}]
            else:
                history.append({"role": "user", "content": user_input})
                history.append({"role": "assistant", "content": "⚠️ 请先在上方选择并初始化模型！"})
            return history, ""
        
        user_input_stripped = user_input.strip()
        if not user_input_stripped:
            return history, ""
        

        try:
            answer, _ = self.state.chat_engine.chat(user_input_stripped)
            history.append({"role": "user", "content": user_input_stripped})
            history.append({"role": "assistant", "content": answer})
        except Exception as e:
            error_msg = f"❌ 对话处理失败: {str(e)}"
            history.append({"role": "user", "content": user_input_stripped})
            history.append({"role": "assistant", "content": error_msg})
        
        return history, ""
    
    def update_memory_logs(self, current_logs: str) -> str:
        """实时更新记忆日志"""
        if self.state.memory_manager is None:
            return current_logs or "🧠 记忆系统未初始化"
        
        try:
            new_logs = self.state.memory_manager.get_memory_logs(realtime_mode=True)
            if not new_logs:

                return current_logs or "📝 暂无新的记忆动态"
            

            formatted_new = [f"• {log}" for log in new_logs[-10:]]
            new_text = "\n".join(formatted_new)
            timestamp = time.strftime("%H:%M:%S")
            

            empty_placeholders = ["📝 暂无记忆日志", "📝 暂无新的记忆动态", "暂无记忆日志"]
            
            is_empty = any(placeholder in current_logs for placeholder in empty_placeholders) if current_logs else True
            
            if is_empty:
                return f"[{timestamp}] 更新\n{new_text}"
            else:
                return f"[{timestamp}] 更新\n{new_text}\n\n{current_logs}"
                
        except Exception as e:
            return f"⚠️ 日志更新错误: {str(e)}"
    
    def clear_conversation(self) -> Tuple[List[Dict[str, str]], str, str]:
        """清空对话和相关状态（适配新格式）"""
        return [], "", "🧹 对话已清空 | 等待新的输入..."
    
    def refresh_full_logs(self) -> str:
        """刷新完整的记忆日志"""
        return self._format_memory_logs(realtime_mode=False, max_logs=20)
    
    def get_status_bar_text(self) -> str:
        """生成状态栏文本"""
        model_name = self.state.current_model or "未选择"
        status = "就绪" if self.state.chat_engine else "待机"
        return (
            f"**🕐 会话开始时间**：{self.state.session_start_time} | "
            f"**🤖 当前模型**：{model_name} | "
            f"**💾 系统状态**：{status}"
        )
    

    def _build_ui(self) -> gr.Blocks:

        with gr.Blocks(
            title="🧠 Memory RAG Agent | 智能记忆对话系统",
            css=self.load_css()
        ) as demo:
            with gr.Column(elem_classes="container"):

                self._build_header_section()
                

                with gr.Row(elem_classes=["control-card", "control-row"]):
                    model_selector, api_key_input, model_id_input = self._build_model_selector()
                    model_status = self._build_status_display()
                    init_btn, refresh_btn = self._build_control_buttons()

                with gr.Row():

                    chatbot, user_input, clear_btn = self._build_chat_section()

                    system_info, memory_logs = self._build_info_panel()
                

                status_bar = gr.Markdown(
                    self.get_status_bar_text(),
                    elem_classes="status-bar"
                )
                

                self._bind_events(
                    model_selector=model_selector,
                    api_key_input=api_key_input,    
                    model_id_input=model_id_input,  
                    model_status=model_status,
                    init_btn=init_btn,
                    refresh_btn=refresh_btn,
                    chatbot=chatbot,
                    user_input=user_input,
                    clear_btn=clear_btn,
                    system_info=system_info,
                    memory_logs=memory_logs,
                    status_bar=status_bar,
                )
        
        return demo
    
    
    
    def _build_header_section(self):
        """构建头部区域"""
        with gr.Column(elem_classes="header-card"): 
                gr.HTML("""
                <div class="header-content">
                    <h1>🧠 Memory RAG Agent</h1>
                    <div class="header-badge">基于长期记忆的智能对话系统</div>
                    <p style="color: #666; font-size: 0.95em; margin-top: 10px;">
                    💡 系统采用延迟加载策略，首次使用前请先选择并初始化模型
                    </p>
                </div>
                """)
    def _build_model_selector(self) -> Tuple[gr.Dropdown, gr.Textbox]:
        model_selector = gr.Dropdown(
            choices=["请选择模型", "deepseek", "qwen", "kimi", "doubao", "zhipu"],
            value="请选择模型",
            label="🤖 模型选择",
            scale=1
        )
        api_key_input = gr.Textbox(
            label="🔑 API Key", 
            type="password", 
            placeholder="在此粘贴您的 API Key...",
            scale=3
        )
        model_id_input = gr.Textbox(
            label="🆔 模型 ID", 
            placeholder="例如: deepseek-chat", 
            scale=2
        )
        return model_selector, api_key_input, model_id_input

    
    def _build_status_display(self) -> gr.Textbox:
        """构建状态显示框"""
        return gr.Textbox(
            value="🟡 等待模型选择",
            label="📊 系统状态",
            interactive=False,
            scale=2
        )
    
    def _build_control_buttons(self) -> Tuple[gr.Button, gr.Button]:

        init_btn = gr.Button(
            "🚀 初始化系统", 
            variant="primary", 
            interactive=False,
            scale=1,
            min_width=150
        )
        refresh_btn = gr.Button(
            "🔄 刷新", 
            variant="secondary",
            scale=1, 
            min_width=150
        )
        return init_btn, refresh_btn

    def _build_chat_section(self) -> Tuple[gr.Chatbot, gr.Textbox, gr.Button]:
        """构建聊天区域（适配新Chatbot）"""
        with gr.Column(scale=3):
            with gr.Column(elem_classes="card"):
                gr.Markdown("### 💬 对话界面")
                chatbot = gr.Chatbot(
                    value=[],
                    label="", 
                    elem_classes="chatbot",
                    height=650
                )
                
                with gr.Row(elem_classes="chat-input-row"):
                    user_input = gr.Textbox(
                        placeholder="请输入您的问题或指令...（按Enter发送）",
                        label="",
                        show_label=False,
                        lines=1
                    )
                    send_btn = gr.Button("📤发送", variant="primary", scale=0)
                
                with gr.Row(elem_classes="chat-input-row"):
                    clear_btn = gr.Button("🗑️清空对话", variant="secondary")
        

        send_btn.click(
            self.handle_chat,
            inputs=[user_input, chatbot],
            outputs=[chatbot, user_input]
        )
        

        user_input.submit(
            self.handle_chat,
            inputs=[user_input, chatbot],
            outputs=[chatbot, user_input]
        )
        
        return chatbot, user_input, clear_btn
    
    def _build_info_panel(self) -> Tuple[gr.Markdown, gr.Textbox, gr.Checkbox]:

        with gr.Column(scale=1):
            
            with gr.Column(elem_classes="card"):
                gr.Markdown("### 📋 系统信息")
                system_info = gr.Markdown(
                    value="### 🎯 等待初始化\n\n请先选择并初始化模型以开始使用系统。"
                )
            

            with gr.Column(elem_classes="card"):
                with gr.Row():
                    gr.Markdown("### 📝 记忆动态")
                
                memory_logs = gr.Textbox(
                    label="",
                    lines=18,
                    interactive=False,
                    placeholder="记忆日志将在此显示..."
                )
        
        return system_info, memory_logs
    
    def _bind_events(self, **components):
        """绑定所有交互事件"""
        model_selector = components["model_selector"]
        api_key_input = components["api_key_input"]   
        model_id_input = components["model_id_input"] 
        model_status = components["model_status"]
        init_btn = components["init_btn"]
        refresh_btn = components["refresh_btn"]
        chatbot = components["chatbot"]
        user_input = components["user_input"]
        clear_btn = components["clear_btn"]
        system_info = components["system_info"]
        memory_logs = components["memory_logs"]
        status_bar = components["status_bar"]
        def on_vendor_change(vendor):
            config = load_config(vendor)
            tips = {
                "deepseek": "请输入 DeepSeek API Key",
                "qwen_api": "请输入通义千问 API Key",
                "kimi": "请输入 Moonshot API Key",
                "doubao": "请输入豆包 API Key",
                "zhipu": "请输入智谱 AI API Key"
            }
            placeholder = tips.get(vendor, "请输入 API Key")
            
            return (
                gr.update(value=config["api_key"], placeholder=placeholder), 
                gr.update(value=config["model_id"])
            )

        model_selector.change(
            on_vendor_change,
            inputs=model_selector,
            outputs=[api_key_input, model_id_input] 
        )

        # 2. 修改初始化按钮的点击事件
        init_btn.click(
            self.init_system,
            inputs=[model_selector, api_key_input, model_id_input], 
            outputs=[model_status, system_info, memory_logs]
        )

        # 3. 更新按钮的可交互状态
        def update_button_interactive(vendor):
            
            return gr.Button(interactive=vendor and vendor != "请选择模型")
        
        model_selector.change(
            update_button_interactive,
            inputs=model_selector,
            outputs=init_btn
        )

        
        gr.Timer(2).tick(
            self.update_memory_logs,
            inputs=memory_logs,
            outputs=memory_logs
        )
        

        clear_btn.click(
            self.clear_conversation,
            outputs=[chatbot, user_input, memory_logs]
        )
        

        refresh_btn.click(
            self.refresh_full_logs,
            outputs=memory_logs
        )
        

        def update_status_bar():
            return self.get_status_bar_text()
        
        gr.Timer(5).tick(
            update_status_bar,
            outputs=status_bar
        )

    

    def launch(self, **kwargs):
        """启动应用"""
        launch_kwargs = {
            "server_port": 7860,
            "share": False,
            "inbrowser": True,
            "server_name": "0.0.0.0", 
            "theme": gr.themes.Soft(), 
            "debug": True,
            **kwargs
        }
        
        print("🚀 Memory RAG Agent 正在启动...")
        print(f"📅 会话时间: {self.state.session_start_time}")
        print("🌐 访问地址: http://localhost:7860")
        print("🔄 按 Ctrl+C 停止服务")
        
        return self.demo.launch(**launch_kwargs)

    