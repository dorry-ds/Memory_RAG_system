from app.scripts import build_messages


class ChatEngine:

    def __init__(self, llm, memory_manager):

        self.llm = llm
        self.memory = memory_manager
        self.chat_history = []
        self.memory_log = []
        self.memory_add_history = []

    def chat(self, user_input):

        memories = self.memory.search_memory(user_input)

        messages = build_messages(
            user_input,
            memories,
            self.chat_history
        )

        answer = self.llm(messages)

        self.chat_history.append({
            "role": "user",
            "content": user_input
        })

        self.chat_history.append({
            "role": "assistant",
            "content": answer
        })

        self.memory_add_history.append({
            "role": "user",
            "content": user_input
        })

        self.memory_add_history.append({
            "role": "assistant",
            "content": answer
        })

        if len(self.chat_history) > 20:  # 20轮对话（user+assistant）
            self.chat_history = self.chat_history[-20:]

        if len(self.memory_add_history) >= 4:
            # 将当前 buffer 的副本发给异步 Worker
            self.memory.add_memory_async(list(self.memory_add_history))
            
            self.memory_add_history = self.memory_add_history[-1:]

        self.memory_log = self.memory.get_memory_logs()


        return answer, "\n".join(self.memory_log)