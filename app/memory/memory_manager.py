from app.embedding import Embedder
from app.vector_store import FaissStore , UselessFilter
from pathlib import Path
import time
import json
import threading
import queue


class MemoryManager:

    def __init__(self, llm):

        self.embedder = Embedder()
        self.store = FaissStore()
        # self.unless_filter = UselessFilter(self.embedder)
        self.llm = llm
        self.lock = threading.Lock()
        self.log_queue = queue.Queue()

        current_dir = Path(__file__).resolve().parent

        data_dir = current_dir.parent.parent
        self.log_file = data_dir / "data" / "memory.log"
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

        self.memory_queue = queue.Queue()
        self.worker = threading.Thread(target=self._memory_worker)
        self.worker.daemon = True
        self.worker.start()


    # def rule_filter(self, text):
    #     return self.unless_filter.check(text)
    

    def analyze_memory(self, history):
        formatted_history = "\n".join([f"{'用户' if m['role']=='user' else '助手'}: {m['content']}" for m in history])
        prompt = f"""
    你是一个用户长期记忆提取系统。
    {formatted_history}

    任务：
    1 从上述对话中提取用户的信息、近况及相关采纳意见,并给重要度打分。
    2 每条信息必须是独立的一句话。
    3 如果一段话包含多个信息，需要拆分成多条。
    4 如果没有用户相关信息，返回空数组。

    importance规则：
    0.0-0.3 无意义聊天
    0.3-0.5 普通信息
    0.5-0.7 用户的近况
    0.7-0.9 用户偏好
    0.9-1.0 用户身份或长期事实

    输出格式要求：
    输出JSON：
    {{
      "memories": [
        {{"text": "提取的记忆内容1", "importance": 分值}},
        {{"text": "提取的记忆内容2", "importance": 分值}}
      ]
    }}

    示例输入：
    我住在成都，我是一名程序员，我不吃辣。

    示例输出：
    {{
      "memories": [
        {{"text": "用户居住在成都", "importance": 0.9}},
        {{"text": "用户是一名程序员", "importance": 0.9}},
        {{"text": "用户完全不吃辣", "importance": 0.8}}
      ]
    }}

    只输出JSON。
    """

        messages = [{"role": "user", "content": prompt}] 
        response = self.llm(messages)
        print(f"LLM返回的原始记忆分析结果:{response}")

        try:
            clean_json = response.strip().replace("```json", "").replace("```", "")
            data = json.loads(clean_json)
            return data.get("memories", [])
        
        except Exception as e:
            print(f"解析记忆失败: {e} | 原始响应: {response}")
            return []
    

    def add_memory_async(self, history):

            self.memory_queue.put((history))
            print(f"已将文本加入记忆队列 | 当前队列长度: {self.memory_queue.qsize()}")


    def _memory_worker(self):

        while True:

            history = self.memory_queue.get()
            print(f"[{time.strftime('%H:%M:%S')}] 开始处理异步记忆(剩余:{self.memory_queue.qsize()}): {history[0]}...")

            try:
                self._safe_add_memory(history)
                if self.memory_queue.empty():
                    print(f"[{time.strftime('%H:%M:%S')}] 记忆队列已清空，等待新任务...")
                    self.store.save()
                    print(f"[{time.strftime('%H:%M:%S')}] 已保存记忆数据到磁盘。")
            except Exception as e:
                error_log = f"❌ 记忆处理失败: {str(e)} | 文本: {history[:10]}"
                print(error_log)
            finally:
                self.memory_queue.task_done()


    def _safe_add_memory(self,history ,importance=0.5):

        items = self.analyze_memory(history)
        if not items:
            return

        valid_items = [i for i in items if i.get("importance", 0) >= 0.5]
        if not valid_items:
            return

        texts_to_embed = [i["text"] for i in valid_items]
        vectors = self.embedder.encode(texts_to_embed).astype('float32')

        current_time = time.time()
        current_time_str = time.strftime('%H:%M:%S')
        with self.lock:
            for i, memory_text in enumerate(texts_to_embed):
                vector = vectors[i:i+1]
                importance = valid_items[i].get("importance", 0.5)

           
                similar = self.store.search(vector, k=1)

                if similar and similar[0]["distance"] < 0.15:
                    target_id = similar[0]["id"]
                    old_memory = similar[0]["memory"]

                    old_memory["importance"] = max(
                        old_memory["importance"],
                        importance
                    )

                    old_memory["time"] = current_time
                    old_memory["text"] = memory_text
                    self.store.update_vector(target_id, vector, old_memory)
                    op_msg = "更新"
                
                else:
                    new_memory = {
                        "text": memory_text,
                        "source": 'user',
                        "time": current_time,
                        "importance": importance
                    }
                    self.store.add(vector, [new_memory])
                    op_msg = "新增"

                log = f"[{current_time_str}] {op_msg}用户记忆：{memory_text}"
                self.log_queue.put(log)
            
        

    def search_memory(self, query):

        query_vector = self.embedder.encode(query).astype('float32')

        results = self.store.search(query_vector, k=6)

        now = time.time()

        scored = []

        for r in results:

            memory = r["memory"]
            distance = r["distance"]

            semantic = 1 / (1 + max(0, distance))

            recency = 1 / (1 + (now - memory["time"]) / 86400)

            score = (
                0.7 * semantic +
                0.2 * memory["importance"] +
                0.1 * recency
            )

            scored.append((score, memory))

        scored.sort(key=lambda x: x[0], reverse=True)

        return [m for s, m in scored[:3]]
    
    
    def save_memory(self):
        self.store.save()   

    def save_logs(self, batch_logs):
        if not batch_logs:
            return
        try:
            with self.log_file.open("a", encoding="utf-8") as f:
                f.write("\n".join(batch_logs) + "\n")
        except Exception as e:
            print(f"写入日志文件失败: {e}")

    def get_memory_logs(self, max_lines=20, realtime_mode=False):
        if not realtime_mode:
            if not self.log_file.exists():
                return []
            lines = self.log_file.read_text(encoding="utf-8").splitlines()
            return lines[-max_lines:]

        logs = []
        while not self.log_queue.empty():
            try:
                logs.append(self.log_queue.get_nowait())
            except queue.Empty:
                break
        if logs:
            self.save_logs(logs)
            
        return logs # 返回这一批新日志

    def clear_memory(self):
        with self.lock:     
            self.store.clear()