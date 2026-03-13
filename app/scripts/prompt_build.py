import time

def build_messages(user_input, memories, chat_history):
    now_ts = time.time()
    current_time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now_ts))
    memory_text = "\n".join([f"- {m['text']}" for m in memories])

    formatted_memories = []
    for m in memories:
        time_str = time.strftime('%Y-%m-%d', time.localtime(m['time']))
        formatted_memories.append(f"- [{time_str}] {m['text']}")

    memory_text = "\n".join(formatted_memories)
    system_prompt = (
        f"当前时间：{current_time_str}\n\n"
        "你是一个智能私人助手。\n"
        "以下是用户的长期记忆：\n"
        f"{memory_text}\n"
        "以下是对话历史：\n"
    )

    messages = [
        {"role": "system", "content": system_prompt}
    ]

    for msg in chat_history[-4:]:
        messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": user_input})
    print(f"构建消息 | 当前时间: {current_time_str} | 记忆数量: {len(memories)} | 记忆内容:\n{memory_text}\n")

    return messages