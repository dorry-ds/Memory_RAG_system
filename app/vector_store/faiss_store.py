import faiss
import numpy as np
import pickle
from pathlib import Path

class FaissStore:
    def __init__(self, dim=512):  
        current_dir = Path(__file__).resolve().parent
        data_dir = current_dir.parent.parent
        memory_dir = data_dir / "data" / "memory_data"
        memory_dir.mkdir(parents=True, exist_ok=True)

        self.index_path = memory_dir / "index.faiss"
        self.text_path = memory_dir / "texts.pkl"
        self.dim = dim

        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            with open(self.text_path, "rb") as f:

                self.metadatas = pickle.load(f)

        else:

            sub_index = faiss.IndexFlatL2(dim)
            self.index = faiss.IndexIDMap(sub_index)
            self.metadatas = {} 

    def add(self, vectors, metadatas):

        vectors = np.array(vectors).reshape(-1, self.dim).astype("float32")
        
        start_id = max(self.metadatas.keys()) + 1 if self.metadatas else 0
        ids = np.arange(start_id, start_id + len(metadatas)).astype("int64")

        self.index.add_with_ids(vectors, ids)
        
        for i, idx in enumerate(ids):
            self.metadatas[int(idx)] = metadatas[i]


    def search(self, query_vector, k=3):
        query_vector = np.atleast_2d(query_vector).reshape(-1, self.dim).astype("float32")

        distances, indices = self.index.search(query_vector, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):

            idx = int(idx)
            if idx != -1 and idx in self.metadatas:
                results.append({
                    "id": idx, 
                    "memory": self.metadatas[idx],
                    "distance": float(dist)
                })
        return results

    def update_vector(self, idx, vector, new_metadata):
        idx_array = np.array([idx], dtype="int64")
        
        self.index.remove_ids(idx_array)

        vector_2d = np.array(vector).reshape(1, -1).astype("float32")

        self.index.add_with_ids(vector_2d, idx_array)
        
        self.metadatas[idx] = new_metadata

    def save(self):
        faiss.write_index(self.index, str(self.index_path))
        with open(self.text_path, "wb") as f:
            pickle.dump(self.metadatas, f)
        
    def count(self):
        return len(self.metadatas)

    def get_latest(self, n=5):
        all_mems = list(self.metadatas.values())
        sorted_memories = sorted(
            all_mems,
            key=lambda x: x.get("time", 0),
            reverse=True
        )
        return sorted_memories[:n]

    def clear(self):
        self.index.reset()
        self.metadatas = {}
        self.save()



class UselessFilter:
    def __init__(self, embedder, dim=512, threshold=0.15):
        self.embedder = embedder
        self.threshold = threshold

        self.store = FaissStore(dim=dim)
        current_dir = Path(__file__).resolve().parent
        data_dir = current_dir.parent.parent
        trash_dir = data_dir / "data" / "trash_data"
        trash_dir.mkdir(parents=True, exist_ok=True)
        
        
        self.store.index_path = trash_dir / "trash.faiss"
        self.store.text_path = trash_dir / "trash_texts.pkl"
        
        if self.store.index_path.exists():
            self.store.index = faiss.read_index(str(self.store.index_path))
            with open(self.store.text_path, "rb") as f:
                self.store.metadatas = pickle.load(f)

        else:
            sub_index = faiss.IndexFlatL2(dim)
            self.index = faiss.IndexIDMap(sub_index)
            initial_samples = ["你好", "在吗", "哈哈", "呵呵", "谢谢", "不客气", "好的", "好的好的", 
        "嗯", "哦", "是的", "不是", "对", "不对", "没问题", "可以", "行",
        "请问", "然后呢", "原来如此", "我明白了", "知道了", "懂了", "了解了", "好的，谢谢", 
        "谢谢你", "谢谢了", "感谢", "多谢", "辛苦了"]
            self.add_trash_samples(initial_samples)

    def add_trash_samples(self, samples: list[str]):
        if not samples:
            return
        vectors = self.embedder.encode(samples).astype('float32')
        metadatas = [{"text": s, "type": "trash"} for s in samples]
        self.store.add(vectors, metadatas)
        self.store.save()
        print(f"成功导入 {len(samples)} 条废话样本")

    def check(self, text: str) -> bool:
        # 预先处理掉极端短的
        clean_text = text.strip()
        if len(clean_text) < 2:
            return True
            
        vector = self.embedder.encode([clean_text]).astype('float32')
        results = self.store.search(vector, k=1)
        
        if results:
            distance = results[0]["distance"]

            if distance < self.threshold:
                print(f"文本 '{text}' 与最近废话样本的距离 {distance:.4f} 小于阈值 {self.threshold}，被过滤掉")
                return True
            else:
                print(f"文本 '{text}' 与最近废话样本的距离 {distance:.4f} 超过阈值 {self.threshold}，被保留")
        else:
            print(f"文本 '{text}' 不在废话样本库中，被保留")
        return False