from sentence_transformers import SentenceTransformer
from pathlib import Path

class Embedder:

    def __init__(self):

        current_dir = Path(__file__).resolve().parent

        model_path = current_dir.parent / "models" / "bge-small-zh"

        if model_path.exists():

            print("正在从本地加载 embedding model...")

            self.model = SentenceTransformer(str(model_path))

        else:

            raise ValueError("Local embedding model not found. Please run embedding_download.py\n请先运行 embedding_download.py 下载模型")


    def encode(self, texts):

        if isinstance(texts, str):
            texts = [texts]

        vectors = self.model.encode(texts, convert_to_numpy=True)

        return vectors