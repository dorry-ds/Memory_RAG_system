from sentence_transformers import SentenceTransformer
import os


def main():

    current_dir = os.path.dirname(os.path.abspath(__file__))

    app_dir = os.path.dirname(current_dir)

    save_path = os.path.join(app_dir, "models", "bge-small-zh")

    print("模型将保存到:", save_path)

    os.makedirs(save_path, exist_ok=True)

    model = SentenceTransformer("BAAI/bge-small-zh")
    
    model.save(save_path)

    print("模型下载完成并保存！")

if __name__ == "__main__":
    main()