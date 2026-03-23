import os
import sys
import urllib.request


def show_progress(block_num, block_size, total_size):
    if total_size > 0:
        downloaded = block_num * block_size
        percent = min(100, int(downloaded * 100 / total_size))
        bar_length = 40
        filled_length = int(bar_length * percent // 100)
        
        bar = '#' * filled_length + '-' * (bar_length - filled_length)
        
        sys.stdout.write(f'\r[{bar}] {percent}% ')
        sys.stdout.flush()

def download_file(url, dest_path):
    if os.path.exists(dest_path):
        print(f"[SKIP] File {dest_path} already exists.")
        return

    print(f"[DOWNLOAD] Downloading {os.path.basename(dest_path)}...")
    try:
        urllib.request.urlretrieve(url, dest_path, reporthook=show_progress)
        print("\n[OK] Downloaded successfully!\n")
    except Exception as e:
        print(f"\n[ERROR] Failed to download {dest_path}: {e}")
        sys.exit(1)

def main():
    os.makedirs("model_weights", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    files_to_download = {
        "model_weights/catboost_model.cbm": "https://github.com/llsaf4ik/product_matching/releases/download/v1.0/catboost_model.cbm",
        "model_weights/reranker_model.onnx": "https://github.com/llsaf4ik/product_matching/releases/download/v1.0/reranker_model.onnx",
        "model_weights/sbert_model.onnx": "https://github.com/llsaf4ik/product_matching/releases/download/v1.0/sbert_model.onnx",
        "model_weights/sbert_model.onnx.data": "https://github.com/llsaf4ik/product_matching/releases/download/v1.0/sbert_model.onnx.data",
        "data/faiss_index.bin": "https://github.com/llsaf4ik/product_matching/releases/download/v1.0/faiss_index.bin",
        "data/products.db": "https://github.com/llsaf4ik/product_matching/releases/download/v1.0/products.db",
    }

    print("Start downloading files...\n")
    
    for dest_path, url in files_to_download.items():
        download_file(url, dest_path)

    print("Done! You can now run the application.")

if __name__ == "__main__":
    main()