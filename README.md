# GenAI ASL Communicator (Sign Language Detection and Generation)

A bidirectional American Sign Language (ASL) translation application built with Python, Streamlit, YOLOv8, and Ollama. It unifies two modes in a single Streamlit interface (`app.py`):

- **ASL → Text (Recognize):** Real-time webcam and image-based sign detection using YOLOv8 (`yolov8n`) across 5 word/phrase gesture classes (`Hello`, `I Love You`, `No`, `Thank You`, `Yes`).
- **Text → ASL (Generate):** English-to-ASL gloss translation via Ollama (`llama3.1`), paired with WLASL word-level video-clip retrieval, an ASL alphabet fingerspelling fallback, and animated GIF stitching.

> **Architecture Note:** An earlier ControlNet / SDXL-Turbo diffusion-based generation prototype was replaced with the current WLASL clip-retrieval and fingerspelling pipeline for better reliability and lower latency.

## Features

- **Real-Time Word/Phrase Detection (`ASL → Text`):** Uses YOLOv8 (`RealTimeObjectDetection`) to detect 5 sign classes — **Hello**, **I Love You**, **No**, **Thank You**, and **Yes** — from a live webcam feed or uploaded images, with configurable confidence thresholds and detection history.
- **Text-to-ASL GIF Generation (`Text → ASL`):**
  1. Translates English sentences into uppercase ASL glosses using local **Ollama (`llama3.1`)** (`translator.py`), including refusal/content-moderation handling (`ContentRejectedError`).
  2. Retrieves full motion frames from **WLASL** video clips (`wlasl_loader.py` via `image_loader.py`).
  3. Falls back to **ASL alphabet fingerspelling** (`asl_datasets/asl_alphabet_train` or `ayuraj_asl`, including animated `J.gif` / `Z.gif` motion frames) when a word clip is unavailable.
  4. Stitches the resulting frames with per-word title cards and transitions into `asl_output.gif` (`animator.py`).
- **Unified Streamlit UI:** Switch seamlessly between **Text → ASL (Generate)** and **ASL → Text (Recognize)** from the sidebar.
- **YOLOv8 Training Pipeline:** Includes Pascal VOC XML-to-YOLO dataset conversion (`RealTimeObjectDetection/convert_voc_to_yolo.py`) and augmented YOLOv8 training (`RealTimeObjectDetection/train.py`).

## Prerequisites

- **Python 3.9+**
- **Ollama** installed and running locally with the `llama3.1` model pulled:
  ```bash
  ollama pull llama3.1
  ```
- **Webcam** (for live ASL → Text detection)
- **CUDA-compatible GPU** (optional, recommended for faster YOLOv8 inference and training)

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Susmit-Sil/sign-language-detection-and-generation.git
   cd sign-language-detection-and-generation
   ```

2. **Set Up Python Environments:**
   See [AGENT_SETUP.md](AGENT_SETUP.md) for full details on the two environments:
   - **YOLOv8 / Detection environment** (`RealTimeObjectDetection/signlang_venv`, used by `run_app.bat`):
     ```powershell
     python -m venv RealTimeObjectDetection\signlang_venv
     .\RealTimeObjectDetection\signlang_venv\Scripts\Activate.ps1
     pip install -r RealTimeObjectDetection\requirements.txt
     pip install ollama
     ```
   - **Root dependencies** (`requirements.txt`, used for Text → ASL utilities and dataset scripts):
     ```powershell
     pip install -r requirements.txt
     ```

3. **Acquire Datasets & Trained YOLO Weights:**
   Large datasets (`asl_datasets/`) and model weights (`*.pt`) are excluded from Git:
   - **For Text → ASL Generation:**
     - Run `python download_datasets.py` (requires Kaggle CLI credentials) to download ASL Alphabet / Sign MNIST / Ayuraj ASL into `asl_datasets/`.
     - Place WLASL data under `asl_datasets/wlasl/` or `asl_datasets/wlasl-complete/` (`WLASL_v0.3.json` and `videos/`), or let `wlasl_loader.py` fetch clips as needed (`yt-dlp` / `requests`).
   - **For ASL → Text Recognition:**
     Place your trained 5-class YOLOv8 weights (`best.pt`) in `RealTimeObjectDetection/runs/detect/sign_language_aug/weights/best.pt` (or under `sign_language3/`, `sign_language2/`, `sign_language/`, or `RealTimeObjectDetection/best.pt`).
     *You can train your own weights using `RealTimeObjectDetection/train.py`.*

## How to Run the App

- **Windows (recommended):** Run `run_app.bat` (activates `RealTimeObjectDetection\signlang_venv`, ensures `ollama` is installed, and launches `streamlit run app.py` at `http://localhost:8501`).
- **Manual launch:**
  ```powershell
  streamlit run app.py
  ```
- **Standalone Detection App:** Run `RealTimeObjectDetection\run_app.bat` or `streamlit run RealTimeObjectDetection\app.py`.

## Project Structure

- `app.py`: Main unified Streamlit app (`Text → ASL` and `ASL → Text`).
- `translator.py`: English-to-ASL gloss translation using Ollama (`llama3.1`) with refusal detection.
- `generator.py`: Generates and indexes per-word sign frames in `temp_frames/metadata.json`.
- `image_loader.py`: Resolves each gloss to WLASL motion frames first, with ASL alphabet fingerspelling fallback (and animated `J`/`Z` support).
- `wlasl_loader.py`: Loads `WLASL_v0.3.json`, locates/downloads WLASL videos, and extracts motion frames.
- `animator.py`: Stitches frames and word title cards into `asl_output.gif`.
- `download_datasets.py`: Interactive Kaggle downloader for ASL Alphabet, Sign Language MNIST, and Ayuraj ASL datasets.
- `sign_mnist_loader.py` / `wlasl_resized_loader.py` / `skeleton_builder.py`: Auxiliary dataset and hand-landmark skeleton utilities.
- `RealTimeObjectDetection/`: YOLOv8 training (`train.py`), VOC-to-YOLO dataset converter (`convert_voc_to_yolo.py`), standalone detection UI (`app.py`), and `requirements.txt`.
- `run_app.bat` / `AGENT_SETUP.md` / `requirements.txt`: Launcher, setup guide, and Python dependencies.

