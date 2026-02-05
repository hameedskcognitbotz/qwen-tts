# Qwen3-TTS Server Project Documentation

This document provides a comprehensive overview of the **Qwen3-TTS Inference Server**, a high-performance backend designed for conversational AI and advanced Speech Synthesis.

## 🏗 System Architecture

The project is built as a **FastAPI** application that integrates Large Language Models (LLM) and Text-to-Speech (TTS) models into a unified real-time pipeline.

### Core Technology Stack
- **Framework**: FastAPI (Asynchronous Python web framework)
- **AI Models**: 
    - **LLM**: `Qwen2.5-3B-Instruct` (for natural language understanding and response generation)
    - **TTS**: `Qwen3-TTS` model series (12Hz, 1.7B parameters)
- **Runtime**: PyTorch with Blackwell-specific optimizations (bfloat16, SDPA)
- **Audio Processing**: Soundfile, NumPy, and integrated FFmpeg/FFprobe binaries
- **Infrastructure**: WebSockets for low-latency streaming, ThreadPoolExecutor for concurrent model execution

---

## 🚀 Key Modules

### 1. Model Management (`server.py`)
- **Lazy Loading & Caching**: Models are loaded on demand and cached in memory to prevent cold-start latency on subsequent requests.
- **Precision Optimization**: 
    - Uses `torch.bfloat16` and `sdpa` (Scaled Dot Product Attention) for maximum speed.
    - Specifically tuned for NVIDIA GPUs (enabling TF32).
- **Voice Prompt Cache**: Caches pre-computed voice embeddings for cloned voices to shave off milliseconds from the TTS generation phase.

### 2. The Real-time Pipeline (WebSocket)
The server implements a sophisticated "Fast Path" for real-time interaction:
1. **LLM Streaming**: Generates response tokens via `TextIteratorStreamer`.
2. **Sentence Detection**: Buffers tokens and identifies sentence boundaries (. ! ? \n).
3. **Concurrent TTS**: As soon as a sentence is completed, it is dispatched to a background thread for TTS synthesis while the LLM continues generating the next sentence.
4. **Audio Chunking**: Transmits Base64 encoded audio packets (WAV) to the client immediately upon synthesis, minimizing Time-to-First-Audio (TTFA).

### 3. Voice Management System
- **Storage**: Persistent storage in `saved_voices/`.
- **Metadata**: JSON-based registry (`metadata.json`) tracking voice IDs, names, and reference transcripts.
- **Voice Cloning**: Supports one-shot cloning from 3-10 second reference audio files.

---

## 🔌 API Reference (Server Core)

### Speech Synthesis Endpoints
| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/tts/custom_voice` | `POST` | Generates speech using predefined high-quality speakers (e.g., "Vivian"). |
| `/tts/voice_design` | `POST` | Creates a unique voice from a descriptive prompt (e.g., "Deep calm male voice"). |
| `/tts/voice_clone` | `POST` | Clones a voice from a provided audio file or a saved voice ID. |

### Conversational & Real-time Endpoints
| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/chat/interact` | `POST` | Request/Response chat: Text Input → LLM → TTS → Audio Output. |
| `/ws/chat` | `WS` | **Duplex WebSocket**: Streaming text input with real-time audio playback. |

### Utility Endpoints
| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/voices` | `GET/POST` | Catalog and register new cloned voices. |
| `/health` | `GET` | System status and model health check. |
| `/models/{type}/info`| `GET` | Returns capabilities (languages/speakers) of specific TTS models. |

---

## 🛠 Advanced Features & Optimizations

### High-Performance Configuration
The server is configured to run on `0.0.0.0:8008` by default, optimized for local network access. It includes logic to automatically detect and use the bundled `ffmpeg` binaries, ensuring no external system dependencies are required for audio transcoding.

### Latency Budget Management
- **Profiling**: The WebSocket logic includes internal timers to log "First LLM Token" and "Sentence Generation" latency.
- **Workflow Control**: Uses `asyncio.run_in_executor` to prevent model inference (CPU/GPU bound) from blocking the async event loop (I/O bound).

### Failure Recovery
Implements robust error handling with `traceback` logging and fallback mechanisms (e.g., simple text echo if the LLM fails to load) to ensure a smooth user experience even during partial system failures.
