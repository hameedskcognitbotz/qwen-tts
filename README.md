# Qwen3-TTS Inference Server

A FastAPI-based inference server for the Qwen3-TTS model series.

## Features
- **Custom Voice**: Generate speech using predefined high-quality speakers.
- **Voice Design**: Create unique voices using natural language descriptions.
- **Voice Cloning**: Clone any voice using a 3-10 second reference audio.
- **FastAPI Documentation**: Interactive API documentation at `/docs`.

## Installation

1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. (Optional but recommended) Install FlashAttention 2 for improved performance:
   ```bash
   pip install -U flash-attn --no-build-isolation
   ```

## Running the Server

```bash
python server.py
```

The server will be available at `http://localhost:8000`.

## API Endpoints

### 1. Custom Voice Synthesis
`POST /tts/custom_voice`
Parameters (Form Data):
- `text`: The text to synthesize.
- `speaker`: (Optional) Speaker name (e.g., "Vivian").
- `language`: (Optional) "Chinese", "English", "Japanese", etc. (Default: "Auto").
- `instruct`: (Optional) Style instruction (e.g., "sad", "fast").

### 2. Voice Design
`POST /tts/voice_design`
Parameters (Form Data):
- `text`: The text to synthesize.
- `instruct`: Natural language voice description (e.g., "a deep male voice with a calm tone").
- `language`: (Optional) Default: "Auto".

### 3. Voice Clone
`POST /tts/voice_clone`
Parameters (Form Data/File):
- `text`: The text to synthesize.
- `ref_text`: The transcript of the reference audio.
- `ref_audio`: The audio file to clone (3-10 seconds recommended).
- `language`: (Optional) Default: "Auto".
