# Qwen3-TTS Server API Documentation (v2.1.0)

The Qwen3-TTS server provides a high-performance, streaming-first API for conversational AI. It supports standard RESTful synthesis as well as a low-latency, duplex WebSocket for real-time "Barge-In" interactions.

---

## 🎙 1. WebSocket API: Real-time Conversational (Recommended)

This endpoint is the backbone for low-latency voice apps. It handles LLM response generation and simultaneous TTS synthesis with **Barge-In** support.

**URL**: `ws://localhost:8008/ws/chat`

### Client Message (JSON)
| Field | Type | Description |
| :--- | :--- | :--- |
| `text` | `string` | The user's input text. |
| `voice_id` | `string` | The ID of the cloned voice to use for the response. |
| `history` | `array` | (Optional) Conversation history list `[{role, content}]`. |
| `system_prompt`| `string` | (Optional) Instructions for the LLM. |
| `type` | `string` | Use `"interrupt"` to manually stop current speech. |

### Server Response (JSON)
| Status | Description |
| :--- | :--- |
| `partial_audio`| Contains `audio` (Base64 WAV) for a single sentence and `text` (the transcript). |
| `complete` | Sent when the full LLM response has been processed. |
| `interrupted` | Sent if the previous task was cancelled by the user. |

---

## 🔊 2. REST API: Speech Synthesis

These endpoints are used for generating one-off audio clips or specific voice designs.

### A. Custom Voice Synthesis
Generates speech using pre-defined system speakers.
- **Endpoint**: `POST /tts/custom_voice`
- **Format**: `multipart/form-data`

| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `text` | `string` | Yes | Text to synthesize. |
| `speaker` | `string` | No | Speaker name (e.g., `"Vivian"`). |
| `language` | `string` | No | `"Auto"`, `"Chinese"`, `"English"`, etc. |
| `instruct` | `string` | No | Style instruction (e.g., `"excited"`, `"slow"`). |

### B. Voice Design
Creates a unique voice from a natural language description.
- **Endpoint**: `POST /tts/voice_design`
- **Format**: `multipart/form-data`

| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `text` | `string` | Yes | Text to synthesize. |
| `instruct` | `string` | Yes | Voice description (e.g., `"deep male voice with a calm tone"`). |

---

## 👥 3. Voice Management API

### A. List Saved Voices
- **Endpoint**: `GET /voices`
- **Returns**: A list of objects containing `id`, `name`, and `ref_text`.

### B. Register New Voice (Clone)
Clones a voice from a reference audio file.
- **Endpoint**: `POST /voices`
- **Format**: `multipart/form-data`

| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `name` | `string` | Yes | Human-readable name for the voice. |
| `ref_text` | `string` | Yes | Accurate transcript of the reference audio. |
| `ref_audio` | `file` | Yes | 3-10s audio file (WAV/MP3). |

### C. Delete Voice
- **Endpoint**: `DELETE /voices/{voice_id}`

---

## ⚡️ 4. Advanced Features

### Audio Caching (v2.1+)
The server automatically caches synthesized sentences using a SHA-256 hash of the content and metadata. 
- **WebSocket Response**: Includes a `"cached": true/false` flag.
- **Chat/Interact Header**: `X-Response-Text` header contains the LLM's text response.

### Conversational Interact (One-Shot)
Standard HTTP alternative to the WebSocket for turn-based chat.
- **Endpoint**: `POST /chat/interact`
- **Returns**: Streaming WAV audio with `X-Response-Text` header.

---

## 🛠 5. System Health
- **Endpoint**: `GET /health`
- **Endpoint**: `GET /models/{model_type}/info` (Returns supported speakers/languages for `CustomVoice`, `VoiceDesign`, or `Base`).
