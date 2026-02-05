import torch
import soundfile as sf
import numpy as np
import io
import os
import uuid
import traceback
import sys
import json
import time
import base64
import threading
import asyncio
from typing import Optional, List, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, BitsAndBytesConfig
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Query, Body, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from qwen_tts import Qwen3TTSModel

# Add current directory to PATH so static ffmpeg can be found
os.environ["PATH"] = os.path.dirname(os.path.abspath(__file__)) + os.pathsep + os.environ["PATH"]

# Enable TF32 for Speed on Nvidia GPUs
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

app = FastAPI(
    title="Qwen3-TTS Private Inference Studio",
    description="Your local, private inference server for Qwen3-TTS with Voice Design and Clone.",
    version="2.1.0"
)

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Setup voice storage
VOICES_DIR = "saved_voices"
CACHE_DIR = os.path.join(VOICES_DIR, "cache")
os.makedirs(VOICES_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
METADATA_PATH = os.path.join(VOICES_DIR, "metadata.json")

import hashlib

def get_cache_key(text: str, voice_id: str, language: str, model_id: str) -> str:
    """Generate a unique hash for caching audio."""
    payload = f"{text}|{voice_id}|{language}|{model_id}"
    return hashlib.sha256(payload.encode()).hexdigest()

def get_cached_audio(cache_key: str) -> Optional[str]:
    """Return path to cached audio if it exists."""
    path = os.path.join(CACHE_DIR, f"{cache_key}.wav")
    return path if os.path.exists(path) else None

def load_voice_metadata() -> Dict:
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {}
    return {}

def save_voice_metadata(data: Dict):
    with open(METADATA_PATH, 'w') as f:
        json.dump(data, f, indent=4)

def infer_prosody(text: str) -> str:
    """Infer emotional tone from text for richer TTS."""
    text = text.lower()
    if any(w in text for w in ["happy", "great", "excellent", "wow", "love", "!", "nice"]):
        return "Cheerful and enthusiastic tone"
    if any(w in text for w in ["sorry", "sad", "unfortunately", "bad", "error", "fail"]):
        return "Sympathetic and apologetic tone"
    if any(w in text for w in ["question", "how", "what", "why", "where", "?"]):
        return "Inquisitive and curious tone"
    if len(text.split()) < 5:
        return "Warm and brief greeting tone"
    return "Neutral, professional conversational tone"

# Model Cache to avoid repeated loading
models = {}
llm_pipeline = {}
voice_prompt_cache = {} # Cache for VoiceClonePromptItem
active_tasks: Dict[str, asyncio.Task] = {} # Track active WS tasks for Barge-In

def get_llm():
    model_name = "Qwen/Qwen2.5-3B-Instruct"
    if "model" not in llm_pipeline:
        try:
            print(f"Loading LLM: {model_name}...")
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # Disable quantization for max speed on Blackwell
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa"
            )
            llm_pipeline["model"] = model
            llm_pipeline["tokenizer"] = tokenizer
            print("LLM loaded.")
        except Exception as e:
            print(f"Error loading LLM: {e}")
            return None, None
            
    return llm_pipeline.get("model"), llm_pipeline.get("tokenizer")

def get_model(model_name: str):
    if model_name not in models:
        try:
            # Revert TTS to bfloat16 (no quantization) for faster inference on Blackwell
            print(f"Attempting to load {model_name} with sdpa (bfloat16)...")
            models[model_name] = Qwen3TTSModel.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.bfloat16, # No 4-bit for TTS weights
                attn_implementation="sdpa"
            )
        except Exception as e:
            print(f"Failed to load with sdpa: {e}. Trying eager half precision...")
            try:
                models[model_name] = Qwen3TTSModel.from_pretrained(
                    model_name,
                    device_map="auto",
                    dtype=torch.float16,
                    attn_implementation="eager"
                )
            except Exception as e2:
                print(f"Failed to load with eager: {e2}. Falling back to default float16...")
                models[model_name] = Qwen3TTSModel.from_pretrained(
                    model_name,
                    device_map="auto",
                    dtype=torch.float16
                )
    return models[model_name]

@app.get("/")
async def read_index():
    return FileResponse('static/index.html')

@app.get("/clone")
async def read_clone():
    return FileResponse('static/clone.html')

@app.get("/chat")
async def read_chat():
    return FileResponse('static/chat.html')

@app.get("/call")
async def read_call():
    return FileResponse('static/call.html')

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.get("/models/{model_type}/info")
async def get_model_info(model_type: str):
    """
    Get supported speakers and languages for a specific model type.
    """
    model_id = ""
    if model_type == "CustomVoice":
        model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    elif model_type == "VoiceDesign":
        model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    elif model_type == "Base":
        model_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
    else:
        raise HTTPException(status_code=400, detail="Invalid model_type")

    model = get_model(model_id)
    
    return {
        "model_id": model_id,
        "supported_speakers": model.get_supported_speakers() if hasattr(model, 'get_supported_speakers') else [],
        "supported_languages": model.get_supported_languages() if hasattr(model, 'get_supported_languages') else []
    }

@app.post("/tts/custom_voice")
async def custom_voice(
    text: str = Form(..., description="The text to synthesize"),
    speaker: str = Form("Vivian", description="The speaker name"),
    language: str = Form("Auto", description="The language of the text"),
    instruct: Optional[str] = Form(None, description="Optional style instruction"),
    model_id: str = Form("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", description="The model ID to use")
):
    try:
        model = get_model(model_id)
        wavs, sr = model.generate_custom_voice(
            text=text,
            language=language,
            speaker=speaker,
            instruct=instruct
        )
        
        buffer = io.BytesIO()
        sf.write(buffer, wavs[0], sr, format='WAV')
        buffer.seek(0)
        
        return StreamingResponse(buffer, media_type="audio/wav")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/tts/voice_design")
async def voice_design(
    text: str = Form(..., description="The text to synthesize"),
    instruct: str = Form(..., description="Voice design instruction"),
    language: str = Form("Auto", description="The language of the text"),
    model_id: str = Form("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", description="The model ID to use")
):
    try:
        model = get_model(model_id)
        wavs, sr = model.generate_voice_design(
            text=text,
            language=language,
            instruct=instruct
        )
        
        buffer = io.BytesIO()
        sf.write(buffer, wavs[0], sr, format='WAV')
        buffer.seek(0)
        
        return StreamingResponse(buffer, media_type="audio/wav")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/voices")
async def list_voices():
    """List all saved voices."""
    metadata = load_voice_metadata()
    voice_list = []
    for vid, data in metadata.items():
        voice_list.append({
            "id": vid,
            "name": data.get("name", "Unknown"),
            "ref_text": data.get("ref_text", "")
        })
    return voice_list

@app.post("/chat/interact")
async def chat_interact(
    text: str = Form(..., description="User input text"),
    voice_id: str = Form(..., description="Voice ID to reply with"),
    history: str = Form("[]", description="JSON string of conversation history"),
    system_prompt: str = Form("You are a helpful conversational assistant. Keep your answers concise and natural for speech.", description="System prompt"),
    language: str = Form("Auto", description="Output language")
):
    try:
        # 1. Generate text response with LLM
        model, tokenizer = get_llm()
        if not model:
            response_text = f"I heard you say: {text}. (LLM not loaded)"
        else:
            messages = [{"role": "system", "content": system_prompt}]
            try:
                hist_list = json.loads(history)
                for msg in hist_list:
                   if "role" in msg and "content" in msg: 
                       messages.append(msg)
            except: pass
            
            messages.append({"role": "user", "content": text})
            text_input = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            model_inputs = tokenizer([text_input], return_tensors="pt").to(model.device)
            
            generated_ids = model.generate(**model_inputs, max_new_tokens=256, temperature=0.7, top_p=0.9)
            generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
            response_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

        # 2. TTS with Cache
        metadata = load_voice_metadata()
        if voice_id not in metadata:
            raise HTTPException(status_code=404, detail="Voice ID not found")
        
        voice_data = metadata[voice_id]
        ref_audio_path = os.path.join(VOICES_DIR, voice_data["filename"])
        ref_text_val = voice_data["ref_text"]
        
        # Audio Cache Hit Check
        audio_cache_key = get_cache_key(response_text, voice_id, language, "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        cached_path = get_cached_audio(audio_cache_key)
        if cached_path:
            return FileResponse(cached_path, media_type="audio/wav", headers={"X-Response-Text": json.dumps(response_text)})
            
        tts_model = get_model("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        prompt_cache_key = f"{voice_id}_{ref_text_val}"
        if prompt_cache_key not in voice_prompt_cache:
            voice_prompt_cache[prompt_cache_key] = tts_model.create_voice_clone_prompt(ref_audio=ref_audio_path, ref_text=ref_text_val)
        
        wavs, sr = tts_model.generate_voice_clone(text=response_text, language=language, voice_clone_prompt=voice_prompt_cache[prompt_cache_key])
        
        # Save to cache
        cache_path = os.path.join(CACHE_DIR, f"{audio_cache_key}.wav")
        sf.write(cache_path, wavs[0], sr, format='WAV')
        
        buffer = io.BytesIO()
        sf.write(buffer, wavs[0], sr, format='WAV')
        buffer.seek(0)
        
        return StreamingResponse(buffer, media_type="audio/wav", headers={"X-Response-Text": json.dumps(response_text)})
        
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

async def run_conversational_pipeline(websocket: WebSocket, data: dict, metadata: dict):
    """Core logic for LLM -> Sentence -> TTS pipeline with cancellation support."""
    executor = None
    try:
        user_text = data.get("text")
        voice_id = data.get("voice_id")
        history_str = data.get("history", "[]")
        system_prompt = data.get("system_prompt", "You are a helpful assistant.")
        
        model, tokenizer = get_llm()
        if not model:
            await websocket.send_json({"error": "LLM not loaded"})
            return

        messages = [{"role": "system", "content": system_prompt}]
        try:
            hist_list = json.loads(history_str) if isinstance(history_str, str) else history_str
            for msg in hist_list:
                if "role" in msg and "content" in msg: messages.append(msg)
        except: pass
        
        messages.append({"role": "user", "content": user_text})
        text_input = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text_input], return_tensors="pt").to(model.device)
        
        print(f"[Core] Starting pipeline for: {user_text}")
        llm_start = time.time()
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        generation_kwargs = dict(**model_inputs, streamer=streamer, max_new_tokens=256, temperature=0.7, top_p=0.9)
        
        thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()
        
        tts_model = get_model("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        voice_data = metadata[voice_id]
        prompt_cache_key = f"{voice_id}_{voice_data['ref_text']}"
        if prompt_cache_key not in voice_prompt_cache:
            voice_prompt_cache[prompt_cache_key] = tts_model.create_voice_clone_prompt(
                ref_audio=os.path.join(VOICES_DIR, voice_data['filename']), ref_text=voice_data['ref_text']
            )

        full_response, sentence_buffer, pending_tasks = "", "", []
        import concurrent.futures
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

        def run_tts(chunk, prompt, style_instruct): 
            # Check if generate_voice_clone supports instruct (most Qwen-TTS versions do via kwargs)
            return tts_model.generate_voice_clone(
                text=chunk, 
                voice_clone_prompt=prompt,
                instruct=style_instruct
            )

        for new_text in streamer:
            if asyncio.current_task().cancelled(): return
            sentence_buffer += new_text
            full_response += new_text
            
            # Improved Sentence Boundary: Match terminal punctuation followed by space or end of string
            import re
            sentences = re.split(r'(?<=[.!?])\s+', sentence_buffer)
            
            if len(sentences) > 1:
                for i in range(len(sentences) - 1):
                    sentence = sentences[i].strip()
                    if len(sentence) > 3:
                        # Infer style for this specific sentence
                        style = infer_prosody(sentence)
                        cache_key = get_cache_key(sentence + style, voice_id, "Auto", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
                        cached = get_cached_audio(cache_key)
                        
                        if cached:
                            with open(cached, "rb") as f:
                                audio_b64 = base64.b64encode(f.read()).decode('utf-8')
                            await websocket.send_json({"status": "partial_audio", "text": sentence, "audio": audio_b64, "cached": True})
                        else:
                            fut = asyncio.get_event_loop().run_in_executor(executor, run_tts, sentence, voice_prompt_cache[prompt_cache_key], style)
                            pending_tasks.append((sentence, fut, cache_key))
                        
                        while pending_tasks:
                            txt, fut, t_key = pending_tasks[0]
                            if fut.done() or len(pending_tasks) > 1:
                                try:
                                    wavs, sr = await fut
                                    pending_tasks.pop(0)
                                    sf.write(os.path.join(CACHE_DIR, f"{t_key}.wav"), wavs[0], sr, format='WAV')
                                    buffer = io.BytesIO()
                                    sf.write(buffer, wavs[0], sr, format='WAV')
                                    buffer.seek(0)
                                    await websocket.send_json({
                                        "status": "partial_audio", "text": txt, 
                                        "audio": base64.b64encode(buffer.read()).decode('utf-8'), "cached": False
                                    })
                                except Exception as e:
                                    print(f"TTS Error in task: {e}")
                                    pending_tasks.pop(0)
                            else: break
                sentence_buffer = sentences[-1]

        if sentence_buffer.strip():
            sentence = sentence_buffer.strip()
            style = infer_prosody(sentence)
            wavs, sr = await asyncio.get_event_loop().run_in_executor(executor, run_tts, sentence, voice_prompt_cache[prompt_cache_key], style)
            buffer = io.BytesIO()
            sf.write(buffer, wavs[0], sr, format='WAV')
            buffer.seek(0)
            await websocket.send_json({"status": "partial_audio", "text": sentence, "audio": base64.b64encode(buffer.read()).decode('utf-8'), "cached": False})

        await websocket.send_json({"status": "complete", "full_text": full_response})
    except asyncio.CancelledError: raise
    except Exception as e:
        traceback.print_exc()
        try: await websocket.send_json({"error": str(e)})
        except: pass
    finally:
        if executor: executor.shutdown(wait=False)

@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    await websocket.accept()
    ws_id = str(id(websocket))
    metadata = load_voice_metadata()
    try:
        while True:
            data = await websocket.receive_json()
            if ws_id in active_tasks and not active_tasks[ws_id].done():
                active_tasks[ws_id].cancel()
                try: await active_tasks[ws_id]
                except asyncio.CancelledError: pass
            
            if data.get("type") == "interrupt":
                await websocket.send_json({"status": "interrupted"})
                continue
            
            if not data.get("text"): continue
            active_tasks[ws_id] = asyncio.create_task(run_conversational_pipeline(websocket, data, metadata))
    except WebSocketDisconnect: pass
    finally:
        if ws_id in active_tasks:
            active_tasks[ws_id].cancel()
            del active_tasks[ws_id]

@app.post("/voices")
async def save_new_voice(
    name: str = Form(..., description="Name of the voice"),
    ref_text: str = Form(..., description="Reference transcript"),
    ref_audio: UploadFile = File(..., description="Reference audio file")
):
    try:
        voice_id = str(uuid.uuid4())
        ext = os.path.splitext(ref_audio.filename)[1] if ref_audio.filename else ".wav"
        filename = f"{voice_id}{ext}"
        filepath = os.path.join(VOICES_DIR, filename)
        content = await ref_audio.read()
        with open(filepath, "wb") as f: f.write(content)
        metadata = load_voice_metadata()
        metadata[voice_id] = {"name": name, "ref_text": ref_text, "filename": filename}
        save_voice_metadata(metadata)
        return {"id": voice_id, "name": name, "status": "saved"}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/voices/{voice_id}")
async def delete_voice(voice_id: str):
    metadata = load_voice_metadata()
    if voice_id not in metadata: raise HTTPException(status_code=404, detail="Voice not found")
    try:
        filename = metadata[voice_id]["filename"]
        filepath = os.path.join(VOICES_DIR, filename)
        if os.path.exists(filepath): os.remove(filepath)
        del metadata[voice_id]
        save_voice_metadata(metadata)
        return {"status": "deleted"}
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))

@app.post("/tts/voice_clone")
async def voice_clone(
    text: str = Form(..., description="The text to synthesize"),
    ref_text: Optional[str] = Form(None, description="The transcript of the reference audio"),
    language: str = Form("Auto", description="The language of the text"),
    ref_audio: Optional[UploadFile] = File(None, description="3-10s reference audio file"),
    voice_id: Optional[str] = Form(None, description="ID of a saved voice to use"),
    model_id: str = Form("Qwen/Qwen3-TTS-12Hz-1.7B-Base", description="The model ID to use")
):
    temp_path = None
    try:
        if voice_id:
            metadata = load_voice_metadata()
            if voice_id not in metadata: raise HTTPException(status_code=404, detail="Voice ID not found")
            voice_data = metadata[voice_id]
            ref_audio_path, ref_text_val = os.path.join(VOICES_DIR, voice_data["filename"]), voice_data["ref_text"]
        elif ref_audio and ref_text:
            ext = os.path.splitext(ref_audio.filename)[1] or ".wav"
            temp_path = f"temp_{uuid.uuid4()}{ext}"
            with open(temp_path, "wb") as f: f.write(await ref_audio.read())
            ref_audio_path, ref_text_val = temp_path, ref_text
        else: raise HTTPException(status_code=400, detail="Missing voice parameters")
        
        model = get_model(model_id)
        wavs, sr = model.generate_voice_clone(text=text, language=language, ref_audio=ref_audio_path, ref_text=ref_text_val)
        buffer = io.BytesIO()
        sf.write(buffer, wavs[0], sr, format='WAV')
        buffer.seek(0)
        return StreamingResponse(buffer, media_type="audio/wav")
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_path and os.path.exists(temp_path): os.remove(temp_path)

if __name__ == "__main__":
    import uvicorn
    print("\n🚀 Qwen3-TTS Studio v2.1.0 is ready!")
    print("👉 Local Access: http://localhost:8008")
    uvicorn.run(app, host="0.0.0.0", port=8008)
