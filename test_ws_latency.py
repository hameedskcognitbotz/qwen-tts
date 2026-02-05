import asyncio
import websockets
import json

async def test_ws():
    uri = "ws://localhost:8008/ws/chat"
    async with websockets.connect(uri) as websocket:
        # Get voice_id
        # We know one from previous tests: 61fe5baa-ee36-4427-a2f4-dffae3b640b0
        data = {
            "text": "Tell me a short joke.",
            "voice_id": "61fe5baa-ee36-4427-a2f4-dffae3b640b0",
            "history": "[]",
            "system_prompt": "You are a helpful assistant."
        }
        await websocket.send(json.dumps(data))
        
        while True:
            response = await websocket.recv()
            resp_data = json.loads(response)
            print(f"Received: {resp_data.get('status')} - {resp_data.get('text', '')[:20]}...")
            if resp_data.get("status") == "complete":
                break

if __name__ == "__main__":
    asyncio.run(test_ws())
