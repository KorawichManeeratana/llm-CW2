import json, os
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from openai import AsyncOpenAI
from dotenv import load_dotenv
load_dotenv()

client = AsyncOpenAI(
    api_key=os.environ["OPENAI_API_KEY"],        # จาก Render env vars
    base_url=os.environ.get("OPENAI_BASE_URL"),
)
MODEL = os.environ.get("MODEL", "gemma-4-E4B-it")

app = FastAPI()

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)

async def token_stream(msgs):
    try:
        stream = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": "You are a concise assistant."}] + msgs,
            stream=True,
        )
        async for chunk in stream:
            tok = chunk.choices[0].delta.content or ""
            if tok:
                yield f"data: {json.dumps({'token': tok})}\n\n"
    except Exception as e:
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
    yield "data: [DONE]\n\n"

@app.post("/api/chat")
async def chat(req: ChatRequest):
    msgs = [m.model_dump() for m in req.messages]
    return StreamingResponse(
        token_stream(msgs),
        media_type="text/event-stream",
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )

# ต้องอยู่บรรทัดสุดท้ายเสมอ ไม่งั้นจะกลืน /api/chat
app.mount("/", StaticFiles(directory="static", html=True), name="static")