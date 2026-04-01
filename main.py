import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from typing import List
import re
import uuid
from datetime import datetime

load_dotenv()

app = FastAPI(title="AI Summary Module")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class FAQ(BaseModel):
    question: str
    answer: str

class CleanText(BaseModel):
    extracted_text: str   # Teks bersih dari PDF

class SummaryTopics(BaseModel):
    summary: str
    topics: List[str]

class FullResponse(BaseModel):
    summary: str
    topics: List[str]
    faqs: List[FAQ]

def preprocess_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text.strip())

# ====================== STAGE 1: EKSTRAK TEKS BERSIH DARI PDF ======================
async def extract_clean_text(contents):
    prompt = """
You are an expert OCR and document transcription assistant.
Extract ALL visible text from the document accurately.
- Preserve paragraph structure as much as possible.
- Use markdown for headings, lists, and paragraphs if it helps clarity.
- Do NOT summarize or interpret yet. Just transcribe the text as cleanly as possible.
- Fix any obvious OCR errors (spelling, broken words).
- Output only the clean extracted text. No explanations.

Return ONLY the extracted text.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents + [prompt],
        config=types.GenerateContentConfig(temperature=0.1)
    )
    return response.text.strip()

# ====================== STAGE 2: SUMMARY + TOPICS ======================
async def generate_summary_topics(clean_text: str):
    prompt = """
Based on the following document text, do the following in English:
1. Write a concise academic summary (maximum 180 words).
2. Extract 6-8 conceptual main topics (high-level, meaningful).

Return ONLY valid JSON.
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[clean_text, prompt],
        config=types.GenerateContentConfig(
            temperature=0.3,
            response_mime_type="application/json",
            response_json_schema=SummaryTopics.model_json_schema()
        )
    )
    return SummaryTopics.model_validate_json(response.text)

# ====================== STAGE 3: FAQ ======================
async def generate_faqs(summary: str, topics: List[str]):
    topics_str = "\n".join([f"- {t}" for t in topics])
    prompt = f"""
Using this summary and topics, generate 5 insightful FAQ pairs that test deeper understanding.

Summary:
{summary}

Topics:
{topics_str}

Return ONLY valid JSON.
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[prompt],
        config=types.GenerateContentConfig(
            temperature=0.4,
            response_mime_type="application/json",
            response_json_schema={"type": "object", "properties": {"faqs": {"type": "array", "items": {"type": "object", "properties": {"question": {"type": "string"}, "answer": {"type": "string"}}}}}}
        )
    )
    result = response.text
    # Parse manually jika schema strict bermasalah
    import json
    data = json.loads(result)
    return data.get("faqs", [])

# ====================== MAIN ENDPOINT ======================
@app.post("/ai-summary")
async def ai_summary(text: str = Form(None), file: UploadFile = File(None)):
    if not text and not file:
        raise HTTPException(status_code=400, detail="Please provide text or a file")

    contents = []
    if file:
        if file.content_type not in ["application/pdf", "image/jpeg", "image/png", "image/jpg", "image/webp"]:
            raise HTTPException(status_code=400, detail="Only PDF and images supported")
        file_bytes = await file.read()
        contents.append(types.Part.from_bytes(data=file_bytes, mime_type=file.content_type))

    if text:
        contents.append(preprocess_text(text))

    try:
        # Stage 1: Extract clean text (penting untuk PDF scanned)
        if file:
            clean_text = await extract_clean_text(contents)
        else:
            clean_text = contents[0] if contents else ""

        # Stage 2 & 3
        st = await generate_summary_topics(clean_text)
        faqs = await generate_faqs(st.summary, st.topics)

        result = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now().isoformat(),
            "extracted_text": clean_text[:2000] + "..." if len(clean_text) > 2000 else clean_text,  # preview
            "summary": st.summary,
            "topics": st.topics,
            "faqs": faqs
        }

        return {"status": "success", **result}

    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)