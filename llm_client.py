import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

BASE = Path(__file__).parent
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")   
EMBED_MODEL = "gemini-embedding-001"                         
EMBED_DIM = 768                                              

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise SystemExit("Не знайдено GEMINI_API_KEY у файлі .env")
client = genai.Client(api_key=api_key)


def save_json(name, data):
    (RESULTS / f"{name}.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _retry(call, what):
    
    for attempt in range(1, 5):
        try:
            return call()
        except Exception as error:
            text = str(error)
            if "PerDay" in text or "per day" in text.lower():
                raise SystemExit("Вичерпано денний ліміт API. Змініть GEMINI_MODEL у .env "
                                 "або запустіть пізніше: виконані кроки збережено.")
            wait = 20 * attempt
            print(f"   {what}: помилка ({text[:100]}), повтор через {wait} с")
            time.sleep(wait)
    raise SystemExit(f"{what}: не вдалося після 4 спроб")


def ask(task, title, prompt, system=None, temperature=0.0):
    
    records = load_json(task) or []
    for r in records:
        if r["title"] == title:
            print(f"-> {title}: вже є, пропускаю")
            return r["answer"]

    print(f"-> {title}")
    config = types.GenerateContentConfig(system_instruction=system, temperature=temperature)
    response = _retry(lambda: client.models.generate_content(
        model=MODEL, contents=prompt, config=config), "LLM")

    records.append({"title": title, "model": response.model_version or MODEL,
                    "temperature": temperature, "system": system,
                    "prompt": prompt, "answer": response.text})
    save_json(task, records)
    time.sleep(5)   
    return response.text


def embed(texts, task_type):
    
    config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM)
    vectors = []
    for i in range(0, len(texts), 50):          
        batch = texts[i:i + 50]
        response = _retry(lambda: client.models.embed_content(
            model=EMBED_MODEL, contents=batch, config=config), "Embeddings")
        vectors.extend(e.values for e in response.embeddings)
    return vectors
