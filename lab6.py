import json
from pathlib import Path

from llm_client import ask, embed, save_json
from vector_store import VectorStore

BASE = Path(__file__).parent
CATEGORIES = ["програмування", "штучний інтелект", "бази даних", "комп'ютерні мережі"]


TESTS = [
    ("Цикл for дозволяє повторити блок коду для кожного елемента списку.", "програмування"),
    ("Модель навчається на розмічених прикладах і передбачає клас нового об'єкта.", "штучний інтелект"),
    ("Запит SELECT з умовою WHERE повертає лише рядки, які відповідають умові.", "бази даних"),
    ("Маршрутизатор передає пакети між різними підмережами за IP-адресою.", "комп'ютерні мережі"),
    ("Функція повертає результат обчислень за допомогою оператора return.", "програмування"),
    ("Протокол TCP гарантує доставку даних у правильному порядку.", "комп'ютерні мережі"),
    ("Первинний ключ однозначно ідентифікує кожен запис у таблиці.", "бази даних"),
    ("Велика мовна модель генерує текст, передбачаючи наступний токен.", "штучний інтелект"),
    ("Індекс прискорює пошук рядків, але сповільнює додавання нових записів.", "бази даних"),
    ("Для навчання нейромережі на Python використовують бібліотеку PyTorch.", "штучний інтелект"),
]

INSTRUCTION = ("Визнач категорію наведеного тексту.\n"
               "Можливі категорії: програмування, штучний інтелект, бази даних, комп'ютерні мережі.\n"
               "Поверни лише назву категорії, без пояснень.")


EXAMPLES = [
    ("Python є мовою програмування високого рівня.", "програмування"),
    ("Клас описує властивості та методи об'єктів.", "програмування"),
    ("Нейронна мережа складається з набору взаємопов'язаних нейронів.", "штучний інтелект"),
    ("Кластеризація об'єднує схожі об'єкти в групи без міток.", "штучний інтелект"),
    ("Реляційна база даних зберігає інформацію у вигляді таблиць.", "бази даних"),
    ("Транзакцію можна скасувати командою ROLLBACK.", "бази даних"),
    ("Служба DNS перетворює доменне ім'я на IP-адресу.", "комп'ютерні мережі"),
    ("Комутатор з'єднує комп'ютери в локальній мережі.", "комп'ютерні мережі"),
]


def normalize(answer):
    
    a = answer.strip().lower().replace("’", "'").strip(" .\"«»*")
    for cat in CATEGORIES:
        if cat in a:
            return cat
    if "мереж" in a and "нейро" not in a:
        return "комп'ютерні мережі"
    return "інше: " + answer.strip()[:40]



def prompt_approach(text):
    return ask("prompt", text, f"{INSTRUCTION}\n\nТекст: {text}\nКатегорія:")



def build_store():
   
    chunks = []
    for doc in sorted((BASE / "docs").glob("*.txt")):
        for part in [p.strip() for p in doc.read_text(encoding="utf-8").split("\n\n") if p.strip()]:
            chunks.append({"id": f"chunk_{len(chunks) + 1:02d}", "source": doc.name, "text": part})
    store = VectorStore()
    store.add(chunks, embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT"))
    store.save()
    print(f"База документів: {len(chunks)} фрагментів із 4 документів\n")
    return store


def rag_approach(text, query_vector, store):
    hits = store.search(query_vector, k=3)
    context = "\n\n".join(f"[Документ: {h['source']}]\n{h['text']}" for h in hits)
    prompt = (f"{INSTRUCTION}\nВикористай наведений контекст із бази документів: "
              f"назва документа підказує категорію.\n\nКонтекст:\n{context}\n\n"
              f"Текст: {text}\nКатегорія:")
    return ask("rag", text, prompt), hits



def finetune_approach(text):
    examples = "\n\n".join(f"Текст: {t}\nКатегорія: {c}" for t, c in EXAMPLES)
    return ask("finetune", text, f"{INSTRUCTION}\n\nПриклади:\n\n{examples}\n\nТекст: {text}\nКатегорія:")


if __name__ == "__main__":
    store = build_store()
    query_vectors = embed([t for t, _ in TESTS], "RETRIEVAL_QUERY")   

    rows, correct = [], {"prompt": 0, "rag": 0, "finetune": 0}
    for n, ((text, gold), qv) in enumerate(zip(TESTS, query_vectors), 1):
        p = normalize(prompt_approach(text))
        r_raw, hits = rag_approach(text, qv, store)
        r = normalize(r_raw)
        f = normalize(finetune_approach(text))
        for key, value in (("prompt", p), ("rag", r), ("finetune", f)):
            correct[key] += value == gold
        rows.append({"n": n, "text": text, "gold": gold, "prompt": p, "rag": r, "finetune": f,
                     "rag_sources": [h["source"] for h in hits],
                     "rag_best_score": hits[0]["score"]})
        mark = lambda x: "✓" if x == gold else "✗"
        print(f"{n:2}. {text[:55]}...\n    правильно: {gold} | Prompt: {p} {mark(p)} | "
              f"RAG: {r} {mark(r)} | Fine-tuning: {f} {mark(f)}")

    total = len(TESTS)
    accuracy = {k: round(v / total, 2) for k, v in correct.items()}
    print("\nПравильних відповідей:")
    for name, key in (("Prompt Engineering", "prompt"), ("RAG", "rag"), ("Імітація Fine-tuning", "finetune")):
        print(f"  {name}: {correct[key]}/{total}  (точність {accuracy[key]:.0%})")

    save_json("lab6_results", {"rows": rows, "correct": correct, "accuracy": accuracy})

    
    md = ["| № | Вхідні дані | Правильна відповідь | Prompt | RAG | Імітація Fine-tuning |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['n']} | {r['text']} | {r['gold']} | {r['prompt']} | {r['rag']} | {r['finetune']} |")
    md.append(f"| | **Правильних** | | {correct['prompt']}/{total} | {correct['rag']}/{total} | "
              f"{correct['finetune']}/{total} |")
    (BASE / "results.md").write_text("# Результати лабораторної роботи №6\n\n" + "\n".join(md) +
                                     "\n\nДеталі (джерела RAG): results/lab6_results.json\n",
                                     encoding="utf-8")
    print("\nЗбережено: results.md, results/lab6_results.json")
