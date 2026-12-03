# All calls to Gemini live here: embeddings, answers with citations, and themes.

import json

import numpy as np

EMBED_MODEL = "gemini-embedding-001"
EMBED_SIZE = 768          # smaller vectors, almost the same quality, much less memory
# tried in order; "gemini-flash-latest" always points to Google's current Flash model
CHAT_MODELS = ["gemini-flash-latest", "gemini-2.5-flash"]


def make_client(key):
    from google import genai
    from google.genai import types
    try:
        opts = types.HttpOptions(timeout=60_000, retry_options=types.HttpRetryOptions(attempts=2))
    except Exception:
        opts = types.HttpOptions(timeout=60_000)
    return genai.Client(api_key=key, http_options=opts)


def embed(client, texts, batch=20):
    """Text -> unit-length vectors (so a dot product is the cosine similarity).
    The free Gemini tier limits requests per minute, so on a rate-limit error
    it waits and tries again instead of giving up."""
    import time
    from google.genai import types
    out = []
    for i in range(0, len(texts), batch):
        for attempt in range(4):
            try:
                res = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=texts[i:i + batch],
                    config=types.EmbedContentConfig(output_dimensionality=EMBED_SIZE),
                )
                break
            except Exception as e:
                busy = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
                if not busy or attempt == 3:
                    raise
                time.sleep(15 * (attempt + 1))
        out.extend(e.values for e in res.embeddings)
    v = np.array(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def ask(client, prompt, as_json=False):
    from google.genai import types
    config = types.GenerateContentConfig(temperature=0.2)
    if as_json:
        config = types.GenerateContentConfig(temperature=0.2, response_mime_type="application/json")
    problem = None
    for model in CHAT_MODELS:
        try:
            text = client.models.generate_content(model=model, contents=prompt, config=config).text
            if text:
                return text
        except Exception as e:
            problem = e
    raise RuntimeError(f"Gemini did not answer: {problem}")


def answer(client, question, found, history):
    """found: list of chunks. The model must cite them as [1], [2] ..."""
    sources = "\n\n".join(
        f"[{i}] ({c['file']}, {c.get('unit', 'page')} {c['page']})\n{c['text']}" for i, c in enumerate(found, start=1)
    )
    chat = "\n".join(f"{who}: {text}" for who, text in history[-4:])
    prompt = f"""You answer questions about the user's documents using ONLY the sources below.

Rules:
- After every fact, put the source number in square brackets, like [2] or [1][3].
- If the sources do not contain the answer, say clearly that the documents don't cover it. Do not guess.
- Keep numbers, names and units exactly as written in the sources.
- Reply in the language the question is asked in (English, Hindi or Hinglish).
- Be clear and to the point; use short bullet points when listing things.

Earlier in this chat:
{chat or "(nothing yet)"}

Sources:
{sources}

Question: {question}"""
    return ask(client, prompt)


def themes(client, pages, per_file_chars=12000):
    """Common themes across ALL files, each linked to the files that discuss it."""
    by_file = {}
    for p in pages:
        by_file.setdefault(p["file"], []).append(p["text"])
    blocks = []
    for name, texts in by_file.items():
        text = "\n".join(texts)
        if len(text) > per_file_chars:
            # long file: take the start, middle and end so the whole file is represented
            third = per_file_chars // 3
            mid = len(text) // 2
            text = text[:third] + "\n...\n" + text[mid - third // 2: mid + third // 2] + "\n...\n" + text[-third:]
        blocks.append(f'=== FILE: "{name}" ===\n{text}')
    names = list(by_file)
    prompt = f"""Find the 4 to 7 most important themes across these documents.

Return JSON only: a list of objects with keys
  "theme": short title,
  "summary": two sentences,
  "files": list of file names that discuss it, chosen ONLY from {json.dumps(names)}.

Documents:
{chr(10).join(blocks)}"""
    raw = ask(client, prompt, as_json=True).strip()
    if raw.startswith("```"):
        raw = raw.strip("`").removeprefix("json").strip()
    items = json.loads(raw)
    # never show a file name the model made up
    for t in items:
        t["files"] = [f for f in t.get("files", []) if f in by_file]
    return items
