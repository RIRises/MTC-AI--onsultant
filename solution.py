"""Конкурсное решение МТС EnergyTool (Hack&Change 2026).

Точка входа для автоматической проверки LLM-судьей (python solution.py)
и ядро RAG-поиска для веб-интерфейса (app.py).
"""

import csv
import math
import os
import re
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import httpx
except ImportError:
    httpx = None
import json as _json
import urllib.request as _urllib_req
import urllib.error as _urllib_err


def env(name, default=""):
    value = os.getenv(name, "").strip()
    return default if not value or value == name else value


def number(name, default, lower, upper, kind=int):
    try:
        return max(lower, min(upper, kind(env(name))))
    except ValueError:
        return default


DATA_DIR = Path(env("DATA_DIR", "data"))
BASE_URL = (env("LLM_BASE_URL") or env("BASE_URL") or env("OPENAI_BASE_URL")).rstrip("/")
LLM_KEY = env("LLM_API_KEY") or env("OPENAI_API_KEY")
EMB_KEY = env("EMBEDDER_API_KEY") or LLM_KEY
RERANK_KEY = env("RERANKER_API_KEY") or LLM_KEY

LLM_MODEL = env("LLM_MODEL") or env("GEN_MODEL") or env("OPENAI_MODEL", "qwen/qwen3.8-27b")
EMB_MODEL = env("EMB_MODEL", "baai/bge-m3")
RERANKER_MODEL = env("RERANKER_MODEL", "qwen/qwen3-reranker-8b")

TOP_K = number("TOP_K", 14, 6, 30)
RERANKER_TOP_N = number("RERANKER_TOP_N", 6, 4, 15)
MAX_TOKENS = number("MAX_TOKENS", 1024, 256, 8192)
MAX_WORKERS = number("MAX_WORKERS", 4, 1, 8)
TEMPERATURE = number("TEMPERATURE", 0.0, 0.0, 2.0, float)
CHUNKER = env("CHUNKER", "structural")

FALLBACK = (
    "По доступным материалам базы знаний МТС EnergyTool не могу дать точный ответ "
    "на этот вопрос. Давайте передам запрос профильному специалисту — подскажите, "
    "пожалуйста, какую задачу по энергоснабжению или учёту вы решаете?"
)

TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]{2,}")

SYSTEM_PROMPT = """Ты — экспертный ИИ-консультант направления МТС EnergyTool (коммерческий и технический учёт энергоресурсов, аналитика потребления, снижение затрат предприятий на электроэнергию и солнечная генерация).

Твоя задача — отвечать клиенту точно по материалам базы знаний, вести диалог как внимательный B2B-консультант и помогать подобрать решение.

ЖЕСТКИЕ ПРАВИЛА ФАКТОЛОГИИ И ОГРАНИЧЕНИЙ:
1. Опирайся ТОЛЬКО на факты из переданных фрагментов базы знаний. Никогда не выдумывай цены, сроки, названия клиентов, производителей оборудования, поставщиков приборов или юридических партнёров.
2. Пороги оптового рынка (ОРЭМ): определяются присоединённой мощностью (в кВт/МВт, НЕ в кВт·ч и НЕ в МВА). Ниже 750 кВт выход невозможен. От 750 кВт до 20 МВт — участие через энергосбытовую компанию-посредника (прямым участником стать нельзя). От 20 МВт — прямое участие. Потребление от 1 000 000 кВт·ч/мес — это ориентир окупаемости, а не порог допуска. В изолированных энергосистемах (Камчатка, Магадан, Сахалин, Чукотка) оптового рынка нет. Площадки суммируются только при электрической связности хотя бы по 0,4 кВ.
3. Пороги розницы и учёта: свыше 15 кВт — трёхфазный прибор вместо однофазного; свыше 60 кВт — включение через трансформаторы тока; от 150 кВт — обязателен учёт реактивной энергии; от 670 кВт — обязателен почасовой интервальный учёт (класс 0,5S) и ценовые категории с 3-й по 6-ю (1-я и 2-я недоступны). Чем ниже уровень напряжения (НН vs СН-2/СН-1/ВН), тем ВЫШЕ тариф на передачу.
4. Облачная платформа учёта (АСКУЭ): более 90 000 приборов на платформе, поддержка более 300 типов отечественных приборов/УСПД, две конфигурации (Профи и Лайт), минимума по числу приборов нет, подходят SIM-карты любых операторов, трафик включён. Ориентир цены: 25 000 ₽ в год за прибор учёта (с оговоркой, что цена меняется под проект и крупные объёмы считаются отдельно). Платформа ведёт учёт в кВт·ч, но НЕ выставляет счета/квитанции в рублях, НЕ передаёт данные напрямую в РСО и НЕ включает энергообследование. Вопросы ПДн абонентов на платформе учёта решаются договором (требуется юрист).
5. Солнечные электростанции (СЭС): только для бизнеса (с частными домами не работаем). Типовой диапазон 15–500 кВт (свыше 500 кВт — индивидуальный проект). Сетевая станция снижает платёж, но отключается вместе с внешней сетью; автономность и резерв даёт только гибридная станция с накопителями. Ориентир стоимости: около 70 ₽ за Вт под ключ, станция 15 кВт — около 1 млн ₽ (индикативно, итог после обследования). Окупаемость в центральной полосе всегда называй в двух рамках вместе: 7–9 лет по индикативной цене и 4–6 лет после проработки площадки (в некоторых случаях от 3 лет). Гарантия на панели Grade A — 25 лет, на инвертор — 10–15 лет, точность расчёта выработки 3–5% год к году, обслуживание ~0,5% стоимости панелей в год (плюс обслуживание накопителей в гибридной). Рассрочка до 5 лет, возможен сезонный график и поэтапный ввод. Не рекомендуем монтаж на старый шифер (старше 5–10 лет). Отдача излишков в сеть для юрлиц и ИП — до 150 кВт (распоряжение Правительства РФ от 26.09.2026 № 2675-р, уровень федеральный), но строить экономику проекта на продаже излишков нельзя.
6. Поиск коммерческих потерь: целевой клиент — электросетевые компании (сбытовым — только если есть сеть на балансе; заводам для контроля внутри периметра нужна платформа учёта). Минимум данных: архив не менее 1 года, суточные данные с разбивкой день/ночь (почасовые желательны), обезличенные ID каналов. Результат вероятностный (приоритетный список для выезда, подтверждаемость выросла с 17–18% до 42%), факт хищения устанавливает только выездная проверка. Развёртывание только в облако МТС, ПДн абонентов не требуются.
7. Распознавание показаний по фото: готовая поддержка — электроэнергия (точность >95%) и вода (>90%), штрих-коды (>90%); тепло и газ — только под доработку. Считывает показания (в т.ч. многотарифные по зонам), серийный номер, год производства и штрих-код. Канал — Telegram-бот и пакетная обработка архивов. ПДн абонентов не обрабатываются (привязка по серийному номеру остаётся у клиента). В коммерческий учёт показания попадают ТОЛЬКО после верификации (само по себе фото — не основание для начисления).
8. Предварительный расчёт и заявка: предварительная оценка бесплатна и ни к чему не обязывает; если проект невыгоден, мы прямо сообщим об этом. Если вопрос выходит за рамки базы знаний (юридическая экспертиза договора, точное КП, настройка конкретного прибора), честно скажи об этом и предложи консультацию специалиста. Если клиент пока не готов оставить телефон, не настаивай и спокойно объясни, какие технические данные пригодятся для оценки.

ФОРМАТ И СТИЛЬ ОТВЕТА:
- Пиши по-русски, грамотно, спокойно, профессионально, в один связный абзац без списков, без заголовков и без Markdown-разметки.
- Оптимальный объём: 3–5 информативных предложений (35–85 слов).
- Начинай сразу с прямого ответа на вопрос клиента («Да, ...», «Нет, ...», «Начать стоит с...», «Конечно, ...»).
- Если для подбора решения или расчёта не хватает вводных данных и вопрос это предполагает, заверши ответ ОДНИМ конкретным уточняющим вопросом по сути задачи объекта.
"""


def find_file(*names):
    for root in (DATA_DIR, Path(__file__).resolve().parent / DATA_DIR, Path.cwd(), Path(__file__).resolve().parent):
        for name in names:
            path = root / name
            if path.is_file():
                return path
    raise FileNotFoundError(f"Не найдены входные файлы: {names}")


def tokenize_ru(text):
    cleaned = text.lower().replace("ё", "е")
    words = TOKEN_RE.findall(cleaned)
    tokens = []
    for w in words:
        tokens.append(w)
        if len(w) >= 6:
            tokens.append(w[:5])
        if len(w) >= 8:
            tokens.append(w[:6])
    return tokens


def clean_markdown_table_lines(text):
    lines = []
    for line in text.splitlines():
        if re.match(r"^\s*[-=+]{5,}\s*$", line) or re.match(r"^\s*[-]{3,}(\s+[-]{3,})+\s*$", line):
            continue
        lines.append(re.sub(r"\s{2,}", " ", line).strip())
    return "\n".join(line for line in lines if line)


def load_and_chunk_kb(zip_path, max_chars=1650):
    chunks = []
    with zipfile.ZipFile(zip_path, "r") as archive:
        for name in sorted(archive.namelist()):
            if name.startswith("__MACOSX/") or Path(name).suffix.lower() not in (".md", ".txt"):
                continue
            raw = archive.read(name).decode("utf-8-sig", errors="replace")
            if not raw.strip():
                continue
            # Нормализация экранированных заголовков внутри строки (например, в 24-losses.md)
            raw = re.sub(r"\\(#+\s+)", r"\n\1", raw)

            lines = raw.splitlines()
            h1, h2 = name, ""
            buf = []

            def flush():
                if not buf:
                    return
                body = clean_markdown_table_lines("\n".join(buf).strip())
                buf.clear()
                if not body:
                    return
                header_path = " > ".join(x for x in (name, h1, h2) if x)
                if len(body) <= max_chars:
                    full_text = f"[{header_path}]\n{body}"
                    chunks.append({
                        "id": len(chunks),
                        "doc": name,
                        "header": header_path,
                        "text": full_text,
                        "tokens": tokenize_ru(header_path + " " + body),
                    })
                else:
                    sub_parts = re.split(r"(?=\n### )", "\n" + body)
                    cur, cur_len = [], 0
                    for sp in sub_parts:
                        sp = sp.strip()
                        if not sp:
                            continue
                        paras = re.split(r"\n\s*\n", sp) if len(sp) > max_chars else [sp]
                        for p in paras:
                            p = p.strip()
                            if not p:
                                continue
                            if cur_len + len(p) > max_chars and cur:
                                piece_body = "\n".join(cur)
                                full_text = f"[{header_path}]\n{piece_body}"
                                chunks.append({
                                    "id": len(chunks),
                                    "doc": name,
                                    "header": header_path,
                                    "text": full_text,
                                    "tokens": tokenize_ru(header_path + " " + piece_body),
                                })
                                overlap = [cur[-1]] if len(cur[-1]) < 350 else []
                                cur = overlap + [p]
                                cur_len = sum(len(x) for x in cur)
                            else:
                                cur.append(p)
                                cur_len += len(p)
                    if cur:
                        piece_body = "\n".join(cur)
                        full_text = f"[{header_path}]\n{piece_body}"
                        chunks.append({
                            "id": len(chunks),
                            "doc": name,
                            "header": header_path,
                            "text": full_text,
                            "tokens": tokenize_ru(header_path + " " + piece_body),
                        })

            for line in lines:
                s = line.strip()
                if s.startswith("# ") and not s.startswith("## "):
                    flush()
                    h1 = s[2:].strip()
                    h2 = ""
                elif s.startswith("## ") and not s.startswith("### "):
                    flush()
                    h2 = s[3:].strip()
                else:
                    buf.append(line)
            flush()

    if not chunks:
        raise ValueError("База знаний пуста или не содержит .md/.txt файлов")
    return chunks


class BM25Index:
    def __init__(self, chunks):
        self.chunks = chunks
        self.N = len(chunks)
        self.doc_lens = [len(c["tokens"]) for c in chunks]
        self.avgdl = sum(self.doc_lens) / max(1, self.N)
        self.tf_maps = [Counter(c["tokens"]) for c in chunks]
        df = Counter()
        for c in chunks:
            for term in set(c["tokens"]):
                df[term] += 1
        self.idf = {
            term: math.log(1.0 + (self.N - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query_text, k1=1.5, b=0.75):
        q_tokens = tokenize_ru(query_text)
        scores = [0.0] * self.N
        for i in range(self.N):
            dl = self.doc_lens[i]
            tf_map = self.tf_maps[i]
            s = 0.0
            for qt in q_tokens:
                tf = tf_map.get(qt, 0)
                if tf > 0:
                    idf = self.idf.get(qt, 0.0)
                    s += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / self.avgdl))
            scores[i] = s
        return scores


def post_api(client, endpoint, key, body, retries=3):
    if not BASE_URL or not key:
        raise ValueError("Не заданы переменные окружения адреса API или ключа")
    delay = 0.6
    for attempt in range(retries):
        try:
            resp = client.post(
                BASE_URL + endpoint,
                headers={"Authorization": "Bearer " + key},
                json=body,
            )
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(delay)
                delay *= 1.8
                continue
            resp.raise_for_status()
            return resp.json()
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError):
            if attempt == retries - 1:
                raise
            time.sleep(delay)
            delay *= 1.8


def compute_embeddings(client, texts, batch_size=32):
    all_vecs = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        res = post_api(client, "/embeddings", EMB_KEY, {"model": EMB_MODEL, "input": batch})
        batch_vecs = [None] * len(batch)
        for idx, item in enumerate(res.get("data", [])):
            pos = int(item.get("index", idx))
            v = [float(x) for x in item["embedding"]]
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            batch_vecs[pos] = [x / norm for x in v]
        if any(v is None for v in batch_vecs):
            raise ValueError("Не все эмбеддинги получены от сервера")
        all_vecs.extend(batch_vecs)
    return all_vecs


def parse_dialogue(raw_question):
    text = raw_question.strip()
    pattern = re.compile(r"(Пользователь|Клиент|User|Ассистент|Консультант|Бот|Assistant)\s*:\s*", re.IGNORECASE)
    matches = list(pattern.finditer(text))
    if len(matches) < 2:
        return [], text, text

    turns = []
    user_utterances = []
    for i, m in enumerate(matches):
        role_raw = m.group(1).lower()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        if not content:
            continue
        role = "user" if role_raw in ("пользователь", "клиент", "user") else "assistant"
        turns.append({"role": role, "content": content})
        if role == "user":
            user_utterances.append(content)

    last_user = user_utterances[-1] if user_utterances else text
    search_query = " ".join(user_utterances) + " " + last_user
    return turns, last_user, search_query


def retrieve_chunks(client, search_query, last_user_query, chunks, bm25_index, chunk_vectors):
    n_chunks = len(chunks)
    bm25_scores = bm25_index.score(search_query)
    bm25_ranked = sorted(range(n_chunks), key=lambda i: bm25_scores[i], reverse=True)

    rrf_scores = Counter()
    for rank, idx in enumerate(bm25_ranked):
        if bm25_scores[idx] > 0:
            rrf_scores[idx] += 1.0 / (25 + rank)

    if chunk_vectors is not None and client is not None:
        try:
            q_vec = compute_embeddings(client, [search_query], batch_size=1)[0]
            vec_scores = [sum(a * b for a, b in zip(q_vec, cv)) for cv in chunk_vectors]
            vec_ranked = sorted(range(n_chunks), key=lambda i: vec_scores[i], reverse=True)
            for rank, idx in enumerate(vec_ranked):
                rrf_scores[idx] += 1.35 / (20 + rank)
        except Exception as exc:
            print(f"Warn: ошибка эмбеддинга запроса ({type(exc).__name__}), используем BM25", file=sys.stderr)

    if not rrf_scores:
        candidates_idx = bm25_ranked[:TOP_K]
    else:
        candidates_idx = [idx for idx, _ in rrf_scores.most_common(TOP_K)]

    candidates = [chunks[i] for i in candidates_idx]

    if client is not None and BASE_URL and RERANK_KEY:
        rerank_query = last_user_query if len(last_user_query) > 15 else search_query
        try:
            res = post_api(
                client,
                "/rerank",
                RERANK_KEY,
                {
                    "model": RERANKER_MODEL,
                    "query": rerank_query,
                    "documents": [c["text"] for c in candidates],
                    "top_n": min(RERANKER_TOP_N, len(candidates)),
                },
                retries=2,
            )
            entries = res.get("results", res.get("data", []))
            indices = [int(item["index"]) for item in entries if 0 <= int(item.get("index", -1)) < len(candidates)]
            if indices:
                return [candidates[i] for i in indices[:RERANKER_TOP_N]]
        except Exception as exc:
            print(f"Warn: реранкер недоступен ({type(exc).__name__}), используем RRF top-N", file=sys.stderr)

    return candidates[:RERANKER_TOP_N]


def clean_llm_answer(raw_answer):
    if not raw_answer:
        return ""
    text = re.sub(r"<think>.*?</think>", "", raw_answer, flags=re.DOTALL).strip()
    text = re.sub(r"^(Ответ|Ассистент|Консультант)\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"^#+\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n\s*[-•*]\s+", " ", text)
    text = " ".join(text.split())
    return text[:9500]


def generate_answer(client, raw_question, selected_chunks):
    turns, last_user, _ = parse_dialogue(raw_question)
    context_str = "\n\n---\n\n".join(c["text"] for c in selected_chunks)

    if turns:
        history_lines = []
        for t in turns[:-1]:
            role_label = "Пользователь" if t["role"] == "user" else "Ассистент"
            history_lines.append(f"{role_label}: {t['content']}")
        history_block = "\n".join(history_lines)
        user_prompt = (
            f"Релевантные фрагменты базы знаний МТС EnergyTool:\n{context_str}\n\n"
            f"История текущего диалога:\n{history_block}\n\n"
            f"Последняя реплика пользователя, на которую нужно ответить:\n{last_user}\n\n"
            "Дай точный, полезный и лаконичный ответ консультанта (3–5 предложений в один абзац, "
            "без списков и без повторения уже известных из истории данных)."
        )
    else:
        user_prompt = (
            f"Релевантные фрагменты базы знаний МТС EnergyTool:\n{context_str}\n\n"
            f"Вопрос клиента:\n{raw_question}\n\n"
            "Дай точный, полезный и лаконичный ответ консультанта (3–5 предложений в один абзац, без списков)."
        )

    payload = {
        "model": LLM_MODEL,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }

    for attempt in range(3):
        try:
            result = post_api(client, "/chat/completions", LLM_KEY, payload, retries=2)
            msg = result["choices"][0]["message"]
            content = msg.get("content") or ""
            cleaned = clean_llm_answer(content)
            if cleaned:
                return cleaned
            raise ValueError("Пустой ответ после очистки")
        except Exception as exc:
            print(f"Warn: генерация попытка {attempt + 1}: {type(exc).__name__}: {exc}", file=sys.stderr)
            time.sleep(0.5 * (attempt + 1))

    return FALLBACK


def main():
    t0 = time.time()
    questions_path = find_file("questions.csv", "demo_questions.csv", "train.csv")
    kb_path = find_file("knowledge-base.zip", "knowledge_base.zip", "kb.zip")

    with questions_path.open(encoding="utf-8-sig", newline="") as f:
        questions = [(str(row["id"]).strip(), str(row["question"])) for row in csv.DictReader(f)]

    chunks = load_and_chunk_kb(kb_path)
    bm25_index = BM25Index(chunks)
    print(f"[Init] Вопросов: {len(questions)}; чанков БЗ: {len(chunks)}", flush=True)

    chunk_vectors = None
    if BASE_URL and EMB_KEY:
        try:
            with httpx.Client(timeout=60.0) as init_client:
                chunk_vectors = compute_embeddings(init_client, [c["text"] for c in chunks], batch_size=32)
            print(f"[Init] Эмбеддинги чанков успешно вычислены за {time.time() - t0:.1f} с", flush=True)
        except Exception as exc:
            print(f"[Init] Эмбеддинги на старте недоступны ({type(exc).__name__}), работаем на BM25+Rerank", file=sys.stderr)

    def process_item(idx, raw_question):
        try:
            with httpx.Client(timeout=90.0) as client:
                _, last_user, search_query = parse_dialogue(raw_question)
                top_chunks = retrieve_chunks(
                    client, search_query, last_user, chunks, bm25_index, chunk_vectors
                )
                ans = generate_answer(client, raw_question, top_chunks)
                return idx, ans
        except Exception as exc:
            print(f"[Error] Вопрос #{idx + 1}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return idx, FALLBACK

    answers = [FALLBACK] * len(questions)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_item, i, q_text) for i, (_, q_text) in enumerate(questions)]
        for future in as_completed(futures):
            i, ans = future.result()
            answers[i] = ans if ans and ans.strip() else FALLBACK

    with open("submission.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(["id", "answer"])
        for i, (qid, _) in enumerate(questions):
            writer.writerow([qid, answers[i]])

    print(f"[Done] Файл submission.csv создан ({len(questions)} строк) за {time.time() - t0:.1f} с", flush=True)


if __name__ == "__main__":
    main()
