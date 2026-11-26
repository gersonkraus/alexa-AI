import asyncio
import json
import logging
import os
import re
import secrets
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta
from itertools import zip_longest
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
from cryptography.fernet import Fernet, InvalidToken
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from policy import is_news_query, is_result_query, normalize, plan_search, search_query
from providers import get_provider

logger = logging.getLogger("gateway")
logger.setLevel(logging.INFO)

app = FastAPI(title="Alexa Ollama V2 gateway", version="2.2.0")
DB_PATH = os.getenv("DB_PATH", "/data/alexa_memory.sqlite3")
GATEWAY_TOKEN = os.getenv("GATEWAY_TOKEN", "")
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", GATEWAY_TOKEN)
ENCRYPTION_KEY = os.getenv("SETTINGS_ENCRYPTION_KEY", "")
ADMIN_HTML = Path(__file__).with_name("admin.html")
TIMEZONE = os.getenv("TIMEZONE", "America/Sao_Paulo")

DEFAULTS = {
    "llm_provider": os.getenv("LLM_PROVIDER", "ollama"),
    "llm_url": os.getenv("LLM_URL", "https://ollama.com/api/chat"),
    "llm_model": os.getenv("LLM_MODEL", "gpt-oss:20b"),
    # Modelo usado quando o principal recusa por limite de uso (HTTP 429). No
    # Groq cada modelo tem seu próprio limite por minuto, então o 20B costuma
    # estar livre quando o 120B estoura. Vazio: sem modelo reserva.
    "llm_fallback_model": os.getenv("LLM_FALLBACK_MODEL", ""),
    "web_search_url": os.getenv("WEB_SEARCH_URL", "https://ollama.com/api/web_search"),
    # Só para APIs de busca que exigem escolher o provedor no corpo (ex.: 9router,
    # que responde 400 "Missing required field: provider (or model)" sem ele).
    # Vazio: o campo não é enviado, como a API do Ollama espera.
    "web_search_model": os.getenv("WEB_SEARCH_MODEL", ""),
    # Região e idioma da busca, enviados só quando preenchidos (o 9router repassa
    # ao Brave). O Brave recusa "pt" com 422; o valor aceito é "pt-br".
    "web_search_country": os.getenv("WEB_SEARCH_COUNTRY", ""),
    "web_search_language": os.getenv("WEB_SEARCH_LANGUAGE", ""),
    "tool_calling_enabled": os.getenv("TOOL_CALLING_ENABLED", "false").strip().lower() == "true",
    "system_prompt": os.getenv("SYSTEM_PROMPT", "Você é um assistente de voz em português do Brasil. Responda de forma breve, natural e honesta."),
    "temperature": float(os.getenv("TEMPERATURE", "0.2")),
    "max_tokens": int(os.getenv("MAX_TOKENS", "120")),
    # Deve ficar abaixo do request_timeout_seconds da Lambda (config.example.json),
    # senão a Lambda desiste antes da Railway, e o erro vira timeout genérico em vez
    # da mensagem específica que o gateway devolveria.
    "timeout_seconds": float(os.getenv("TIMEOUT_SECONDS", "3.5")),
    "max_messages": int(os.getenv("MAX_MESSAGES", "16")),
}


class ChatRequest(BaseModel):
    # amzn1.ask.account.* (o userId que a Lambda usa como conversation_id) passa
    # tranquilamente de 250 caracteres — 160 rejeitava toda requisição real com
    # 422, algo que só um teste com um userId de verdade revela.
    conversation_id: str = Field(min_length=8, max_length=400)
    # Pergunta crua do usuário. A decisão de buscar (e a busca em si) é toda
    # daqui pra frente — a Lambda não faz mais nenhum pré-processamento quando
    # o gateway está configurado.
    message: str = Field(min_length=1, max_length=5000)
    # Regras obrigatórias de voz vindas da Lambda (sem markdown, poucas frases, etc.).
    # A personalidade continua vindo de settings["system_prompt"], editável pelo painel.
    voice_rules: str | None = Field(default=None, max_length=2000)


class SettingsUpdate(BaseModel):
    llm_provider: str = Field(pattern="^(ollama|openai|anthropic)$")
    llm_url: str = Field(min_length=8, max_length=300)
    llm_model: str = Field(min_length=2, max_length=120)
    llm_fallback_model: str = Field(default="", max_length=120)
    api_key: str | None = Field(default=None, max_length=500)
    web_search_url: str = Field(default="", max_length=300)
    web_search_model: str = Field(default="", max_length=120)
    web_search_country: str = Field(default="", max_length=10)
    web_search_language: str = Field(default="", max_length=10)
    web_search_key: str | None = Field(default=None, max_length=500)
    tool_calling_enabled: bool = False
    system_prompt: str = Field(min_length=20, max_length=5000)
    temperature: float = Field(ge=0, le=2)
    max_tokens: int = Field(ge=40, le=1000)
    timeout_seconds: float = Field(ge=2, le=30)
    max_messages: int = Field(ge=2, le=50)


def connect():
    return sqlite3.connect(DB_PATH, timeout=10)


def init_db():
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    with closing(connect()) as conn:
        conn.execute("create table if not exists messages (conversation_id text, role text, content text, created real)")
        conn.execute("create table if not exists settings (key text primary key, value text not null, updated real not null)")
        conn.commit()


@app.on_event("startup")
def startup():
    init_db()


def token_matches(received, expected):
    return bool(expected and received and secrets.compare_digest(received, expected))


def require_gateway(token):
    if not token_matches(token, GATEWAY_TOKEN):
        raise HTTPException(401, "invalid gateway token")


def require_admin(token):
    if not token_matches(token, ADMIN_TOKEN):
        raise HTTPException(401, "invalid admin token")


def read_stored_settings():
    with closing(connect()) as conn:
        rows = conn.execute("select key, value from settings").fetchall()
    return {key: json.loads(value) for key, value in rows}


def runtime_settings():
    return {**DEFAULTS, **read_stored_settings()}


def write_settings(values):
    now = time.time()
    with closing(connect()) as conn:
        conn.executemany(
            "insert into settings(key, value, updated) values (?, ?, ?) on conflict(key) do update set value=excluded.value, updated=excluded.updated",
            [(key, json.dumps(value, ensure_ascii=False), now) for key, value in values.items()],
        )
        conn.commit()


def fernet():
    if not ENCRYPTION_KEY:
        return None
    try:
        return Fernet(ENCRYPTION_KEY.encode("utf-8"))
    except ValueError as exc:
        raise RuntimeError("SETTINGS_ENCRYPTION_KEY is invalid") from exc


def _decrypt(stored, what):
    cipher = fernet()
    if not cipher:
        raise RuntimeError(f"SETTINGS_ENCRYPTION_KEY is required to read the saved {what}")
    try:
        return cipher.decrypt(stored.encode("utf-8")).decode("utf-8")
    except InvalidToken as exc:
        raise RuntimeError(f"Unable to decrypt saved {what}") from exc


def encrypted_api_key():
    stored = read_stored_settings().get("api_key_encrypted")
    if stored:
        return _decrypt(stored, "API key")
    return os.getenv("LLM_API_KEY", "")


def encrypted_web_search_key():
    stored = read_stored_settings().get("web_search_key_encrypted")
    if stored:
        return _decrypt(stored, "web search key")
    # Sem chave própria: se o provedor de chat for o Ollama, a mesma conta
    # também vale para a busca. Para outros provedores, a busca fica desligada
    # até uma chave da Ollama Cloud ser configurada separadamente.
    if runtime_settings().get("llm_provider", "ollama") == "ollama":
        return encrypted_api_key()
    return os.getenv("WEB_SEARCH_KEY", "")


def published_date(item):
    """Data de publicação em dd/mm/aaaa, ou "" quando a fonte não informa
    (a API do Ollama nunca informa; o 9router informa em "published_at")."""
    match = re.match(r"(\d{4})-(\d{2})-(\d{2})", item.get("published_at") or "")
    return f"{match.group(3)}/{match.group(2)}/{match.group(1)}" if match else ""


def format_search_results(results, max_chars=4200, max_items=4):
    chunks = []
    for item in (results or [])[:max_items]:
        title = (item.get("title") or "").strip()
        url = (item.get("url") or "").strip()
        # Ollama devolve o texto em "content"; o 9router (Brave e outros) devolve
        # "content": null e o texto em "snippet", às vezes com tags <strong>.
        content = re.sub(r"<[^>]+>", "", item.get("content") or item.get("snippet") or "").strip()[:800]
        if content:
            # Sem a data, o modelo apresentava um placar de outubro como o do
            # "último jogo" (caso real: 3 a 1 no Grêmio em vez do 1 a 1 recente).
            date = published_date(item)
            published = f" Publicado em {date}." if date else ""
            chunks.append(f"Fonte: {title}.{published} {content} URL: {url}")
    return "\n".join(chunks)[:max_chars]


def search_instructions(now, timezone, context):
    """`now` é o datetime de referência: "amanhã"/"hoje" são calculados aqui em
    Python e entregues prontos ao modelo. Pedir pro gpt-oss calcular a data por
    conta própria (mesmo com "think": "low") produzia datas erradas de forma
    consistente em teste real — ex.: "amanhã" virava um dia antes de "hoje".
    """
    if not context:
        return "A busca não retornou nenhum resultado confiável. Diga claramente que não há confirmação atual, sem inventar."
    today = now.strftime("%d/%m/%Y")
    tomorrow = (now + timedelta(days=1)).strftime("%d/%m/%Y")
    return (f"Data e hora de referência: {now.strftime('%d/%m/%Y %H:%M')}, fuso {timezone}. Hoje é {today}. "
            f"Se a pergunta mencionar \"amanhã\", a data é {tomorrow} — use esse valor exato, não calcule por conta própria. "
            "Use somente fatos escritos nas fontes abaixo e não acrescente detalhes que não estejam nelas, "
            "nem mesmo para completar uma frase. Não transforme evento futuro em acontecimento passado. "
            "Quando a fonte trouxer a data de publicação, use-a: não apresente como atual ou como o mais recente "
            "um placar, resultado ou fato de uma fonte antiga. Se só houver fontes antigas para algo que muda, "
            "diga que não encontrou a informação mais recente. "
            "Em tabelas de resultados, \"Vitória\", \"Empate\" e \"Derrota\" (ou V, E, D) indicam o tipo de resultado, "
            "não o adversário; só cite o adversário se o nome dele aparecer junto do placar em alguma fonte. "
            "Para notícias, dê no máximo três, do Brasil de preferência, com uma única frase curta para cada, "
            "em fala corrida e sem numerar. Não repita a data nem cite o veículo em cada notícia; se precisar situar, "
            "diga uma vez no começo, por exemplo: \"As principais de hoje são...\". "
            "Não cite URLs nem diga que recebeu fontes. Se as fontes não confirmarem a resposta, diga isso claramente.\n\n"
            f"{context}")


def reference_time_now():
    return datetime.now(ZoneInfo(TIMEZONE))


async def run_web_search(settings, query):
    search_url = settings.get("web_search_url") or ""
    search_key = encrypted_web_search_key()
    query = search_query(query)
    if not search_url or not search_key or not query:
        return []
    news = is_news_query(query)
    if news and settings.get("web_search_country", "").upper() == "BR" and "brasil" not in query.lower():
        query = f"{query} Brasil"
    body = {"query": query, "max_results": 4}
    for setting, field in (("web_search_model", "model"), ("web_search_country", "country"), ("web_search_language", "language")):
        if settings.get(setting):
            body[field] = settings[setting]
    # "search_type" é campo do 9router; só faz sentido quando há um provedor
    # escolhido ("model"), porque a API do Ollama não conhece esse campo.
    has_search_type = bool(settings.get("web_search_model"))
    if news and has_search_type:
        body["search_type"] = "news"
    if not news and has_search_type and is_result_query(query):
        # Placar: nem a busca comum nem a de notícias acha sempre. Roda as duas
        # em paralelo (a latência é a da mais lenta, não a soma) e intercala.
        logger.info("web search query=%s mode=web+news", query)
        web, news_results = await asyncio.gather(
            _post_search(search_url, search_key, body, settings),
            _post_search(search_url, search_key, {**body, "search_type": "news"}, settings),
        )
        return await add_page_scores(_merge_results(news_results, web), query)
    logger.info("web search query=%s news=%s", query, news)
    return await _post_search(search_url, search_key, body, settings)


async def _post_search(search_url, search_key, body, settings):
    try:
        async with httpx.AsyncClient(timeout=settings["timeout_seconds"]) as client:
            response = await client.post(search_url, headers={"Authorization": f"Bearer {search_key}"}, json=body)
        response.raise_for_status()
        return response.json().get("results", []) or []
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("web search failed query=%s error=%s", body.get("query"), exc)
        return []


# Leitura das páginas para perguntas de placar. O trecho que o buscador devolve
# costuma ser só a descrição da página ("acesse para resultados ao vivo..."),
# sem o placar, que está no corpo. Medido no Railway: 4 páginas em paralelo
# levam ~1 s; o limite abaixo corta as lentas sem estourar os 8 s da Alexa.
PAGE_TIMEOUT_SECONDS = 1.2
PAGE_MAX_BYTES = 600_000
PAGE_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; AlexaAssistant/1.0)", "Accept-Language": "pt-BR,pt;q=0.9"}
# Não casa campanhas como "24-8-4" (vitórias-empates-derrotas) nem datas "21-11-2026".
SCORE_PATTERN = re.compile(r"(?<![\d-])\b\d{1,2}\s*[-x×]\s*\d{1,2}\b(?!\s*-\s*\d)")
RESULT_STOPWORDS = {"resultado", "ultimo", "ultima", "jogo", "jogos", "placar", "quanto", "partida",
                    "ontem", "hoje", "ganhou", "venceu", "perdeu", "empatou", "ficou", "contra"}


def page_text(html):
    html = re.sub(r"(?is)<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", html)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def score_excerpts(text, keywords, max_excerpts=2, width=150):
    """Trechos ao redor de placares ("1 - 1", "3x1") que citam alguma palavra
    da pergunta (ex.: o nome do time). Páginas de "últimos jogos" listam do mais
    recente para o mais antigo, então os primeiros trechos são os que importam."""
    excerpts, last_end = [], -1
    for match in SCORE_PATTERN.finditer(text):
        start, end = max(0, match.start() - width), min(len(text), match.end() + width)
        if start < last_end:
            continue
        window = text[start:end]
        if any(keyword in normalize(window) for keyword in keywords):
            excerpts.append(window.strip())
            last_end = end
            if len(excerpts) >= max_excerpts:
                break
    return " … ".join(excerpts)


async def _fetch_page_text(client, url):
    try:
        response = await client.get(url, headers=PAGE_HEADERS, follow_redirects=True)
        if response.status_code != 200 or "html" not in response.headers.get("content-type", "html"):
            return ""
        return page_text(response.text[:PAGE_MAX_BYTES])
    except (httpx.HTTPError, ValueError, UnicodeDecodeError):
        return ""


async def add_page_scores(results, query):
    keywords = [w for w in normalize(query).split() if len(w) >= 4 and w not in RESULT_STOPWORDS]
    urls = [item.get("url") for item in results]
    if not keywords or not any(urls):
        return results
    started = time.perf_counter()
    async with httpx.AsyncClient(timeout=PAGE_TIMEOUT_SECONDS) as client:
        texts = await asyncio.gather(*(_fetch_page_text(client, url) if url else asyncio.sleep(0, "") for url in urls))
    enriched = []
    for item, text in zip(results, texts):
        excerpt = score_excerpts(text, keywords) if text else ""
        if excerpt:
            snippet = item.get("content") or item.get("snippet") or ""
            item = {**item, "content": f"Na página: {excerpt}. {snippet}"}
        enriched.append(item)
    logger.info("page scores pages=%d with_score=%d ms=%d", len(urls),
                sum(1 for item, old in zip(enriched, results) if item is not old),
                int((time.perf_counter() - started) * 1000))
    return enriched


def _merge_results(first, second, limit=4):
    """Intercala duas listas de resultados sem repetir URL, até `limit` itens."""
    merged, seen = [], set()
    for pair in zip_longest(first, second):
        for item in pair:
            url = (item or {}).get("url")
            if item and url not in seen:
                seen.add(url)
                merged.append(item)
    return merged[:limit]


# A Lambda desiste do gateway em request_timeout_seconds (4 s no config.json).
# Novas tentativas por limite de uso só acontecem se ainda couberem nesse tempo.
REQUEST_BUDGET_SECONDS = float(os.getenv("REQUEST_BUDGET_SECONDS", "3.6"))
# Só mensagens desta janela vão como histórico para o modelo. Sem limite, uma
# resposta errada de dias atrás (ex.: "Zumbi dos Palmares é ficção") continuava
# no contexto e era repetida, e assuntos velhos misturavam com perguntas novas.
# As mensagens continuam guardadas no banco; só não são enviadas ao modelo.
HISTORY_WINDOW_SECONDS = float(os.getenv("HISTORY_WINDOW_MINUTES", "30")) * 60
MAX_RATE_LIMIT_WAIT_SECONDS = 1.0


def rate_limit_wait(response):
    """Segundos que o provedor pediu para esperar após um 429, ou None.

    Groq diz no corpo ("Please try again in 615ms" / "in 1.2s"); outros usam o
    cabeçalho Retry-After em segundos."""
    match = re.search(r"try again in ([\d.]+)\s*(ms|s)\b", response.text or "")
    if match:
        value = float(match.group(1))
        return value / 1000 if match.group(2) == "ms" else value
    try:
        return float(response.headers.get("retry-after", ""))
    except ValueError:
        return None


def time_left(settings):
    return settings.get("_deadline", float("inf")) - time.monotonic()


async def _post_llm(provider, settings, api_key, body):
    """Uma chamada ao provedor. Devolve a resposta ou levanta HTTPException;
    um 429 volta como resposta para quem chamou decidir o que fazer."""
    timeout = max(0.5, min(settings["timeout_seconds"], time_left(settings)))
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(settings["llm_url"], headers=provider.headers(api_key), json=body)
        if response.status_code == 429:
            return response
        response.raise_for_status()
        return response
    except httpx.TimeoutException as exc:
        logger.warning("llm request timed out: url=%s timeout=%s", settings["llm_url"], timeout)
        raise HTTPException(504, "LLM request timed out") from exc
    except httpx.HTTPStatusError as exc:
        # Sem isso, o log só mostrava "502 Bad Gateway" na linha de acesso do
        # uvicorn — nenhuma pista do que o provedor respondeu de verdade.
        logger.warning("llm request failed: status=%s body=%s", exc.response.status_code, exc.response.text[:500])
        raise HTTPException(502, "LLM request failed") from exc
    except httpx.HTTPError as exc:
        logger.warning("llm request failed: %s", exc)
        raise HTTPException(502, "LLM request failed") from exc


async def call_provider(provider, settings, api_key, system_prompt, messages, tools):
    model = settings["llm_model"]
    body = provider.build_body(model, system_prompt, messages, tools, settings["max_tokens"], settings["temperature"])
    response = await _post_llm(provider, settings, api_key, body)
    if response.status_code == 429:
        # Limite de uso por minuto. 1) Se o provedor pede menos de 1 s e isso
        # cabe no tempo da Lambda, espera e tenta de novo o mesmo modelo.
        # 2) Senão (ou se de novo 429), tenta o modelo reserva, que tem limite
        # próprio. 3) Sem saída: 429 para a Lambda falar "limite de uso".
        wait = rate_limit_wait(response)
        logger.warning("llm rate limited: model=%s wait=%s body=%s", model, wait, response.text[:300])
        if wait is not None and wait <= MAX_RATE_LIMIT_WAIT_SECONDS and time_left(settings) > wait + 1.5:
            await asyncio.sleep(wait)
            response = await _post_llm(provider, settings, api_key, body)
        fallback = settings.get("llm_fallback_model") or ""
        if response.status_code == 429 and fallback and fallback != model and time_left(settings) > 1.0:
            logger.warning("llm rate limited again: falling back to model=%s", fallback)
            body = provider.build_body(fallback, system_prompt, messages, tools, settings["max_tokens"], settings["temperature"])
            response = await _post_llm(provider, settings, api_key, body)
        if response.status_code == 429:
            raise HTTPException(429, "LLM rate limited")
    try:
        parsed_body = response.json()
        turn = provider.parse(parsed_body)
    except ValueError as exc:
        logger.warning("invalid llm response body: %s", exc)
        raise HTTPException(502, "invalid LLM response body") from exc
    if not turn.text and not turn.tool_calls:
        # Diagnóstico temporário: texto vazio sem tool_calls é inesperado e o
        # corpo cru ajuda a distinguir corte por token de outra causa (ex.:
        # done_reason, canal de raciocínio separado do content).
        logger.warning("empty parsed response body=%s", json.dumps(parsed_body, ensure_ascii=False)[:800])
    return turn


async def chat_via_policy(provider, settings, api_key, system_prompt, messages, query, recent_questions=()):
    """Sem tool calling: a mesma política de regex da Lambda decide se busca,
    considerando as perguntas recentes para acompanhamentos ("quando foi esse jogo")."""
    should_search, search_text = plan_search(query, list(recent_questions))
    if should_search:
        if search_text != query:
            logger.info("follow-up search: question=%s search=%s", query, search_text)
        context = format_search_results(await run_web_search(settings, search_text))
        if not context:
            # Falha segura: não deixa o modelo responder com conhecimento velho
            # quando a pergunta claramente depende de dado atual.
            raise HTTPException(503, "search_unavailable")
        instructions = search_instructions(reference_time_now(), TIMEZONE, context)
        messages = messages[:-1] + [{"role": "user", "content": f"{instructions}\n\nPergunta: {query}"}]
    turn = await call_provider(provider, settings, api_key, system_prompt, messages, tools=False)
    if not turn.text:
        raise HTTPException(502, "empty model response")
    return turn.text


async def chat_via_tools(provider, settings, api_key, system_prompt, messages):
    """O próprio modelo decide se busca, em no máximo duas chamadas.

    Sem corte duro: se a busca falhar ou vier vazia, o modelo recebe essa
    informação como resultado da ferramenta e é instruído a admitir isso,
    em vez de travar a resposta.
    """
    turn = await call_provider(provider, settings, api_key, system_prompt, messages, tools=True)
    if not turn.tool_calls:
        if not turn.text:
            raise HTTPException(502, "empty model response")
        return turn.text
    call = turn.tool_calls[0]
    query = (call.arguments or {}).get("query") or ""
    context = format_search_results(await run_web_search(settings, query))
    result_text = search_instructions(reference_time_now(), TIMEZONE, context)
    conversation = messages + provider.tool_result_messages(turn, call, result_text)
    final_turn = await call_provider(provider, settings, api_key, system_prompt, conversation, tools=False)
    if not final_turn.text:
        raise HTTPException(502, "empty model response")
    return final_turn.text


@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(ADMIN_HTML.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    settings = runtime_settings()
    return {"ok": True, "service": "alexa-ollama-v2", "version": "2.2.0", "provider": settings["llm_provider"], "model": settings["llm_model"]}


@app.get("/admin/settings")
def get_settings(x_admin_token: str | None = Header(default=None)):
    require_admin(x_admin_token)
    # Nunca devolver os blobs criptografados: não são a chave em texto puro,
    # mas não têm por que sair da API — se SETTINGS_ENCRYPTION_KEY vazar um dia,
    # essas respostas já capturadas (proxy, logs) não podem virar chaves.
    settings = {k: v for k, v in runtime_settings().items() if not k.endswith("_encrypted")}
    return {
        **settings,
        "api_key_configured": bool(encrypted_api_key()),
        "api_key_editable": bool(ENCRYPTION_KEY),
        "web_search_key_configured": bool(encrypted_web_search_key()),
        "web_search_key_editable": bool(ENCRYPTION_KEY),
    }


@app.put("/admin/settings")
def update_settings(payload: SettingsUpdate, x_admin_token: str | None = Header(default=None)):
    require_admin(x_admin_token)
    get_provider(payload.llm_provider)  # valida antes de salvar
    values = payload.model_dump(exclude={"api_key", "web_search_key"})
    if payload.api_key:
        cipher = fernet()
        if not cipher:
            raise HTTPException(400, "Configure SETTINGS_ENCRYPTION_KEY before changing the API key")
        values["api_key_encrypted"] = cipher.encrypt(payload.api_key.encode("utf-8")).decode("utf-8")
    if payload.web_search_key:
        cipher = fernet()
        if not cipher:
            raise HTTPException(400, "Configure SETTINGS_ENCRYPTION_KEY before changing the web search key")
        values["web_search_key_encrypted"] = cipher.encrypt(payload.web_search_key.encode("utf-8")).decode("utf-8")
    write_settings(values)
    return {"ok": True, "message": "Configurações salvas. As próximas respostas já usarão os novos valores."}


@app.post("/v1/chat")
async def chat(payload: ChatRequest, x_gateway_token: str | None = Header(default=None)):
    require_gateway(x_gateway_token)
    settings = {**runtime_settings(), "_deadline": time.monotonic() + REQUEST_BUDGET_SECONDS}
    provider = get_provider(settings["llm_provider"])
    api_key = encrypted_api_key()
    if not api_key:
        raise HTTPException(503, "LLM API key is not configured")

    with closing(connect()) as conn:
        rows = conn.execute(
            "select role, content, created from messages where conversation_id=? and created >= ? "
            "order by created desc limit ?",
            (payload.conversation_id, time.time() - HISTORY_WINDOW_SECONDS, settings["max_messages"]),
        ).fetchall()
    history = [{"role": role, "content": content} for role, content, _ in reversed(rows)]
    messages = history + [{"role": "user", "content": payload.message}]
    # Perguntas recentes do usuário, para entender acompanhamentos como "quando
    # foi esse jogo". Só dos últimos 10 minutos: a memória dura dias, e uma
    # pergunta de ontem não deve virar o assunto de hoje.
    recent_cutoff = time.time() - 600
    recent_questions = [content for role, content, created in reversed(rows) if role == "user" and created >= recent_cutoff]

    system_prompt = settings["system_prompt"]
    if payload.voice_rules:
        system_prompt = f"{system_prompt} {payload.voice_rules}"

    started = time.perf_counter()
    if settings["tool_calling_enabled"]:
        answer = await chat_via_tools(provider, settings, api_key, system_prompt, messages)
    else:
        answer = await chat_via_policy(provider, settings, api_key, system_prompt, messages, payload.message, recent_questions)

    with closing(connect()) as conn:
        now = time.time()
        conn.executemany("insert into messages values (?, ?, ?, ?)", [(payload.conversation_id, "user", payload.message, now), (payload.conversation_id, "assistant", answer, now + 0.001)])
        conn.commit()
    return {"message": answer, "latency_ms": round((time.perf_counter() - started) * 1000), "model": settings["llm_model"]}
