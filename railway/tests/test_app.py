import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

# As constantes de app.py (tokens, DB_PATH, chave de criptografia) são lidas do
# ambiente na importação do módulo — precisam existir antes do import.
os.environ.setdefault("GATEWAY_TOKEN", "test-gateway-token")
os.environ.setdefault("ADMIN_TOKEN", "test-admin-token")
os.environ.setdefault("DB_PATH", os.path.join(tempfile.mkdtemp(), "test.sqlite3"))

sys.path.insert(0, str(Path(__file__).parents[1]))
import app as gateway_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

gateway_app.init_db()  # TestClient sem "with" não dispara o evento de startup
client = TestClient(gateway_app.app)
ADMIN_HEADERS = {"X-Admin-Token": "test-admin-token"}
GATEWAY_HEADERS = {"X-Gateway-Token": "test-gateway-token"}


def setup_function(_):
    # Isola cada teste: limpa configurações salvas e histórico de conversa.
    with gateway_app.closing(gateway_app.connect()) as conn:
        conn.execute("delete from settings")
        conn.execute("delete from messages")
        conn.commit()


def test_health_reports_defaults():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["model"] == "gpt-oss:20b"
    assert resp.json()["provider"] == "ollama"


def test_admin_settings_requires_token():
    resp = client.get("/admin/settings")
    assert resp.status_code == 401


def test_admin_settings_rejects_unknown_provider():
    payload = {
        "llm_provider": "bedrock", "llm_url": "https://x", "llm_model": "m",
        "web_search_url": "", "tool_calling_enabled": False,
        "system_prompt": "responda de forma breve e natural para voz, sempre em portugues",
        "temperature": 0.2, "max_tokens": 120, "timeout_seconds": 3.5, "max_messages": 16,
    }
    resp = client.put("/admin/settings", json=payload, headers=ADMIN_HEADERS)
    assert resp.status_code == 422


def test_admin_settings_roundtrip_and_key_encryption():
    with patch.object(gateway_app, "ENCRYPTION_KEY", _fernet_key()):
        payload = {
            "llm_provider": "openai", "llm_url": "https://api.x.ai/v1/chat/completions", "llm_model": "grok-4.6",
            "api_key": "grok-secret", "web_search_url": "https://ollama.com/api/web_search",
            "web_search_key": "ollama-secret", "tool_calling_enabled": True,
            "system_prompt": "responda de forma breve e natural para voz, sempre em portugues",
            "temperature": 0.3, "max_tokens": 150, "timeout_seconds": 4.0, "max_messages": 10,
        }
        put_resp = client.put("/admin/settings", json=payload, headers=ADMIN_HEADERS)
        assert put_resp.status_code == 200, put_resp.text

        get_resp = client.get("/admin/settings", headers=ADMIN_HEADERS)
        body = get_resp.json()
        assert body["llm_provider"] == "openai"
        assert body["api_key_configured"] is True
        assert body["web_search_key_configured"] is True
        assert "api_key" not in body and "web_search_key" not in body  # nunca devolve em texto plano
        # Regressão: o blob cifrado não pode sair da API, mesmo cifrado.
        assert "api_key_encrypted" not in body
        assert "web_search_key_encrypted" not in body

        assert gateway_app.encrypted_api_key() == "grok-secret"
        assert gateway_app.encrypted_web_search_key() == "ollama-secret"


def _fernet_key():
    from cryptography.fernet import Fernet
    return Fernet.generate_key().decode()


def test_chat_requires_gateway_token():
    resp = client.post("/v1/chat", json={"conversation_id": "abc12345", "message": "oi"})
    assert resp.status_code == 401


def test_chat_without_api_key_returns_503():
    resp = client.post("/v1/chat", json={"conversation_id": "abc12345", "message": "oi"}, headers=GATEWAY_HEADERS)
    assert resp.status_code == 503


def test_chat_accepts_real_length_alexa_user_id_as_conversation_id():
    # Regressão: amzn1.ask.account.* passa de 250 caracteres. max_length=160
    # rejeitava com 422 toda requisição real vinda da Lambda (só um userId de
    # verdade, não um mock curto de teste, revelava isso).
    real_length_user_id = "amzn1.ask.account." + "A" * 235
    assert len(real_length_user_id) > 160
    with patch.object(gateway_app, "ENCRYPTION_KEY", ""), patch.dict(os.environ, {}, clear=False):
        resp = client.post("/v1/chat", json={"conversation_id": real_length_user_id, "message": "oi"}, headers=GATEWAY_HEADERS)
    assert resp.status_code != 422, resp.text


def _mock_response(json_body, status_code=200):
    mock = AsyncMock()
    mock.status_code = status_code
    mock.json = lambda: json_body
    mock.raise_for_status = lambda: None
    return mock


def test_chat_policy_path_answers_without_search_for_stable_question():
    with patch.object(gateway_app, "ENCRYPTION_KEY", ""), \
         patch.dict(os.environ, {"LLM_API_KEY": "ollama-key"}), \
         patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_mock_response(
             {"message": {"role": "assistant", "content": "Fotossíntese é o processo pelo qual plantas produzem energia."}}
         ))) as mock_post:
        resp = client.post("/v1/chat", json={
            "conversation_id": "abc12345", "message": "explique como funciona a fotossíntese", "voice_rules": "seja breve",
        }, headers=GATEWAY_HEADERS)
        assert resp.status_code == 200, resp.text
        assert "Fotossíntese" in resp.json()["message"]
        assert mock_post.call_count == 1  # só o chat, sem chamada de busca


def test_chat_policy_path_returns_503_when_search_required_and_unavailable():
    with patch.object(gateway_app, "ENCRYPTION_KEY", ""), \
         patch.dict(os.environ, {"LLM_API_KEY": "ollama-key"}), \
         patch("app.run_web_search", new=AsyncMock(return_value=[])):
        resp = client.post("/v1/chat", json={
            "conversation_id": "abc12345", "message": "quem é o presidente dos Estados Unidos", "voice_rules": "seja breve",
        }, headers=GATEWAY_HEADERS)
        assert resp.status_code == 503
        assert resp.json()["detail"] == "search_unavailable"


def test_chat_tool_calling_path_calls_search_then_final_answer():
    with patch.object(gateway_app, "ENCRYPTION_KEY", ""), \
         patch.dict(os.environ, {"LLM_API_KEY": "ollama-key"}):
        # liga tool calling só para este teste
        gateway_app.write_settings({"tool_calling_enabled": True})
        tool_call_body = {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "web_search", "arguments": {"query": "presidente atual dos eua"}}}
        ]}}
        final_body = {"message": {"role": "assistant", "content": "O presidente atual é fulano."}}
        responses = iter([_mock_response(tool_call_body), _mock_response(final_body)])
        with patch("httpx.AsyncClient.post", new=AsyncMock(side_effect=lambda *a, **k: next(responses))), \
             patch("app.run_web_search", new=AsyncMock(return_value=[{"title": "Fonte", "url": "http://x", "content": "Info de teste"}])):
            resp = client.post("/v1/chat", json={
                "conversation_id": "abc12345", "message": "quem é o presidente dos Estados Unidos", "voice_rules": "seja breve",
            }, headers=GATEWAY_HEADERS)
            assert resp.status_code == 200, resp.text
            assert "fulano" in resp.json()["message"].lower()


def test_chat_persists_history_across_calls():
    with patch.object(gateway_app, "ENCRYPTION_KEY", ""), \
         patch.dict(os.environ, {"LLM_API_KEY": "ollama-key"}):
        captured_bodies = []

        async def fake_post(self, url, headers=None, json=None):
            captured_bodies.append(json)
            return _mock_response({"message": {"role": "assistant", "content": f"resposta {len(captured_bodies)}"}})

        with patch("httpx.AsyncClient.post", new=fake_post):
            client.post("/v1/chat", json={"conversation_id": "conv-hist-1", "message": "oi, tudo bem"}, headers=GATEWAY_HEADERS)
            client.post("/v1/chat", json={"conversation_id": "conv-hist-1", "message": "e você"}, headers=GATEWAY_HEADERS)
        # a segunda chamada deve incluir a primeira troca no histórico enviado ao modelo
        second_call_messages = captured_bodies[1]["messages"]
        contents = [m["content"] for m in second_call_messages]
        assert "oi, tudo bem" in contents
        assert "resposta 1" in contents

def test_format_search_results_uses_snippet_when_content_is_null():
    # Formato do 9router (Brave): "content" nulo, texto em "snippet" com tags HTML.
    results = [{"title": "Dólar hoje", "url": "http://x", "content": None, "snippet": "Cotação a <strong>5,74</strong> reais"}]
    assert gateway_app.format_search_results(results) == "Fonte: Dólar hoje. Cotação a 5,74 reais URL: http://x"

def test_web_search_sends_model_only_when_configured():
    calls = []

    class FakeResponse:
        def raise_for_status(self): pass
        def json(self): return {"results": []}

    class FakeClient:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def post(self, url, headers=None, json=None):
            calls.append(json)
            return FakeResponse()

    import asyncio
    settings = {**gateway_app.DEFAULTS, "web_search_url": "http://search", "timeout_seconds": 1}
    with patch("app.encrypted_web_search_key", return_value="k"), patch("app.httpx.AsyncClient", FakeClient):
        asyncio.run(gateway_app.run_web_search({**settings, "web_search_model": ""}, "q"))
        asyncio.run(gateway_app.run_web_search({**settings, "web_search_model": "brave-search",
                                                "web_search_country": "BR", "web_search_language": "pt-br"}, "q"))
    assert calls[0] == {"query": "q", "max_results": 4}
    assert calls[1] == {"query": "q", "max_results": 4, "model": "brave-search", "country": "BR", "language": "pt-br"}

def _capture_search_bodies(settings, queries):
    calls = []

    class FakeResponse:
        def raise_for_status(self): pass
        def json(self): return {"results": []}

    class FakeClient:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def post(self, url, headers=None, json=None):
            calls.append(json)
            return FakeResponse()

    import asyncio
    with patch("app.encrypted_web_search_key", return_value="k"), patch("app.httpx.AsyncClient", FakeClient):
        for query in queries:
            asyncio.run(gateway_app.run_web_search(settings, query))
    return calls

def test_web_search_strips_search_command_and_uses_news_search():
    settings = {**gateway_app.DEFAULTS, "web_search_url": "http://search", "timeout_seconds": 1,
                "web_search_model": "brave-search", "web_search_country": "BR", "web_search_language": "pt-br"}
    calls = _capture_search_bodies(settings, ["pesquise sobre o preço do café", "pesquise as notícias de hoje",
                                              "pesquise notícias do Brasil"])
    assert calls[0]["query"] == "o preço do café" and "search_type" not in calls[0]
    assert calls[1]["query"] == "as notícias de hoje Brasil" and calls[1]["search_type"] == "news"
    assert calls[2]["query"] == "notícias do Brasil"

def test_format_search_results_includes_publication_date():
    results = [{"title": "ESPN", "url": "http://a", "snippet": "vitória por 3 a 1", "published_at": "2026-10-15T00:27:33"},
               {"title": "Placar", "url": "http://b", "snippet": "últimos jogos"}]
    text = gateway_app.format_search_results(results)
    assert "Fonte: ESPN. Publicado em 15/10/2026. vitória por 3 a 1 URL: http://a" in text
    assert "Fonte: Placar. últimos jogos URL: http://b" in text

def test_result_query_runs_web_and_news_search_and_merges_without_duplicates():
    settings = {**gateway_app.DEFAULTS, "web_search_url": "http://search", "timeout_seconds": 1,
                "web_search_model": "brave-search", "web_search_country": "BR", "web_search_language": "pt-br"}
    bodies = []

    async def fake_post(url, key, body, s):
        bodies.append(body)
        if body.get("search_type") == "news":
            return [{"url": "http://n1"}, {"url": "http://shared"}, {"url": "http://n3"}]
        return [{"url": "http://w1"}, {"url": "http://shared"}]

    import asyncio

    async def no_page_scores(results, query):
        return results

    with patch("app.encrypted_web_search_key", return_value="k"), patch("app._post_search", new=fake_post), \
         patch("app.add_page_scores", new=no_page_scores):
        results = asyncio.run(gateway_app.run_web_search(settings, "pesquise o resultado do último jogo do flamengo"))
    assert sorted(b.get("search_type", "web") for b in bodies) == ["news", "web"]
    assert all(b["query"] == "o resultado do último jogo do flamengo" for b in bodies)
    assert [r["url"] for r in results] == ["http://n1", "http://w1", "http://shared", "http://n3"]

def test_web_search_without_provider_model_never_sends_search_type():
    # API do Ollama: não conhece "search_type" nem precisa do "Brasil" extra.
    settings = {**gateway_app.DEFAULTS, "web_search_url": "http://search", "timeout_seconds": 1}
    calls = _capture_search_bodies(settings, ["pesquise as notícias de hoje"])
    assert calls[0] == {"query": "as notícias de hoje", "max_results": 4}

PLACAR_PAGE = (
    "<html><head><script>var x = '9 - 9 Flamengo';</script></head><body><h1>Últimos jogos do Flamengo</h1>"
    "<div>Campeonato Brasileiro <b>Palmeiras</b> <b>Flamengo</b> 1 - 1 SÁB, 21/11</div>"
    "<div>Campeonato Brasileiro Flamengo Athletico-PR 2 - 1 QUA, 18/11</div>"
    + "<p>texto sem placar</p>" * 40 +
    "<div>Campeonato Brasileiro Flamengo Grêmio 3 - 1 QUA, 04/11</div></body></html>"
)

def test_score_excerpts_finds_most_recent_score_and_ignores_scripts():
    text = gateway_app.page_text(PLACAR_PAGE)
    assert "9 - 9" not in text
    excerpt = gateway_app.score_excerpts(text, ["flamengo"])
    assert excerpt.index("Palmeiras Flamengo 1 - 1 SÁB, 21/11") >= 0
    assert "Grêmio 3 - 1" in excerpt  # segundo trecho, bem depois

def test_score_excerpts_ignores_win_draw_loss_records():
    assert gateway_app.score_excerpts("Flamengo 24-8-4 1° no Campeonato Brasileiro", ["flamengo"]) == ""

def test_score_excerpts_requires_a_keyword_near_the_score():
    assert gateway_app.score_excerpts("Corinthians 2 - 0 Santos", ["flamengo"]) == ""

def test_add_page_scores_puts_page_excerpt_before_the_snippet():
    results = [{"url": "http://placar", "title": "Últimos jogos", "snippet": "Resultado do último jogo"},
               {"url": "http://vazia", "title": "ESPN", "snippet": "Acesse a ESPN"}]

    async def fake_fetch(client, url):
        return gateway_app.page_text(PLACAR_PAGE) if url == "http://placar" else ""

    import asyncio
    with patch("app._fetch_page_text", new=fake_fetch):
        enriched = asyncio.run(gateway_app.add_page_scores(results, "o resultado do último jogo do flamengo"))
    assert enriched[0]["content"].startswith("Na página: ")
    assert "Palmeiras Flamengo 1 - 1" in enriched[0]["content"]
    assert enriched[0]["content"].endswith("Resultado do último jogo")
    assert enriched[1] is results[1]


class _HttpxResponse:
    """Resposta mínima com a interface de httpx.Response usada pelo gateway."""
    def __init__(self, status_code, json_body=None, text="", headers=None):
        self.status_code = status_code
        self._json = json_body
        self.text = text or (__import__("json").dumps(json_body) if json_body is not None else "")
        self.headers = headers or {}

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx
            raise httpx.HTTPStatusError("erro", request=None, response=self)

GROQ_429 = '{"error":{"message":"Rate limit reached for model `openai/gpt-oss-120b` ... Please try again in 615ms.","code":"rate_limit_exceeded"}}'
OK_ANSWER = {"choices": [{"message": {"role": "assistant", "content": "Resposta ok."}}]}

def _groq_settings(**extra):
    return {**gateway_app.DEFAULTS, "llm_provider": "openai", "llm_url": "http://llm", "llm_model": "openai/gpt-oss-120b",
            "timeout_seconds": 3.5, "_deadline": __import__("time").monotonic() + 3.6, **extra}

def _run_call_provider(settings, responses):
    import asyncio
    models = []

    async def fake_post(self, url, headers=None, json=None):
        models.append(json["model"])
        return next(responses)

    with patch("httpx.AsyncClient.post", new=fake_post), patch("app.asyncio.sleep", new=AsyncMock()) as sleep:
        provider = gateway_app.get_provider("openai")
        try:
            turn = asyncio.run(gateway_app.call_provider(provider, settings, "k", "sistema", [{"role": "user", "content": "oi"}], False))
            return turn, models, sleep, None
        except gateway_app.HTTPException as exc:
            return None, models, sleep, exc

def test_rate_limit_wait_reads_groq_body_and_retry_after_header():
    assert gateway_app.rate_limit_wait(_HttpxResponse(429, text="Please try again in 615ms.")) == 0.615
    assert gateway_app.rate_limit_wait(_HttpxResponse(429, text="Please try again in 1.5s.")) == 1.5
    assert gateway_app.rate_limit_wait(_HttpxResponse(429, text="", headers={"retry-after": "2"})) == 2.0
    assert gateway_app.rate_limit_wait(_HttpxResponse(429, text="slow down")) is None

def test_rate_limit_retries_same_model_after_short_wait():
    responses = iter([_HttpxResponse(429, text=GROQ_429), _HttpxResponse(200, OK_ANSWER)])
    turn, models, sleep, error = _run_call_provider(_groq_settings(), responses)
    assert error is None and turn.text == "Resposta ok."
    assert models == ["openai/gpt-oss-120b", "openai/gpt-oss-120b"]
    sleep.assert_awaited_once_with(0.615)

def test_rate_limit_falls_back_to_reserve_model_when_retry_also_fails():
    responses = iter([_HttpxResponse(429, text=GROQ_429), _HttpxResponse(429, text=GROQ_429), _HttpxResponse(200, OK_ANSWER)])
    turn, models, _, error = _run_call_provider(_groq_settings(llm_fallback_model="openai/gpt-oss-20b"), responses)
    assert error is None and turn.text == "Resposta ok."
    assert models == ["openai/gpt-oss-120b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"]

def test_rate_limit_skips_wait_when_provider_asks_too_long_and_goes_to_reserve():
    long_wait = GROQ_429.replace("615ms", "12s")
    responses = iter([_HttpxResponse(429, text=long_wait), _HttpxResponse(200, OK_ANSWER)])
    turn, models, sleep, error = _run_call_provider(_groq_settings(llm_fallback_model="openai/gpt-oss-20b"), responses)
    assert error is None
    assert models == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    sleep.assert_not_awaited()

def test_rate_limit_without_reserve_becomes_429_not_502():
    responses = iter([_HttpxResponse(429, text=GROQ_429), _HttpxResponse(429, text=GROQ_429)])
    _, _, _, error = _run_call_provider(_groq_settings(), responses)
    assert error is not None and error.status_code == 429

def test_rate_limit_does_not_wait_when_lambda_budget_is_almost_over():
    responses = iter([_HttpxResponse(429, text=GROQ_429)])
    settings = _groq_settings(_deadline=__import__("time").monotonic() + 1.0)
    _, models, sleep, error = _run_call_provider(settings, responses)
    assert error.status_code == 429 and models == ["openai/gpt-oss-120b"]
    sleep.assert_not_awaited()

def test_follow_up_question_searches_with_previous_subject():
    searched = []

    async def fake_search(settings, query):
        searched.append(query)
        return [{"title": "Placar", "url": "http://p", "content": "Palmeiras 1 - 1 Flamengo, 21/11"}]

    with patch.object(gateway_app, "ENCRYPTION_KEY", ""), \
         patch.dict(os.environ, {"LLM_API_KEY": "ollama-key"}), \
         patch("app.run_web_search", new=fake_search), \
         patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_mock_response(
             {"message": {"role": "assistant", "content": "Foi em 21 de novembro."}}))):
        for message in ("qual foi o resultado do último jogo do flamengo", "quando foi esse jogo"):
            resp = client.post("/v1/chat", json={"conversation_id": "conv-follow-1", "message": message}, headers=GATEWAY_HEADERS)
            assert resp.status_code == 200, resp.text
    assert searched == ["qual foi o resultado do último jogo do flamengo"] * 2

def test_chat_history_ignores_messages_older_than_window():
    import time as _time
    with closing_conn() as conn:
        old = _time.time() - gateway_app.HISTORY_WINDOW_SECONDS - 60
        conn.executemany("insert into messages values (?, ?, ?, ?)", [
            ("conv-window-1", "user", "pergunta antiga", old), ("conv-window-1", "assistant", "resposta antiga errada", old + 0.001)])
        conn.commit()
    captured = []

    async def fake_post(self, url, headers=None, json=None):
        captured.append(json)
        return _mock_response({"message": {"role": "assistant", "content": "resposta nova"}})

    with patch.object(gateway_app, "ENCRYPTION_KEY", ""), patch.dict(os.environ, {"LLM_API_KEY": "ollama-key"}), \
         patch("httpx.AsyncClient.post", new=fake_post):
        client.post("/v1/chat", json={"conversation_id": "conv-window-1", "message": "me fale sobre a lua"}, headers=GATEWAY_HEADERS)
    contents = [m["content"] for m in captured[0]["messages"]]
    assert "resposta antiga errada" not in contents and "pergunta antiga" not in contents

def closing_conn():
    return gateway_app.closing(gateway_app.connect())
