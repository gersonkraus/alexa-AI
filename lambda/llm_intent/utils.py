# -*- coding: utf-8 -*-
import html
import json
import os
import random
import re
from datetime import timedelta


def load_config():
    defaults = {
        "llm_provider": os.environ.get("LLM_PROVIDER", "ollama"),
        "llm_url": os.environ.get("OLLAMA_URL", "https://ollama.com/api/chat"),
        "llm_key": os.environ.get("OLLAMA_API_KEY", ""),
        "llm_model": os.environ.get("OLLAMA_MODEL", "gpt-oss:20b"),
        "web_search_url": "https://ollama.com/api/web_search",
        "web_search_key": "",
        "tool_calling_enabled": False,
    }
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.json")
    if not os.path.exists(path):
        path = os.path.join(os.getcwd(), "config.json")
    if not os.path.exists(path):
        return defaults
    with open(path, "r", encoding="utf-8") as handle:
        return {**defaults, **json.load(handle)}


LIST_MARKER = re.compile(r"(^|[.!?:;]\s+|\n\s*)\d{1,2}[.)]\s+")


def safe_speech(text, max_chars=750):
    text = re.sub(r"```.*?```", "", text or "", flags=re.S)
    # Marcadores de lista ("1. ", "2) ") soam como ditado na Alexa. Só remove
    # número no início da fala ou logo após fim de frase, para não tocar em
    # valores como "5,74", "1 a 1" ou "26/11/2026.".
    text = LIST_MARKER.sub(r"\1", text)
    text = re.sub(r"[\*_#`\[\]{}<>]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return html.escape(text[:max_chars], quote=False)


def format_search_results(results, max_chars=4200):
    chunks = []
    for item in (results or [])[:4]:
        title = (item.get("title") or "").strip()
        url = (item.get("url") or "").strip()
        content = (item.get("content") or "").strip()[:800]
        if content:
            chunks.append(f"Fonte: {title}. {content} URL: {url}")
    return "\n".join(chunks)[:max_chars]


def search_instructions(now, timezone, context):
    """Texto que acompanha o contexto de busca (ou a ausência dele) para o modelo.

    `now` é o datetime de referência (não uma string pronta): "amanhã" e "hoje"
    são calculados aqui em Python e entregues prontos ao modelo, porque pedir
    para o gpt-oss calcular a data por conta própria (mesmo com poucas linhas
    de raciocínio) produzia datas erradas — ex.: dizia que "amanhã" era um dia
    antes de "hoje" — de forma consistente em teste real.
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


class CannedResponse:
    DATA = {
        "launch": ["Pode falar.", "Estou ouvindo.", "Pronto. Qual é a sua pergunta?"],
        "reprompt": ["Quer saber mais alguma coisa?", "Pode continuar.", "O que mais você gostaria de saber?"],
        "help": [
            "Você pode me perguntar sobre notícias, pessoas, tecnologia ou qualquer outro assunto. "
            "Por exemplo: me fale sobre a Segunda Guerra Mundial, ou o que é buraco negro."
        ],
        "fallback": [
            "Não entendi. Tente começar com 'me fale sobre', 'o que é' ou 'quem foi', seguido do assunto.",
            "Não captei. Pode tentar de novo começando com 'me fale sobre' ou 'quem foi'?",
        ],
        "goodbye": ["Até mais!", "Tudo bem. Até a próxima!"],
        "error": ["Não consegui consultar o serviço agora. Tente novamente em alguns segundos."],
        "search_error": ["Não consegui verificar informações atualizadas agora. Tente novamente daqui a pouco."],
        "thinking": ["Só um momento, deixa eu verificar.", "Peraí, vou conferir isso.", "Um instante, estou checando."],
        "no_ack": ["Tudo bem.", "Ok, sem problemas.", "Entendido."],
        "nothing_to_repeat": ["Ainda não falei nada para repetir. Pode fazer sua pergunta."],
    }

    def get(self, key):
        return random.choice(self.DATA[key])
