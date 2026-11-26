# -*- coding: utf-8 -*-
"""Detecção conservadora de perguntas que podem exigir dados atuais.

Cópia vendorizada de lambda/llm_intent/policy.py — Lambda e gateway são
deploys independentes (zip vs. imagem Docker), sem pacote compartilhado entre
os dois. Mantenha as duas cópias idênticas ao alterar uma delas.
"""

import re
import unicodedata
from datetime import datetime


CURRENT_MARKERS = (
    "hoje", "agora", "atual", "atualmente", "recente", "recentes", "últim",
    "notícia", "notícias", "novidade", "novidades", "esta semana", "este mês",
    "este ano", "ontem", "amanhã", "ao vivo", "tempo", "previsão", "cotação",
    "preço", "valor", "dólar", "euro", "placar", "resultado", "eleição", "eleições",
    "versão mais nova", "versão atual", "lançamento", "aconteceu", "está acontecendo",
    "pesquise", "pesquisar", "procure", "buscar", "busque", "na internet", "online",
)

ROLE_PATTERNS = (
    r"\bquem (é|são|está|ocupa|governa)\b",
    r"\bqual (é|o|a) (atual|novo|nova|mais recente)?\s*(presidente|primeiro|ministro|governador|prefeito|ceo|diretor|papa|líder)\b",
    r"\bpresidente (dos|da|do)\b",
    r"\bceo (da|do|de)\b",
    r"\b(quem|qual) (ganhou|venceu|está liderando)\b",
)

TIME_SENSITIVE_PATTERNS = (
    r"\bquanto (está|custa|vale)\b",
    r"\bqual a cotação\b",
    r"\b(placar|resultado)\b",
    r"\b(agenda|horário|programação)\b",
    r"\bquando (é|será)\b",
    # "o jogo do Flamengo" quase sempre é o último ou o próximo — dado que muda.
    r"\bjogo (do|da|dos|das)\b",
)

ATEMPORAL_STARTS = (
    "o que é", "explique", "como funciona", "por que", "porque", "qual é a diferença",
    "quanto é", "calcule", "resuma", "traduza", "escreva", "crie", "conte uma piada",
    "quem foi", "quem era", "quando nasceu", "quando morreu",
)

BIOGRAPHICAL_PATTERNS = (
    r"\bquando( que)? (ele|ela|essa pessoa|esse homem|essa mulher) (nasceu|morreu|faleceu)\b",
    r"\bonde (ele|ela|essa pessoa) (nasceu|morreu|estudou|viveu)\b",
    r"\bqual (era|foi) (a|o)\b",
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in text if not unicodedata.combining(ch)).lower().strip()


def needs_web_search(query: str) -> bool:
    """Prefere buscar quando um erro factual seria pior que uma pequena latência."""
    q = normalize(query)
    if not q:
        return False
    if any(marker in q for marker in (normalize(x) for x in CURRENT_MARKERS)):
        return True
    patterns = tuple(normalize(pattern) for pattern in ROLE_PATTERNS + TIME_SENSITIVE_PATTERNS)
    if any(re.search(pattern, q) for pattern in patterns):
        return True
    if any(q.startswith(normalize(prefix)) for prefix in ATEMPORAL_STARTS):
        return False
    if any(re.search(normalize(pattern), q) for pattern in BIOGRAPHICAL_PATTERNS):
        return False
    return False


def has_current_claim(response: str) -> bool:
    """Detecta indícios de resposta atual para decidir se uma busca é necessária."""
    year = datetime.now().year
    return bool(re.search(r"\b20\d{2}\b", response or "")) or any(
        x in normalize(response) for x in ("atualmente", "hoje", "agora", "presidente atual")
    ) and year >= 2024


SEARCH_COMMAND = re.compile(
    r"^(faca uma pesquisa|pesquise|pesquisa|procure|busque)( na internet| na web)?( sobre| por)?\s+"
)
NEWS_WORDS = re.compile(r"\b(noticia|noticias|novidade|novidades|manchete|manchetes)\b")


def search_query(text: str) -> str:
    """Tira o comando ("pesquise sobre", "procure"...) da consulta enviada ao buscador.

    O comando só serve para a política decidir que é preciso buscar; mandado
    junto, ele polui a consulta. Compara sem acentos, mas devolve o texto
    original, com acentos, que o buscador entende melhor.
    """
    original = " ".join((text or "").split())
    match = SEARCH_COMMAND.match(normalize(original))
    # normalize() só remove acentos e muda caixa: o tamanho do texto é o mesmo,
    # então o corte feito na versão normalizada vale para a original.
    return original[match.end():].strip() if match else original


def is_news_query(text: str) -> bool:
    """Pedidos de notícias usam a busca de notícias, que traz matérias datadas
    em vez de páginas de capa com manchetes do mundo inteiro misturadas."""
    return bool(NEWS_WORDS.search(normalize(text)))


RESULT_WORDS = re.compile(
    r"\b(placar|resultado|quanto foi|quanto ficou|ganhou|venceu|empatou|perdeu|ultimo jogo|jogo de ontem|partida)\b"
)


def is_result_query(text: str) -> bool:
    """Placares e resultados: as páginas de tabela que a busca comum traz
    costumam ter só a descrição genérica no trecho, sem o placar; matérias
    do jogo (busca de notícias) têm o placar, mas nem sempre aparecem."""
    return bool(RESULT_WORDS.search(normalize(text)))


FOLLOW_UP_MARKERS = re.compile(
    r"\b(ele|ela|eles|elas|dele|dela|deles|delas|nele|nela|isso|disso|nisso|esse|essa|esses|essas|"
    r"desse|dessa|desses|dessas|nesse|nessa|aquele|aquela|daquele|daquela)\b"
)
# Palavras que não dizem o assunto da pergunta: interrogativos, verbos comuns,
# tempo e atributos ("data", "placar", "local"...). O que sobra é o assunto.
GENERIC_WORDS = frozenset("""
    qual quais quando onde quem como porque sobre pesquise pesquisa pesquisar procure busque
    buscar faca fala fale diga conte contar explique para pelo pela pelos pelas eram sera
    ainda mais muito mesmo mesma entao tambem voce pode poderia saber quero queria isso
    hoje agora ontem amanha atual ultimo ultima ultimos ultimas proximo proxima
    data hora horas horario placar resultado resultados local lugar estadio gols nome idade
    valor preco motivo causa jogo jogos partida partidas time times detalhe detalhes
    informacao informacoes internet aconteceu quanto quantos quantas terminou ficou
    venceu ganhou perdeu empatou jogou contra
""".split())


def subject_words(text: str) -> list:
    """Palavras que indicam o assunto (ex.: "flamengo", "dolar")."""
    return [w for w in re.findall(r"[a-z0-9]+", normalize(text))
            if len(w) >= 4 and w not in GENERIC_WORDS and not FOLLOW_UP_MARKERS.fullmatch(w)]


def plan_search(query: str, recent_questions: list) -> tuple:
    """Decide se busca e com qual texto, levando em conta a conversa.

    `recent_questions` são as perguntas anteriores do usuário, da mais antiga
    para a mais recente (só as dos últimos minutos). Uma pergunta de
    acompanhamento ("quando foi esse jogo", "ele jogou com quem") não diz o
    assunto: busca junto com a última pergunta que dizia, se uma das duas
    precisa de dado atual. Sem isso, a busca ia só com "qual foi a data do jogo"
    e não achava nada, ou nem buscava e o modelo inventava (caso real: um
    "Fla-Flu" inventado depois de "o último jogo terminou 1 a 1").
    """
    if not is_follow_up(query):
        return needs_web_search(query), query
    anchor = next((q for q in reversed(recent_questions) if not is_follow_up(q)), None)
    if anchor and (needs_web_search(anchor) or needs_web_search(query)):
        # Busca pelo assunto da pergunta anterior (as páginas sobre "o último jogo
        # do Flamengo" trazem também a data e o adversário) mais alguma palavra
        # de assunto nova da atual; a pergunta completa segue para o modelo.
        extra = [w for w in subject_words(query) if w not in subject_words(anchor)]
        return True, " ".join([search_query(anchor)] + extra)
    return needs_web_search(query), query


def is_follow_up(text: str) -> bool:
    """Pergunta que depende da anterior: usa pronome ("ele", "esse jogo") ou
    não diz assunto nenhum ("qual foi a data do jogo")."""
    q = normalize(search_query(text))
    return bool(q) and (bool(FOLLOW_UP_MARKERS.search(q)) or not subject_words(q))
