import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "lambda"))
from llm_intent.policy import needs_web_search


def test_current_leader_requires_search():
    assert needs_web_search("Quem é o presidente dos Estados Unidos?")


def test_explicit_current_question_requires_search():
    assert needs_web_search("Qual é a versão atual do Python?")


def test_stable_explanation_does_not_require_search():
    assert not needs_web_search("Explique como funciona a fotossíntese")


def test_biographical_follow_up_does_not_require_search():
    assert not needs_web_search("Quando que ele nasceu?")


def test_weather_and_news_require_search():
    assert needs_web_search("Qual a previsão do tempo para Palhoça amanhã?")
    assert needs_web_search("Pesquise as principais notícias de tecnologia de hoje")


def test_search_query_strips_command_and_keeps_accents():
    from llm_intent.policy import search_query
    assert search_query("pesquise sobre o preço do café") == "o preço do café"
    assert search_query("Faça uma pesquisa na internet sobre a eleição") == "a eleição"
    assert search_query("procure o resultado do jogo") == "o resultado do jogo"
    assert search_query("pesquisador famoso") == "pesquisador famoso"
    assert search_query("qual a capital da frança") == "qual a capital da frança"


def test_is_news_query():
    from llm_intent.policy import is_news_query
    assert is_news_query("as notícias de hoje")
    assert is_news_query("novidades sobre o iPhone")
    assert not is_news_query("o preço do dólar")


def test_is_result_query():
    from llm_intent.policy import is_result_query
    assert is_result_query("o resultado do último jogo do flamengo")
    assert is_result_query("quanto foi o jogo do Corinthians")
    assert is_result_query("o placar de Palmeiras e Flamengo")
    assert is_result_query("quem venceu a partida")
    assert not is_result_query("a cotação do dólar hoje")
    assert not is_result_query("as notícias de hoje")


def test_follow_up_detection_and_search_plan():
    from llm_intent.policy import is_follow_up, plan_search
    assert is_follow_up("quando foi esse jogo")
    assert is_follow_up("ele jogou com quem")
    assert is_follow_up("pesquise qual foi a data do jogo")
    assert not is_follow_up("qual foi o resultado do último jogo do flamengo")
    assert not is_follow_up("qual a capital da frança")
    history = ["qual foi o resultado do último jogo do flamengo", "ele jogou com quem"]
    assert plan_search("quando foi esse jogo", history) == (True, "qual foi o resultado do último jogo do flamengo")
    assert plan_search("quando foi esse jogo", []) == (False, "quando foi esse jogo")
    # acompanhamento de assunto que não pede busca continua sem busca
    assert plan_search("e onde ele nasceu", ["quem foi santos dumont"]) == (False, "e onde ele nasceu")
    assert plan_search("a cotação do dólar hoje", history) == (True, "a cotação do dólar hoje")


def test_game_of_a_team_requires_search():
    assert needs_web_search("sobre o jogo do flamengo")
