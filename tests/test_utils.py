from llm_intent.utils import safe_speech


def test_safe_speech_removes_numbered_list_markers():
    text = "1. Polícia prendeu suspeitos. 2. Justiça bloqueou R$ 4,3 bilhões. 3) Bienal tem nova curadora."
    assert safe_speech(text) == "Polícia prendeu suspeitos. Justiça bloqueou R$ 4,3 bilhões. Bienal tem nova curadora."


def test_safe_speech_removes_markers_on_new_lines():
    assert safe_speech("Destaques:\n1. Primeiro\n2. Segundo") == "Destaques: Primeiro Segundo"


def test_safe_speech_keeps_numbers_that_are_not_list_markers():
    text = "O jogo terminou 1 a 1. O dólar abriu a 5,90 em 26/11/2026. Ele tem 3 filhos."
    assert safe_speech(text) == text
