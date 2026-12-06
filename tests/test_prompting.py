import pytest

from mpvs.prompting import DecodingSpec, EvaluationSpec, ParserSpec, PromptSpec


def test_prompt_renders_the_question():
    assert PromptSpec().render("Is there a dog?") == "Is there a dog? Answer yes or no."


def test_blank_question_is_rejected():
    with pytest.raises(ValueError):
        PromptSpec().render("   ")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Yes.", "yes"),
        ("no", "no"),
        ("  YES  ", "yes"),
        ("yes!", "yes"),
    ],
)
def test_parser_accepts_a_leading_label(text, expected):
    assert ParserSpec().parse(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "maybe",
        "I think yes",
        "yes because I can see it",
        "No, there is not.",
        "1",
        "affirmative",
        None,
        "...",
        "y",
    ],
)
def test_parser_rejects_everything_else(text):
    """Anything beyond one yes/no token is invalid, not a guess."""
    assert ParserSpec().parse(text) is None


def test_sampling_is_refused():
    with pytest.raises(ValueError):
        DecodingSpec(do_sample=True)


def test_beam_search_is_refused():
    with pytest.raises(ValueError):
        DecodingSpec(num_beams=4)


def test_signature_is_stable_and_sensitive():
    base = EvaluationSpec()
    assert base.signature == EvaluationSpec().signature
    changed = EvaluationSpec(decoding=DecodingSpec(max_new_tokens=8, decoding_id="greedy-8tok"))
    assert changed.signature != base.signature
