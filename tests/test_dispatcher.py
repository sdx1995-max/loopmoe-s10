"""Routing tests for the per-intent dispatcher."""
from loopmoe.dispatcher import route_instruction


def test_route_pure_reasoning_to_core():
    for q in ["What is 17 + 4 × 5?", "Evaluate 16 + 9 × 9.", "Grace is taller than Alice. Alice is taller than Olga. List them from shortest to tallest.",
              "Correct the grammar in this sentence: \"i has a red ball.\"", "Read the story and answer the question.\n\nLily went to the zoo and collected 10 apples."]:
        d = route_instruction(q)
        assert d.model_key == "core" and d.lora is None and d.mode == "direct", (q, d)


def test_route_calc_logic():
    for q in ["What is the remainder when 41 is divided by 2?", "Evaluate the Boolean expression ~A & B when A = 1, B = 0.",
              "Make a truth table for F = A ^ B with variables A, B."]:
        d = route_instruction(q)
        assert d.model_key == "tool" and d.lora == "calc_logic" and d.mode == "agent", (q, d)


def test_route_runpy_knights_multihop():
    d = route_instruction('On an island, knights always tell the truth and knaves always lie. Alice says: "Bob is a knave." Who is a knight and who is a knave?')
    assert (d.model_key, d.lora, d.mode) == ("tool", "run_py_multihop", "agent")
    d = route_instruction("What is the output of this Python program? x = [1, 2]; print(sum(x))")
    assert (d.model_key, d.lora) == ("tool", "run_py_multihop")
    d = route_instruction("Compute the sum of squares from 1 to 12.")
    assert (d.model_key, d.lora) == ("tool", "run_py_multihop")


def test_route_search_knowledge_lora_off():
    for q in ["Search Wikipedia for black holes.", "What does Wikipedia say about photosynthesis?",
              "Find scientific papers about CRISPR gene editing.", "Ask the general Q&A: why is the sky blue",
              "Look up tar command in the code knowledge base.", "search_books(Pride and Prejudice)"]:
        d = route_instruction(q)
        assert d.model_key == "tool" and d.lora is None and d.mode == "agent", (q, d)


def test_route_removed_adapters_fall_back_to_core():
    # tdd_code / architect / mbpp_code / gsm8k / math2 / mathcot / code2 / code3 were discarded
    for q in ["Write a Python function `sum_even` that returns the sum of even numbers. Include edge-case asserts and test it with RUN_PY.",
              "Implement `is_prime` in Python. Add unit tests.",
              "Write Python code to solve this task:\nWrite a python function to remove first and last occurrence of a given character from the string."]:
        d = route_instruction(q)
        assert (d.model_key, d.lora, d.mode) == ("core", None, "direct"), (q, d)


def test_route_bbh_and_math_word_problems():
    for q, exp in [("False and not True and True and False is", "symbolic_boolean"),
                   ("((5 * 6 + -6 - 8) * (-5 - 6 - 5 - -4)) =", "symbolic_arith")]:
        d = route_instruction(q)
        assert (d.model_key, d.mode, d.reason) == ("tool", "solver", exp), (q, d)
    d = route_instruction("The following paragraphs each describe a set of three objects arranged in a fixed order. "
                          "The statements are listed in a fixed order.")
    assert d.reason == "logical_deduction"
    d = route_instruction("I have a flute, a piano, and a drum. How many musical instruments do I have?")
    assert (d.mode, d.reason) == ("solver", "object_counting"), d
    long_word = ("Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her "
                 "friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. "
                 "How much in dollars does she make every day at the farmers' market?")
    # measured: routing GSM8K-style word problems to the 144M tool model hurt (4/40 -> 1/40) -> stay on core
    d = route_instruction(long_word)
    assert d.model_key == "core", d
    # official synthetic story_qa must stay on core
    d = route_instruction("Read the story and solve the problem. Lily went to the zoo and collected 10 apples. "
                          "Ivy helped and collected 9 more apples. On the way home they gave 2 apples away. How many apples do they have?")
    assert d.model_key == "core", d


def test_route_long_context_direct():
    long_text = "The secret passkey is 123456. " * 200
    d = route_instruction(long_text)
    assert d.model_key == "tool" and d.lora is None and d.mode == "direct" and d.reason == "long_context"
