"""Synthetic general instruction-following tasks (the 'instruct-lite' domain)."""

from __future__ import annotations

import random
from typing import Dict, List

DIFFICULTY = ("easy", "medium", "hard")
CATEGORIES = (
    "instruct_case",
    "instruct_count",
    "instruct_transform",
    "instruct_sentiment",
    "instruct_grammar",
    "instruct_sort",
    "instruct_dialog",
    "instruct_summary",
)

NAMES = ["Mia", "Leo", "Lily", "Tom", "Zoe", "Ben", "Anna", "Sam", "Eva", "Max"]
ANIMALS = ["cat", "dog", "bird", "fox", "rabbit", "duck", "frog", "turtle"]
ADJS = ["little", "happy", "red", "bright", "soft", "quiet", "clever", "brave"]
VERBS = ["sees", "likes", "finds", "follows", "carries", "watches", "chases"]
OBJECTS = ["ball", "hat", "book", "flower", "cookie", "kite", "box", "shell"]

POSITIVE = ["joyful", "wonderful", "delightful", "fantastic", "amazing", "lovely", "great", "pleasant", "brilliant", "cheerful"]
NEGATIVE = ["terrible", "awful", "horrible", "boring", "disappointing", "bad", "messy", "unpleasant", "dreadful", "annoying"]
NEUTRAL = ["ordinary", "usual", "plain", "standard", "regular", "typical", "everyday", "simple"]
NOUNS = ["movie", "meal", "book", "day", "trip", "game", "song", "room"]

GRAMMAR_FIXES = [
    ("she go to school", "She goes to school."),
    ("he have two apples", "He has two apples."),
    ("they was happy", "They were happy."),
    ("i has a red ball", "I have a red ball."),
    ("the dog bark loudly", "The dog barks loudly."),
    ("we is going home", "We are going home."),
    ("he don't like peas", "He doesn't like peas."),
    ("there is many books", "There are many books."),
    ("the children plays outside", "The children play outside."),
    ("she can sings well", "She can sing well."),
    ("it are cold today", "It is cold today."),
    ("i seen the movie", "I saw the movie."),
    ("he run fast", "He runs fast."),
    ("my sister have a kitten", "My sister has a kitten."),
    ("those flower is pretty", "Those flowers are pretty."),
    ("the boy eat lunch", "The boy eats lunch."),
]

SORT_WORDS = [
    "apple", "banana", "cherry", "grape", "lemon", "mango", "orange", "peach",
    "pear", "plum", "berry", "melon", "zebra", "apple", "ant", "bear", "beetle",
    "camel", "candle", "dolphin", "eagle", "egg", "forest", "frog", "garden",
    "goat", "hammer", "horse", "island", "ivy", "jacket", "kite", "lamp", "map",
    "nest", "olive", "owl", "pencil", "queen", "river", "sun", "tree", "umbrella",
    "violin", "whale", "xylophone", "yarn", "zoo",
]
_SORT_WORDS = sorted(set(SORT_WORDS))

DIALOG_PAIRS = [
    ("Hello!", "Hello! How can I help you today?"),
    ("Hi there!", "Hi! What can I do for you?"),
    ("Good morning!", "Good morning! I hope you have a wonderful day."),
    ("How are you?", "I am doing well, thank you for asking. How are you?"),
    ("What is your name?", "I am a helpful assistant. How can I help you?"),
    ("Thank you!", "You are welcome!"),
    ("Thanks so much.", "You are very welcome. Let me know if you need anything else."),
    ("Goodbye!", "Goodbye! Have a great day."),
    ("Please help me.", "Of course! Tell me what you need help with."),
    ("Nice to meet you.", "Nice to meet you too!"),
]


def _sentence(rng: random.Random) -> str:
    return f"the {rng.choice(ADJS)} {rng.choice(ANIMALS)} {rng.choice(VERBS)} the {rng.choice(ADJS)} {rng.choice(OBJECTS)}"


def _case_task(rng: random.Random, difficulty: str) -> Dict[str, str]:
    s = _sentence(rng).capitalize() + "."
    mode = rng.choice(["uppercase", "lowercase", "title"])
    if mode == "uppercase":
        instr = f'Write this sentence in uppercase: "{s}"'
        out = s.upper()
    elif mode == "lowercase":
        instr = f'Write this sentence in lowercase: "{s}"'
        out = s.lower()
    else:
        instr = f'Write this sentence in title case: "{s}"'
        out = " ".join(w.capitalize() if w not in ("the", "a", "an") or i == 0 else w for i, w in enumerate(s.split()))
        out = s.title()
    return {"instruction": instr, "response": out, "category": "instruct_case", "difficulty": difficulty}


def _count_task(rng: random.Random, difficulty: str) -> Dict[str, str]:
    s = _sentence(rng).capitalize() + "."
    mode = rng.choice(["words", "vowels", "letters"])
    if mode == "words":
        n = len(s.split())
        instr = f'How many words are in this sentence: "{s}"?'
        resp = f"Count the space-separated words: {n}.\n#### {n}"
    elif mode == "vowels":
        w = rng.choice(ANIMALS + ADJS + OBJECTS)
        n = sum(c in "aeiou" for c in w.lower())
        instr = f'How many vowels are in the word "{w}"? (Count a, e, i, o, u.)'
        resp = f"The word \"{w}\" has {n} vowels.\n#### {n}"
    else:
        w = rng.choice(ANIMALS + ADJS + OBJECTS + ["garden", "flower", "sunshine"])
        n = len(w)
        instr = f'How many letters are in the word "{w}"?'
        resp = f"The word \"{w}\" has {n} letters.\n#### {n}"
    return {"instruction": instr, "response": resp, "category": "instruct_count", "difficulty": difficulty}


def _transform_task(rng: random.Random, difficulty: str) -> Dict[str, str]:
    s = f"{rng.choice(NAMES)} {rng.choice(VERBS)} the {rng.choice(ADJS)} {rng.choice(OBJECTS)}"
    mode = rng.choice(["first", "last", "reverse_words", "replace"])
    words = s.split()
    if mode == "first":
        instr = f'What is the first word of this sentence: "{s}"?'
        resp = f"The first word is \"{words[0]}\".\nAnswer: {words[0]}"
    elif mode == "last":
        instr = f'What is the last word of this sentence: "{s}"?'
        resp = f"The last word is \"{words[-1]}\".\nAnswer: {words[-1]}"
    elif mode == "reverse_words":
        instr = f'Reverse the order of the words in this sentence: "{s}"'
        resp = " ".join(reversed(words))
    else:
        old = rng.choice(OBJECTS)
        if old in words:
            new = rng.choice([o for o in OBJECTS if o != old])
            idx = len(words) - 1 - words[::-1].index(old)
            words[idx] = new
            instr = f'Replace "{old}" with "{new}" in this sentence: "{s}"'
            resp = " ".join(words)
        else:
            instr = f'Reverse the order of the words in this sentence: "{s}"'
            resp = " ".join(reversed(words))
    return {"instruction": instr, "response": resp, "category": "instruct_transform", "difficulty": difficulty}


def _sentiment_task(rng: random.Random, difficulty: str) -> Dict[str, str]:
    kind = rng.choice(["positive", "negative", "neutral"])
    noun = rng.choice(NOUNS)
    if kind == "positive":
        adj = rng.choice(POSITIVE)
    elif kind == "negative":
        adj = rng.choice(NEGATIVE)
    else:
        adj = rng.choice(NEUTRAL)
    sentence = f"The {noun} was {adj}."
    instr = f'Is the sentiment of this sentence positive, negative, or neutral? "{sentence}"'
    label = kind.capitalize()
    resp = f"The word \"{adj}\" is {kind}, so the sentiment is {kind}.\nAnswer: {label}"
    return {"instruction": instr, "response": resp, "category": "instruct_sentiment", "difficulty": difficulty}


def _grammar_task(rng: random.Random, difficulty: str) -> Dict[str, str]:
    wrong, right = rng.choice(GRAMMAR_FIXES)
    instr = f'Correct the grammar in this sentence: "{wrong}."'
    resp = f"Corrected sentence: {right}\nAnswer: {right}"
    return {"instruction": instr, "response": resp, "category": "instruct_grammar", "difficulty": difficulty}


def _sort_task(rng: random.Random, difficulty: str) -> Dict[str, str]:
    n = 3 if difficulty == "easy" else (4 if difficulty == "medium" else 5)
    while True:
        words = rng.sample(_SORT_WORDS, n)
        if len(set(w[0] for w in words)) == n:
            break
    ordered = sorted(words)
    instr = "Put these words in alphabetical order, separated by commas: " + ", ".join(words)
    resp = ", ".join(ordered)
    return {"instruction": instr, "response": resp, "category": "instruct_sort", "difficulty": difficulty}


def _dialog_task(rng: random.Random, difficulty: str) -> Dict[str, str]:
    user, assistant = rng.choice(DIALOG_PAIRS)
    return {"instruction": user, "response": assistant, "category": "instruct_dialog", "difficulty": difficulty}


def _summary_task(rng: random.Random, difficulty: str) -> Dict[str, str]:
    name = rng.choice(NAMES)
    animal = rng.choice(ANIMALS)
    place = rng.choice(["park", "garden", "farm", "beach"])
    action = rng.choice(["played with", "followed", "fed", "found"])
    long = f"{name} walked to the {place} in the morning. At the {place}, {name} {action} a friendly {animal}. {name} smiled and felt happy for the rest of the day."
    short = f"{name} {action} a friendly {animal} at the {place}."
    instr = f'Summarize this text in one short sentence: "{long}"'
    resp = short
    return {"instruction": instr, "response": resp, "category": "instruct_summary", "difficulty": difficulty}


_HANDLERS = {
    "instruct_case": _case_task,
    "instruct_count": _count_task,
    "instruct_transform": _transform_task,
    "instruct_sentiment": _sentiment_task,
    "instruct_grammar": _grammar_task,
    "instruct_sort": _sort_task,
    "instruct_dialog": _dialog_task,
    "instruct_summary": _summary_task,
}


def generate(category: str, difficulty: str, rng: random.Random) -> Dict[str, str]:
    if difficulty not in DIFFICULTY:
        raise ValueError(f"unknown difficulty {difficulty!r}")
    if category not in _HANDLERS:
        raise ValueError(f"unknown category {category!r}")
    return _HANDLERS[category](rng, difficulty)
