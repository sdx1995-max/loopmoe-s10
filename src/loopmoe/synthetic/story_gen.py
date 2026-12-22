"""Synthetic story writing and story comprehension / QA examples."""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

DIFFICULTY = ("easy", "medium", "hard")
CATEGORIES = ("story_write", "story_qa")

NAMES = [
    "Mia", "Leo", "Lily", "Tom", "Zoe", "Ben", "Anna", "Sam", "Eva", "Max",
    "Nora", "Owen", "Ruby", "Finn", "Ivy", "Hugo", "Cara", "Dan",
]
ANIMALS = ["fox", "rabbit", "bird", "turtle", "squirrel", "kitten", "puppy", "duckling", "hedgehog", "fawn"]
SETTINGS = [
    "a sunny meadow", "a quiet forest", "a small village", "a green garden",
    "a snowy hill", "a warm farm", "a little pond", "a shady park",
]
COLORS = ["red", "blue", "yellow", "green", "orange", "purple", "white", "brown"]
ITEMS = ["apples", "acorns", "flowers", "berries", "pebbles", "shells", "stickers", "cookies"]
PLACES = ["park", "market", "library", "garden", "beach", "zoo", "school", "farm"]
TRAITS = ["kind", "brave", "curious", "clever", "gentle", "cheerful"]
OBJECTS = ["big oak tree", "little pond", "red bench", "wooden fence", "stone bridge", "garden gate"]


def _story_write(rng: random.Random, difficulty: str) -> Dict[str, str]:
    name = rng.choice(NAMES)
    animal = rng.choice(ANIMALS)
    setting = rng.choice(SETTINGS)
    trait = rng.choice(TRAITS)
    item = rng.choice(ITEMS)
    color = rng.choice(COLORS)
    place = rng.choice(PLACES)
    theme = rng.choice(
        [f"a {trait} child who helps a lost {animal}",
         f"a {trait} {animal} who learns to share",
         f"a {trait} child and a {color} kite"]
    )
    if rng.random() < 0.5:
        theme = f"a {trait} child who helps a lost {animal}"
    sentences = [
        f"One morning, {name} walked through {setting}.",
        f"Near the path, {name} found a small {animal} with a {color} ribbon around its neck.",
        f"The {animal} looked worried because it had lost its way home.",
        f'"Do not worry," said {name}. "I will help you find your family."',
    ]
    if difficulty != "easy":
        sentences += [
            f"They followed a trail of {item} past the {rng.choice(OBJECTS)}.",
            f"Along the way, {name} shared a snack and told a funny joke, so the {animal} felt brave again.",
        ]
    sentences += [
        f"At last they reached the {place}, where the {animal}'s family was waiting.",
        f"The {animal} hugged {name} and said, \"Thank you for being so {trait}!\"",
        f"{name} smiled all the way home, happy that a little kindness had made a big difference.",
    ]
    if difficulty == "hard":
        sentences.insert(4, f"\"If we work together, we can solve any problem,\" {name} said cheerfully.")
    instruction = f"Write a short children's story about {theme}."
    response = " ".join(sentences)
    return {"instruction": instruction, "response": response, "category": "story_write", "difficulty": difficulty}


def _story_qa(rng: random.Random, difficulty: str) -> Dict[str, str]:
    if rng.random() < 0.5:
        # Factual reading comprehension from a generated story with explicit facts.
        person, friend = rng.sample(NAMES, 2)
        place = rng.choice(PLACES)
        color = rng.choice(COLORS)
        animal = rng.choice(ANIMALS)
        item = rng.choice(ITEMS)
        n = rng.randint(3, 15)
        story = (
            f"On Saturday, {person} went to the {place} with her friend {friend}. "
            f"They saw a {color} {animal} sitting beside a {rng.choice(OBJECTS)}. "
            f"{person} carried a basket with {n} {item} inside it, and she shared them with {friend}."
        )
        question, answer, steps = rng.choice(
            [
                (f"Where did {person} go?", f"{person} went to the {place}.", f"The story says {person} went to the {place}."),
                (f"Who went with {person}?", f"{friend} went with {person}.", f"The story names {friend} as the friend who went along."),
                (f"What color was the {animal}?", f"The {animal} was {color}.", f"The story describes a {color} {animal}."),
                (f"How many {item} were in the basket?", f"There were {n} {item} in the basket.", f"The story says the basket had {n} {item}."),
            ]
        )
        instruction = f"Read the story and answer the question.\n\n{story}\n\nQuestion: {question}"
        if question.startswith("How many"):
            response = f"{steps}\n#### {n}"
        else:
            response = f"{steps}\nAnswer: {answer}"
        return {"instruction": instruction, "response": response, "category": "story_qa", "difficulty": difficulty}
    # Numeric story word problem.
    name, friend = rng.sample(NAMES, 2)
    item = rng.choice(ITEMS)
    place = rng.choice(PLACES)
    a = rng.randint(5, 25)
    b = rng.randint(2, 15)
    c = rng.randint(1, a + b - 1)
    if difficulty == "hard":
        groups = rng.randint(2, 4)
        a = a * groups
        b = b * groups
    story = (
        f"{name} went to the {place} and collected {a} {item}. "
        f"{friend} helped and collected {b} more {item}. "
        f"On the way home they gave {c} {item} to their neighbors."
    )
    ans = a + b - c
    instruction = f"Read the story and solve the problem.\n\n{story}\n\nHow many {item} do {name} and {friend} have left?"
    steps = [
        f"Step 1: total collected = {a} + {b} = {a + b}.",
        f"Step 2: after giving away {c}: {a + b} - {c} = {ans}.",
    ]
    response = "\n".join(steps + [f"#### {ans}"])
    return {"instruction": instruction, "response": response, "category": "story_qa", "difficulty": difficulty}


def generate(category: str, difficulty: str, rng: random.Random) -> Dict[str, str]:
    if difficulty not in DIFFICULTY:
        raise ValueError(f"unknown difficulty {difficulty!r}")
    if category == "story_write":
        return _story_write(rng, difficulty)
    if category == "story_qa":
        return _story_qa(rng, difficulty)
    raise ValueError(f"unknown category {category!r}")
