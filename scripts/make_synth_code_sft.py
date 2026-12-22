"""Generate synthetic Python function tasks for MBPP-style SFT.

Each task has a description, a function name, canonical code and 3-5 asserts.
The instruction includes the description + the first example test (standard
MBPP prompt style).  Trajectories are tool-use:
  TOOL: RUN_PY(<escaped code + asserts + print("OK")>) -> OBS OK -> Answer: <code>
plus ~30% error-recovery variants (buggy call -> ERROR -> fixed call -> OK -> Answer).

Output: data/sft/synth_code_sft.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loopmoe.tools import call_tool  # noqa: E402


def _pick(rng, seq):
    return rng.choice(seq)


def _vals(rng, n=4, lo=-5, hi=12):
    return [rng.randint(lo, hi) for _ in range(n)]


# ------------------------------------------------------------------ families
def f_sum_even(rng):
    name = _pick(rng, ["sum_even", "sumEven", "sum_even_numbers", "add_even", "even_sum"])
    a, b, c = _vals(rng, 3, 1, 9)
    d = _pick(rng, [2, 4, 6])
    tests = [f"assert {name}([]) == 0", f"assert {name}([{a}, {b}, {c}]) == {sum(x for x in [a, b, c] if x % 2 == 0)}",
             f"assert {name}([2, 4, {d}]) == {2 + 4 + d}"]
    code = f"def {name}(nums):\n    return sum(x for x in nums if x % 2 == 0)"
    return name, "return the sum of the even numbers in a list", code, tests


def f_count_vowels(rng):
    name = _pick(rng, ["count_vowels", "countVowels", "vowel_count", "count_vowel"])
    words = ["hello", "banana", "AEIOU", "xyz", "python"]
    tests = [f"assert {name}('hello') == 2", f"assert {name}('banana') == 3", f"assert {name}('xyz') == 0"]
    code = f"def {name}(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')"
    return name, "return the number of vowels in a string", code, tests


def f_reverse_words(rng):
    name = _pick(rng, ["reverse_words", "reverseWords", "rev_words", "reverse_word_order"])
    tests = [f"assert {name}('hello world') == 'world hello'", f"assert {name}('a b c') == 'c b a'",
             f"assert {name}('') == ''"]
    code = f"def {name}(s):\n    return ' '.join(s.split()[::-1])"
    return name, "reverse the order of words in a string", code, tests


def f_is_palindrome(rng):
    name = _pick(rng, ["is_palindrome", "isPalindrome", "check_palindrome", "is_pal"])
    tests = [f"assert {name}('aba') == True", f"assert {name}('ab') == False", f"assert {name}('') == True"]
    code = f"def {name}(s):\n    return s == s[::-1]"
    return name, "return True if a string reads the same forwards and backwards", code, tests


def f_filter_greater(rng):
    name = _pick(rng, ["filter_greater", "greater_than", "filter_above", "above_n"])
    n = rng.randint(2, 6)
    arr = _vals(rng, 4, -3, 10)
    exp = [x for x in arr if x > n]
    tests = [f"assert {name}({arr}, {n}) == {exp}", f"assert {name}([], {n}) == []",
             f"assert {name}([1, 2, 3], 2) == [3]"]
    code = f"def {name}(nums, n):\n    return [x for x in nums if x > n]"
    return name, "return the numbers from a list that are greater than a given value", code, tests


def f_second_largest(rng):
    name = _pick(rng, ["second_largest", "secondLargest", "find_second_max", "second_max"])
    tests = [f"assert {name}([1, 5, 3]) == 3", f"assert {name}([10, 10, 7]) == 7", f"assert {name}([4, 2]) == 2"]
    code = f"def {name}(nums):\n    return sorted(set(nums))[-2]"
    return name, "return the second largest distinct number in a list", code, tests


def f_remove_duplicates(rng):
    name = _pick(rng, ["remove_duplicates", "unique_list", "dedupe", "remove_dups"])
    tests = [f"assert {name}([1, 2, 2, 3]) == [1, 2, 3]", f"assert {name}([]) == []",
             f"assert {name}([5, 5, 5]) == [5]"]
    code = f"def {name}(nums):\n    out = []\n    for x in nums:\n        if x not in out:\n            out.append(x)\n    return out"
    return name, "remove duplicates from a list while keeping the original order", code, tests


def f_count_char(rng):
    name = _pick(rng, ["count_char", "countChar", "char_count", "count_occurrences"])
    tests = [f"assert {name}('hello', 'l') == 2", f"assert {name}('abc', 'z') == 0", f"assert {name}('', 'a') == 0"]
    code = f"def {name}(s, ch):\n    return s.count(ch)"
    return name, "count how many times a character appears in a string", code, tests


def f_capitalize_words(rng):
    name = _pick(rng, ["capitalize_words", "capitalizeWords", "title_words", "capitalize_each"])
    tests = [f"assert {name}('hello world') == 'Hello World'", f"assert {name}('a b') == 'A B'",
             f"assert {name}('') == ''"]
    code = f"def {name}(s):\n    return ' '.join(w.capitalize() for w in s.split())"
    return name, "capitalize the first letter of every word in a string", code, tests


def f_average(rng):
    name = _pick(rng, ["average", "mean", "list_average", "calc_mean"])
    tests = [f"assert {name}([2, 4]) == 3", f"assert {name}([1]) == 1", f"assert {name}([]) == 0"]
    code = f"def {name}(nums):\n    return sum(nums) / len(nums) if nums else 0"
    return name, "return the average of a list of numbers, or 0 if the list is empty", code, tests


def f_max_of_three(rng):
    name = _pick(rng, ["max_of_three", "maxOfThree", "largest_of_three", "max3"])
    a, b, c = _vals(rng, 3, -10, 20)
    tests = [f"assert {name}({a}, {b}, {c}) == {max(a, b, c)}", f"assert {name}(1, 2, 3) == 3",
             f"assert {name}(-1, -5, -3) == -1"]
    code = f"def {name}(a, b, c):\n    return max(a, b, c)"
    return name, "return the largest of three numbers", code, tests


def f_factorial(rng):
    name = _pick(rng, ["factorial", "fact", "compute_factorial", "find_factorial"])
    n = rng.randint(3, 7)
    tests = [f"assert {name}(0) == 1", f"assert {name}(1) == 1", f"assert {name}({n}) == {__import__('math').factorial(n)}"]
    code = f"def {name}(n):\n    r = 1\n    for i in range(1, n + 1):\n        r = r * i\n    return r"
    return name, "return the factorial of a non-negative integer", code, tests


def f_is_prime(rng):
    name = _pick(rng, ["is_prime", "isPrime", "check_prime", "prime_check"])
    tests = [f"assert {name}(2) == True", f"assert {name}(9) == False", f"assert {name}(17) == True"]
    code = f"def {name}(n):\n    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n            return False\n    return True"
    return name, "return True if a number is prime and False otherwise", code, tests


def f_fib(rng):
    name = _pick(rng, ["fib", "fibonacci", "nth_fib", "fib_number"])
    tests = [f"assert {name}(0) == 0", f"assert {name}(1) == 1", f"assert {name}(7) == 13"]
    code = f"def {name}(n):\n    a = 0\n    b = 1\n    for i in range(n):\n        a, b = b, a + b\n    return a"
    return name, "return the n-th Fibonacci number", code, tests


def f_gcd(rng):
    name = _pick(rng, ["gcd", "greatest_common_divisor", "compute_gcd", "find_gcd"])
    tests = [f"assert {name}(12, 18) == 6", f"assert {name}(7, 13) == 1", f"assert {name}(0, 5) == 5"]
    code = f"def {name}(a, b):\n    while b:\n        a, b = b, a % b\n    return a"
    return name, "return the greatest common divisor of two integers", code, tests


def f_digit_sum(rng):
    name = _pick(rng, ["digit_sum", "digitSum", "sum_digits", "sum_of_digits"])
    tests = [f"assert {name}(123) == 6", f"assert {name}(0) == 0", f"assert {name}(999) == 27"]
    code = f"def {name}(n):\n    return sum(int(d) for d in str(abs(n)))"
    return name, "return the sum of the digits of an integer", code, tests


def f_square_sum(rng):
    name = _pick(rng, ["square_sum", "sum_squares", "sum_of_squares", "sumSquares"])
    tests = [f"assert {name}([1, 2, 3]) == 14", f"assert {name}([]) == 0", f"assert {name}([2, -2]) == 8"]
    code = f"def {name}(nums):\n    return sum(x * x for x in nums)"
    return name, "return the sum of the squares of a list of numbers", code, tests


def f_flatten(rng):
    name = _pick(rng, ["flatten", "flatten_list", "flat_list", "flatten_once"])
    tests = [f"assert {name}([[1, 2], [3], []]) == [1, 2, 3]", f"assert {name}([]) == []",
             f"assert {name}([[1], [2, 3]]) == [1, 2, 3]"]
    code = f"def {name}(lists):\n    return [x for sub in lists for x in sub]"
    return name, "flatten a list of lists into a single list", code, tests


def f_chunk_list(rng):
    name = _pick(rng, ["chunk_list", "chunkList", "split_chunks", "make_chunks"])
    k = rng.randint(2, 4)
    tests = [f"assert {name}([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]",
             f"assert {name}([], 2) == []", f"assert {name}([1, 2], 2) == [[1, 2]]"]
    code = f"def {name}(nums, k):\n    return [nums[i:i + k] for i in range(0, len(nums), k)]"
    return name, "split a list into chunks of a given size", code, tests


def f_merge_dicts(rng):
    name = _pick(rng, ["merge_dicts", "mergeDicts", "combine_dicts", "sum_dicts"])
    tests = [f"assert {name}({{'a': 1, 'b': 2}}, {{'b': 3, 'c': 4}}) == {{'a': 1, 'b': 5, 'c': 4}}",
             f"assert {name}({{}}, {{'x': 1}}) == {{'x': 1}}", f"assert {name}({{'a': 1}}, {{}}) == {{'a': 1}}"]
    code = f"def {name}(d1, d2):\n    out = dict(d1)\n    for k, v in d2.items():\n        out[k] = out.get(k, 0) + v\n    return out"
    return name, "merge two dictionaries by summing the values of common keys", code, tests


def f_invert_dict(rng):
    name = _pick(rng, ["invert_dict", "invertDict", "swap_keys_values", "reverse_dict"])
    tests = [f"assert {name}({{'a': 1, 'b': 2}}) == {{1: 'a', 2: 'b'}}", f"assert {name}({{}}) == {{}}",
             f"assert {name}({{'x': 5}}) == {{5: 'x'}}"]
    code = f"def {name}(d):\n    return {{v: k for k, v in d.items()}}"
    return name, "swap the keys and values of a dictionary", code, tests


def f_word_freq(rng):
    name = _pick(rng, ["word_freq", "wordFreq", "word_counts", "count_words"])
    tests = [f"assert {name}(['a', 'b', 'a']) == {{'a': 2, 'b': 1}}", f"assert {name}([]) == {{}}",
             f"assert {name}(['x']) == {{'x': 1}}"]
    code = f"def {name}(words):\n    out = {{}}\n    for w in words:\n        out[w] = out.get(w, 0) + 1\n    return out"
    return name, "count the frequency of each word in a list and return a dictionary", code, tests


def f_remove_spaces(rng):
    name = _pick(rng, ["remove_spaces", "removeSpaces", "strip_spaces", "no_spaces"])
    tests = [f"assert {name}('a b c') == 'abc'", f"assert {name}('') == ''", f"assert {name}(' hello ') == 'hello'"]
    code = f"def {name}(s):\n    return s.replace(' ', '')"
    return name, "remove all spaces from a string", code, tests


def f_abs_sum(rng):
    name = _pick(rng, ["abs_sum", "absSum", "sum_absolute", "sum_abs"])
    tests = [f"assert {name}([]) == 0", f"assert {name}([-1, 2, -3]) == 6", f"assert {name}([5]) == 5"]
    code = f"def {name}(nums):\n    return sum(abs(x) for x in nums)"
    return name, "return the sum of the absolute values of a list of numbers", code, tests


def f_clamp(rng):
    name = _pick(rng, ["clamp", "clamp_value", "bound", "clip_number"])
    tests = [f"assert {name}(-5, 0, 10) == 0", f"assert {name}(15, 0, 10) == 10", f"assert {name}(5, 0, 10) == 5"]
    code = f"def {name}(x, lo, hi):\n    return max(lo, min(x, hi))"
    return name, "clamp a number to the range between a minimum and a maximum value", code, tests


def f_c_to_f(rng):
    name = _pick(rng, ["c_to_f", "celsius_to_fahrenheit", "cToF", "convert_temp"])
    tests = [f"assert {name}(0) == 32", f"assert {name}(100) == 212", f"assert {name}(-40) == -40"]
    code = f"def {name}(c):\n    return c * 9 / 5 + 32"
    return name, "convert a temperature from Celsius to Fahrenheit", code, tests


def f_min_max(rng):
    name = _pick(rng, ["min_max", "minMax", "min_and_max", "find_min_max"])
    tests = [f"assert {name}([3, 1, 2]) == (1, 3)", f"assert {name}([5]) == (5, 5)", f"assert {name}([-1, 4]) == (-1, 4)"]
    code = f"def {name}(nums):\n    return (min(nums), max(nums))"
    return name, "return a tuple containing the minimum and maximum of a list", code, tests


def f_rotate_left(rng):
    name = _pick(rng, ["rotate_left", "rotateLeft", "left_rotate", "rotate_list"])
    tests = [f"assert {name}([1, 2, 3, 4], 1) == [2, 3, 4, 1]", f"assert {name}([1, 2], 2) == [1, 2]",
             f"assert {name}([], 3) == []"]
    code = f"def {name}(nums, k):\n    if not nums:\n        return []\n    k = k % len(nums)\n    return nums[k:] + nums[:k]"
    return name, "rotate a list to the left by a given number of positions", code, tests


def f_is_anagram(rng):
    name = _pick(rng, ["is_anagram", "isAnagram", "check_anagram", "anagram"])
    tests = [f"assert {name}('listen', 'silent') == True", f"assert {name}('abc', 'abd') == False",
             f"assert {name}('', '') == True"]
    code = f"def {name}(a, b):\n    return sorted(a) == sorted(b)"
    return name, "return True if two strings are anagrams of each other", code, tests


def f_longest_word(rng):
    name = _pick(rng, ["longest_word", "longestWord", "find_longest_word", "longest"])
    tests = [f"assert {name}('the quick brown fox') == 'quick'", f"assert {name}('a bb ccc') == 'ccc'",
             f"assert {name}('') == ''"]
    code = f"def {name}(s):\n    words = s.split()\n    return max(words, key=len) if words else ''"
    return name, "return the longest word in a string", code, tests


def f_list_intersection(rng):
    name = _pick(rng, ["list_intersection", "common_elements", "intersection", "shared_items"])
    tests = [f"assert {name}([1, 2, 3], [2, 3, 4]) == [2, 3]", f"assert {name}([], [1]) == []",
             f"assert {name}([1, 1, 2], [1]) == [1]"]
    code = f"def {name}(a, b):\n    out = []\n    for x in a:\n        if x in b and x not in out:\n            out.append(x)\n    return out"
    return name, "return the common elements of two lists without duplicates", code, tests


FAMILIES = [f_sum_even, f_count_vowels, f_reverse_words, f_is_palindrome, f_filter_greater, f_second_largest,
            f_remove_duplicates, f_count_char, f_capitalize_words, f_average, f_max_of_three, f_factorial,
            f_is_prime, f_fib, f_gcd, f_digit_sum, f_square_sum, f_flatten, f_chunk_list, f_merge_dicts,
            f_invert_dict, f_word_freq, f_remove_spaces, f_abs_sum, f_clamp, f_c_to_f, f_min_max,
            f_rotate_left, f_is_anagram, f_longest_word, f_list_intersection]


def _esc(s: str) -> str:
    return s.replace("\n", "\\n")


def _inproc_ok(code: str, tests: list[str]) -> bool:
    try:
        ns = {}
        exec(compile(code + "\n" + "\n".join(tests) + "\n", "<synth>", "exec"), ns)  # noqa: S102
        return True
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=8000)
    ap.add_argument("--buggy-frac", type=float, default=0.3)
    ap.add_argument("--out", default=str(ROOT / "data" / "sft" / "synth_code_sft.jsonl"))
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    examples = []
    made = 0
    tried = 0
    sandbox_checked = 0
    while made < args.tasks and tried < args.tasks * 5:
        tried += 1
        fam = rng.choice(FAMILIES)
        try:
            name, desc, code, tests = fam(rng)
        except Exception:
            continue
        if not _inproc_ok(code, tests):
            continue
        # parse check for sandbox
        full = code + "\n" + "\n".join(tests) + '\nprint("OK")'
        if "\\" in full or len(full) > 1850:
            continue
        if sandbox_checked < 100:
            obs = call_tool("RUN_PY", full)
            sandbox_checked += 1
            if str(obs).strip() != "OK":
                continue
        instr = f"Write Python code to solve this task:\n{desc}\nExample test:\n{tests[0]}"
        call = f"TOOL: RUN_PY({_esc(full)})"
        esc_code = _esc(code)
        if rng.random() < args.buggy_frac:
            # buggy first attempt: returns None -> AssertionError, then fix
            header = code.split("\n", 1)[0]
            buggy = header + "\n    return None"
            bug_full = buggy + "\n" + "\n".join(tests) + '\nprint("OK")'
            bug_obs = call_tool("RUN_PY", bug_full)
            if not str(bug_obs).startswith("ERROR"):
                continue
            bug_call = f"TOOL: RUN_PY({_esc(bug_full)})"
            examples.append({"instruction": instr, "prompt_kind": "tools", "context": "", "response": bug_call,
                             "category": "synth_code_buggy", "domain": "code", "source": "synth_code"})
            ctx1 = f"{bug_call}\nOBSERVATION: {str(bug_obs)[:120]}"
            examples.append({"instruction": instr, "prompt_kind": "tools", "context": ctx1, "response": call,
                             "category": "synth_code_fix", "domain": "code", "source": "synth_code"})
            ctx2 = f"{ctx1}\n{call}\nOBSERVATION: OK"
            examples.append({"instruction": instr, "prompt_kind": "tools", "context": ctx2,
                             "response": f"Answer: {esc_code}", "category": "synth_code_answer", "domain": "code",
                             "source": "synth_code"})
        else:
            examples.append({"instruction": instr, "prompt_kind": "tools", "context": "", "response": call,
                             "category": "synth_code_tool", "domain": "code", "source": "synth_code"})
            examples.append({"instruction": instr, "prompt_kind": "tools", "context": f"{call}\nOBSERVATION: OK",
                             "response": f"Answer: {esc_code}", "category": "synth_code_answer", "domain": "code",
                             "source": "synth_code"})
        made += 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in examples:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[synth-code] tasks={made} examples={len(examples)} sandbox_checked={sandbox_checked} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
