"""Synthetic C / C++ tasks: predict output, write functions, fix bugs, concepts.

Template programs are generated so that their output is computed exactly in
Python (no undefined behaviour, no overflow), and every reference solution is
valid C11 / C++17.
"""

from __future__ import annotations

import random
from typing import Callable, Dict, List, Tuple

DIFFICULTY = ("easy", "medium", "hard")
CATEGORIES = ("code_output", "code_write", "code_fix", "code_concept")


# ---------------------------------------------------------------- output tasks
def _out_sum_loop(rng: random.Random, difficulty: str) -> Tuple[str, str, int]:
    n = rng.randint(5, 12) if difficulty == "easy" else rng.randint(10, 40)
    step = 1 if difficulty != "hard" else 2
    code = (
        "#include <stdio.h>\nint main() {\n"
        "    int s = 0;\n"
        f"    for (int i = 1; i <= {n}; i += {step}) {{\n"
        "        s += i;\n"
        "    }\n"
        '    printf("%d\\n", s);\n'
        "    return 0;\n}\n"
    )
    terms = list(range(1, n + 1, step))
    ans = sum(terms)
    steps = [f"The loop visits i = {', '.join(map(str, terms))}."]
    steps.append(f"Sum: {' + '.join(map(str, terms))} = {ans}.")
    return ("c", code), " ".join(steps), ans


def _out_array_pointer(rng: random.Random, difficulty: str) -> Tuple[str, str, int]:
    n = rng.randint(4, 6) if difficulty != "easy" else 3
    vals = [rng.randint(1, 15) for _ in range(n)]
    code = (
        "#include <stdio.h>\nint main() {\n"
        f"    int a[] = {{{', '.join(map(str, vals))}}};\n"
        "    int *p = a;\n"
        "    int s = 0;\n"
        f"    for (int i = 0; i < {n}; i++) {{\n"
        "        s += *(p + i);\n"
        "    }\n"
        '    printf("%d\\n", s);\n'
        "    return 0;\n}\n"
    )
    ans = sum(vals)
    steps = [f"p points to a[0]; *(p + i) is a[i]: {' + '.join(map(str, vals))} = {ans}."]
    return ("c", code), " ".join(steps), ans


def _out_conditional(rng: random.Random, difficulty: str) -> Tuple[str, str, int]:
    x0 = rng.randint(3, 40)
    repeat = 1 if difficulty == "easy" else (2 if difficulty == "medium" else 3)
    values = [x0]
    x = x0
    for _ in range(repeat):
        x = x // 2 if x % 2 == 0 else 3 * x + 1
        values.append(x)
    code = (
        "#include <stdio.h>\nint main() {\n"
        f"    int x = {x0};\n"
        f"    for (int i = 0; i < {repeat}; i++) {{\n"
        '        if (x % 2 == 0) x = x / 2;\n'
        '        else x = 3 * x + 1;\n'
        "    }\n"
        '    printf("%d\\n", x);\n'
        "    return 0;\n}\n"
    )
    steps = []
    for i in range(repeat):
        prev, cur = values[i], values[i + 1]
        rule = "even: x = x / 2" if prev % 2 == 0 else "odd: x = 3*x + 1"
        steps.append(f"Iteration {i + 1}: x = {prev} is {rule} -> {cur}.")
    return ("c", code), " ".join(steps), values[-1]


def _out_factorial(rng: random.Random, difficulty: str) -> Tuple[str, str, int]:
    n = rng.randint(3, 6) if difficulty != "hard" else rng.randint(5, 8)
    code = (
        "#include <stdio.h>\n"
        "long long fact(int n) {\n"
        "    if (n <= 1) return 1;\n"
        "    return n * fact(n - 1);\n}\n"
        "int main() {\n"
        f'    printf("%lld\\n", fact({n}));\n'
        "    return 0;\n}\n"
    )
    ans = 1
    steps = []
    for k in range(n, 0, -1):
        ans *= k
        steps.append(f"fact({k}) = {k} × fact({k - 1})")
    steps.append(f"fact(1) = 1; multiplying gives {ans}.")
    return ("c", code), " ".join(steps), ans


def _out_cpp_vector(rng: random.Random, difficulty: str) -> Tuple[str, str, int]:
    n = rng.randint(3, 6)
    vals = [rng.randint(1, 20) for _ in range(n)]
    limit = rng.randint(3, 12)
    code = (
        "#include <iostream>\n#include <vector>\nusing namespace std;\n"
        "int main() {\n"
        f"    vector<int> v = {{{', '.join(map(str, vals))}}};\n"
        "    int total = 0;\n"
        "    for (int x : v) {\n"
        f"        if (x > {limit}) total += x;\n"
        "    }\n"
        '    cout << total << endl;\n'
        "    return 0;\n}\n"
    )
    picked = [v for v in vals if v > limit]
    ans = sum(picked)
    steps = [
        f"The range-for visits each element of v = {{{', '.join(map(str, vals))}}}.",
        f"Elements greater than {limit}: {picked if picked else 'none'}.",
        f"total = {ans}.",
    ]
    return ("cpp", code), " ".join(steps), ans


def _out_swap(rng: random.Random, difficulty: str) -> Tuple[str, str, int]:
    a, b = rng.randint(1, 30), rng.randint(31, 80)
    code = (
        "#include <stdio.h>\n"
        "void swap(int *x, int *y) { int t = *x; *x = *y; *y = t; }\n"
        "int main() {\n"
        f"    int a = {a}, b = {b};\n"
        "    swap(&a, &b);\n"
        '    printf("%d %d\\n", a, b);\n'
        "    return 0;\n}\n"
    )
    # Output is "b a"; answer is encoded as the first printed value (b) for
    # compact numeric answers, with full output shown in the explanation.
    steps = f"swap receives the addresses of a and b. It swaps their values, so a = {b} and b = {a}. Output: {b} {a}."
    return ("c", code), steps, b


def _out_while_digits(rng: random.Random, difficulty: str) -> Tuple[str, str, int]:
    n = rng.randint(100, 999) if difficulty != "easy" else rng.randint(12, 99)
    code = (
        "#include <stdio.h>\nint main() {\n"
        f"    int n = {n}, s = 0;\n"
        "    while (n > 0) {\n"
        "        s += n % 10;\n"
        "        n /= 10;\n"
        "    }\n"
        '    printf("%d\\n", s);\n'
        "    return 0;\n}\n"
    )
    digits = [int(c) for c in str(n)]
    ans = sum(digits)
    steps = [f"Each pass adds the last digit (n % 10) to s and drops it (n /= 10).",
             f"Digits: {' + '.join(map(str, digits))} = {ans}."]
    return ("c", code), " ".join(steps), ans


_OUTPUT_TEMPLATES: List[Callable[[random.Random, str], Tuple[Tuple[str, str], str, int]]] = [
    _out_sum_loop,
    _out_array_pointer,
    _out_conditional,
    _out_factorial,
    _out_cpp_vector,
    _out_swap,
    _out_while_digits,
]


def _output_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    fn = rng.choice(_OUTPUT_TEMPLATES)
    (lang, code), explanation, ans = fn(rng, difficulty)
    instruction = f"What is the output of this {('C++' if lang == 'cpp' else 'C')} program?\n\n```{lang}\n{code}```"
    response = f"Trace the program.\n{explanation}\nAnswer: {ans}"
    return {"instruction": instruction, "response": response, "category": "code_output", "difficulty": difficulty}


# ---------------------------------------------------------------- write code
def _w_add(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Write a C function `int add(int a, int b)` that returns the sum of a and b.",
        "```c\nint add(int a, int b) {\n    return a + b;\n}\n```",
    )


def _w_max2(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Write a C function `int max2(int a, int b)` that returns the larger of a and b.",
        "```c\nint max2(int a, int b) {\n    if (a > b) return a;\n    return b;\n}\n```",
    )


def _w_abs(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Write a C function `int my_abs(int x)` that returns the absolute value of x.",
        "```c\nint my_abs(int x) {\n    if (x < 0) return -x;\n    return x;\n}\n```",
    )


def _w_sum_array(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Write a C function `int sum_array(int *a, int n)` that returns the sum of the n elements of array a.",
        "```c\nint sum_array(int *a, int n) {\n    int s = 0;\n    for (int i = 0; i < n; i++) {\n        s += a[i];\n    }\n    return s;\n}\n```",
    )


def _w_max_array(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Write a C function `int max_array(int *a, int n)` that returns the largest element of a non-empty array a of length n.",
        "```c\nint max_array(int *a, int n) {\n    int best = a[0];\n    for (int i = 1; i < n; i++) {\n        if (a[i] > best) best = a[i];\n    }\n    return best;\n}\n```",
    )


def _w_count_even(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Write a C function `int count_even(int *a, int n)` that returns how many elements of array a are even.",
        "```c\nint count_even(int *a, int n) {\n    int c = 0;\n    for (int i = 0; i < n; i++) {\n        if (a[i] % 2 == 0) c++;\n    }\n    return c;\n}\n```",
    )


def _w_factorial(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Write a C function `long long factorial(int n)` that returns n! for n >= 0 (with 0! = 1).",
        "```c\nlong long factorial(int n) {\n    long long r = 1;\n    for (int i = 2; i <= n; i++) {\n        r *= i;\n    }\n    return r;\n}\n```",
    )


def _w_swap(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Write a C function `void swap(int *a, int *b)` that swaps the integers pointed to by a and b.",
        "```c\nvoid swap(int *a, int *b) {\n    int t = *a;\n    *a = *b;\n    *b = t;\n}\n```",
    )


def _w_count_vowels(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Write a C function `int count_vowels(const char *s)` that returns the number of vowels (a, e, i, o, u in either case) in the string s.",
        "```c\nint count_vowels(const char *s) {\n    int c = 0;\n    for (int i = 0; s[i] != '\\0'; i++) {\n        char ch = s[i];\n        if (ch >= 'A' && ch <= 'Z') ch = ch - 'A' + 'a';\n        if (ch == 'a' || ch == 'e' || ch == 'i' || ch == 'o' || ch == 'u') c++;\n    }\n    return c;\n}\n```",
    )


def _w_reverse(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Write a C function `void reverse(char *s)` that reverses the string s in place.",
        "```c\n#include <string.h>\nvoid reverse(char *s) {\n    int i = 0, j = (int)strlen(s) - 1;\n    while (i < j) {\n        char t = s[i];\n        s[i] = s[j];\n        s[j] = t;\n        i++;\n        j--;\n    }\n}\n```",
    )


def _w_linear_search(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Write a C function `int find_index(int *a, int n, int target)` that returns the index of the first occurrence of target in array a, or -1 if it is not present.",
        "```c\nint find_index(int *a, int n, int target) {\n    for (int i = 0; i < n; i++) {\n        if (a[i] == target) return i;\n    }\n    return -1;\n}\n```",
    )


def _w_cpp_vector_sum(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Write a C++ function `int sum_vector(const std::vector<int>& v)` that returns the sum of the elements of v.",
        "```cpp\n#include <vector>\nint sum_vector(const std::vector<int>& v) {\n    int s = 0;\n    for (int x : v) s += x;\n    return s;\n}\n```",
    )


def _w_struct(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Define a C struct `Point` with integer fields `x` and `y`, and write a function `int manhattan(Point a, Point b)` that returns |a.x - b.x| + |a.y - b.y|.",
        "```c\ntypedef struct {\n    int x;\n    int y;\n} Point;\n\nint manhattan(Point a, Point b) {\n    int dx = a.x - b.x;\n    int dy = a.y - b.y;\n    if (dx < 0) dx = -dx;\n    if (dy < 0) dy = -dy;\n    return dx + dy;\n}\n```",
    )


def _w_bubble(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Write a C function `void sort_asc(int *a, int n)` that sorts the array a of length n in ascending order using bubble sort.",
        "```c\nvoid sort_asc(int *a, int n) {\n    for (int i = 0; i < n - 1; i++) {\n        for (int j = 0; j < n - 1 - i; j++) {\n            if (a[j] > a[j + 1]) {\n                int t = a[j];\n                a[j] = a[j + 1];\n                a[j + 1] = t;\n            }\n        }\n    }\n}\n```",
    )


def _w_malloc_sum(rng: random.Random, difficulty: str) -> Tuple[str, str]:
    return (
        "Write a C function `int read_and_sum(int n)` that allocates an array of n ints with malloc, reads n integers from stdin into it, frees the array, and returns their sum.",
        "```c\n#include <stdio.h>\n#include <stdlib.h>\nint read_and_sum(int n) {\n    int *a = malloc(n * sizeof(int));\n    if (a == NULL) return 0;\n    int s = 0;\n    for (int i = 0; i < n; i++) {\n        scanf(\"%d\", &a[i]);\n        s += a[i];\n    }\n    free(a);\n    return s;\n}\n```",
    )


_WRITE_EASY = [_w_add, _w_max2, _w_abs]
_WRITE_MEDIUM = [_w_sum_array, _w_max_array, _w_count_even, _w_factorial, _w_swap, _w_linear_search, _w_struct, _w_cpp_vector_sum]
_WRITE_HARD = [_w_count_vowels, _w_reverse, _w_bubble, _w_malloc_sum, _w_count_even, _w_reverse]


def _write_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    pool = {"easy": _WRITE_EASY, "medium": _WRITE_MEDIUM, "hard": _WRITE_HARD}[difficulty]
    fn = rng.choice(pool)
    instruction, response = fn(rng, difficulty)
    return {"instruction": instruction, "response": response, "category": "code_write", "difficulty": difficulty}


# ---------------------------------------------------------------- bug fixing
def _fix_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    bugs = [
        (
            "Find and fix the bug in this C program:\n\n```c\n#include <stdio.h>\nint main() {\n    int x = 5\n    printf(\"%d\\n\", x);\n    return 0;\n}\n```",
            "The statement `int x = 5` is missing its terminating semicolon.",
            "```c\n#include <stdio.h>\nint main() {\n    int x = 5;\n    printf(\"%d\\n\", x);\n    return 0;\n}\n```",
        ),
        (
            "Find and fix the bug in this C program:\n\n```c\n#include <stdio.h>\nint main() {\n    int a[5] = {1, 2, 3, 4, 5};\n    int s = 0;\n    for (int i = 0; i <= 5; i++) {\n        s += a[i];\n    }\n    printf(\"%d\\n\", s);\n    return 0;\n}\n```",
            "The loop condition `i <= 5` reads `a[5]`, which is out of bounds; valid indices are 0 to 4.",
            "```c\n#include <stdio.h>\nint main() {\n    int a[5] = {1, 2, 3, 4, 5};\n    int s = 0;\n    for (int i = 0; i < 5; i++) {\n        s += a[i];\n    }\n    printf(\"%d\\n\", s);\n    return 0;\n}\n```",
        ),
        (
            "Find and fix the bug in this C program:\n\n```c\n#include <stdio.h>\nint main() {\n    int x = 0;\n    scanf(\"%d\", x);\n    printf(\"%d\\n\", x);\n    return 0;\n}\n```",
            "`scanf` needs the address of x, so it must be `scanf(\"%d\", &x)`.",
            "```c\n#include <stdio.h>\nint main() {\n    int x = 0;\n    scanf(\"%d\", &x);\n    printf(\"%d\\n\", x);\n    return 0;\n}\n```",
        ),
        (
            "Find and fix the bug in this C program that should print whether x is even:\n\n```c\n#include <stdio.h>\nint main() {\n    int x = 8;\n    if (x % 2 = 0) {\n        printf(\"even\\n\");\n    } else {\n        printf(\"odd\\n\");\n    }\n    return 0;\n}\n```",
            "The comparison uses assignment `=` instead of equality `==`.",
            "```c\n#include <stdio.h>\nint main() {\n    int x = 8;\n    if (x % 2 == 0) {\n        printf(\"even\\n\");\n    } else {\n        printf(\"odd\\n\");\n    }\n    return 0;\n}\n```",
        ),
        (
            "Find and fix the bug in this C function:\n\n```c\nint sum_to(int n) {\n    int s = 0;\n    for (int i = 1; i <= n; i++) {\n        s += i;\n    }\n}\n```",
            "The function is declared to return `int` but has no `return` statement; it must return `s`.",
            "```c\nint sum_to(int n) {\n    int s = 0;\n    for (int i = 1; i <= n; i++) {\n        s += i;\n    }\n    return s;\n}\n```",
        ),
        (
            "Find and fix the bug in this C function that should swap two integers:\n\n```c\nvoid swap(int a, int b) {\n    int t = a;\n    a = b;\n    b = t;\n}\n```",
            "The parameters are passed by value, so the caller's variables are not changed. Pass pointers and swap `*a` and `*b`.",
            "```c\nvoid swap(int *a, int *b) {\n    int t = *a;\n    *a = *b;\n    *b = t;\n}\n```",
        ),
        (
            "Find and fix the bug in this C program:\n\n```c\n#include <stdio.h>\nint main() {\n    int a[3] = {1, 2, 3};\n    printf(\"%d\\n\", a[3]);\n    return 0;\n}\n```",
            "Indices of `int a[3]` are 0, 1, 2; `a[3]` is out of bounds. Print `a[2]` (the last element) instead.",
            "```c\n#include <stdio.h>\nint main() {\n    int a[3] = {1, 2, 3};\n    printf(\"%d\\n\", a[2]);\n    return 0;\n}\n```",
        ),
    ]
    instr, explanation, code = rng.choice(bugs)
    response = f"The bug: {explanation}\n\nFixed code:\n\n{code}"
    return {"instruction": instr, "response": response, "category": "code_fix", "difficulty": difficulty}


# ---------------------------------------------------------------- concepts
_CONCEPTS = [
    ("What does the unary `*` operator do when applied to a pointer `p`?",
     "It dereferences the pointer: `*p` gives the value stored at the memory address held in p. For example, if `int x = 5; int *p = &x;` then `*p` is 5."),
    ("What does the unary `&` operator do when applied to a variable `x`?",
     "It yields the address of x in memory: `&x` has type `int *` when x is an int. That address can be stored in a pointer, as in `int *p = &x;`."),
    ("What is the difference between `p->field` and `(*p).field` in C?",
     "They mean the same thing: both access a struct field through a pointer p. `p->field` is shorthand for `(*p).field`."),
    ("What is the difference between `malloc` and a local array in C?",
     "A local array lives on the stack and is freed automatically when the function returns. `malloc` allocates memory on the heap that stays alive until it is released with `free`, and its size can be chosen at run time."),
    ("What does `arr[i]` mean in C when `arr` is an array?",
     "It is equivalent to `*(arr + i)`: start at the address of the first element, move i elements forward, and dereference the result."),
    ("Why should you call `free` after `malloc` in C?",
     "`free` returns heap memory to the allocator so it can be reused. Without it the program leaks memory, which matters in long-running programs."),
    ("What is a pointer in C?",
     "A pointer is a variable that stores a memory address. Its type says what kind of object it points to, e.g. `int *p` points to an int."),
    ("What does `#include <stdio.h>` do in a C program?",
     "It tells the preprocessor to paste in the declarations of the standard input/output library, so functions such as `printf` and `scanf` can be used."),
    ("What is the difference between `=` and `==` in C?",
     "`=` assigns a value to a variable, while `==` compares two values for equality and produces 1 (true) or 0 (false)."),
    ("What does `const` after a parameter such as `const char *s` mean?",
     "It promises that the function will not modify the characters through s; the parameter is read-only."),
    ("What is a reference in C++ and how does it differ from a pointer?",
     "A reference (`int &r = x;`) is an alias for an existing object. It must be initialized, cannot be reseated to refer to another object, and is used like the object itself rather than with `*`."),
    ("What does `std::vector<int> v;` declare in C++?",
     "It declares a dynamic array of ints named v. Elements can be added with `v.push_back(x)`, the size is `v.size()`, and memory is managed automatically."),
    ("What is the output stream object `std::cout` used for in C++?",
     "It writes formatted output to the standard output. `std::cout << x << std::endl;` prints x and a newline."),
    ("What does `sizeof(int)` return?",
     "It returns the number of bytes used by an int on the target platform, as a value of type `size_t` (usually 4 bytes on modern systems)."),
    ("What is the difference between a `struct` and a `class` in C++?",
     "Both define a type with data members and member functions. In a `struct` members are public by default; in a `class` they are private by default."),
    ("What does `return 0;` at the end of `main` mean in C?",
     "It returns exit status 0 to the operating system, which conventionally means the program finished successfully."),
    ("How do you declare a pointer to an integer in C?",
     "Write `int *p;`. The star marks p as a pointer to int; it is initialized later with an address such as `p = &x;`."),
    ("What is a null pointer in C?",
     "A pointer that points to no object, written `NULL` (or `nullptr` in C++). Dereferencing it is an error; it is useful for marking 'no value'."),
    ("What does `argv[1]` mean in `int main(int argc, char *argv[])`?",
     "It is the first command-line argument as a C string. `argv[0]` is the program name and `argc` is the number of arguments including argv[0]."),
    ("What is the difference between `char s[] = \"hi\";` and `char *s = \"hi\";`?",
     "The array form copies the characters into a writable local array. The pointer form points to a string literal that must not be modified."),
]


def _concept_case(rng: random.Random, difficulty: str) -> Dict[str, str]:
    q, a = rng.choice(_CONCEPTS)
    return {"instruction": q, "response": a, "category": "code_concept", "difficulty": difficulty}


def generate(category: str, difficulty: str, rng: random.Random) -> Dict[str, str]:
    if difficulty not in DIFFICULTY:
        raise ValueError(f"unknown difficulty {difficulty!r}")
    if category == "code_output":
        return _output_case(rng, difficulty)
    if category == "code_write":
        return _write_case(rng, difficulty)
    if category == "code_fix":
        return _fix_case(rng, difficulty)
    if category == "code_concept":
        return _concept_case(rng, difficulty)
    raise ValueError(f"unknown category {category!r}")
