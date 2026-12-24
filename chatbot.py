import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_union

# Predefined Python knowledge base: (phrases separated by |, answer)
KNOWLEDGE = [
 ("python|python language", "Python is a high-level, interpreted programming language known for readable code."),
 ("variable|create a variable", "A variable is a name that refers to a value: `x = 10`."),
 ("data types|built-in types", "int, float, str, bool, list, tuple, set, dict and NoneType."),
 ("list|create list|add item to list|append", "A list is an ordered, changeable collection: `a = [1, 2]; a.append(3)`."),
 ("tuple|immutable sequence", "A tuple is an ordered collection that cannot be changed: `t = (1, 2)`."),
 ("dictionary|dict|key value pairs", "A dictionary stores key-value pairs: `d = {'name': 'Asha'}`."),
 ("set|unique values|remove duplicates", "A set holds unique, unordered items: `set([1, 1, 2])` gives `{1, 2}`."),
 ("string|reverse a string", "A string is immutable text. Reverse it with `s[::-1]`."),
 ("if else|conditional statement|elif", "`if x > 0: ... elif x == 0: ... else: ...` runs code based on conditions."),
 ("for loop|iterate|loop over", "A for loop goes through a sequence: `for i in range(5): print(i)`."),
 ("while loop", "A while loop repeats while a condition is true: `while n > 0: n -= 1`."),
 ("break continue pass", "`break` exits a loop, `continue` skips to the next round, `pass` does nothing."),
 ("function|define function|def", "Define a function with def: `def add(a, b): return a + b`."),
 ("lambda|anonymous function", "A lambda is a one-expression function: `square = lambda x: x * x`."),
 ("list comprehension", "A short way to build a list: `[x*x for x in range(5)]`."),
 ("class|object|object oriented|oop", "A class is a blueprint; an object is an instance of it."),
 ("init|constructor|self", "`__init__` sets up a new object, and `self` refers to that object."),
 ("inheritance|child class", "Inheritance lets a class reuse another: `class Puppy(Dog):`."),
 ("exception handling|try except|handle errors", "Put risky code in `try:` and handle the error in `except ValueError:`."),
 ("file handling|read file|write file", "`with open('f.txt') as f: data = f.read()`. Use mode 'w' to write."),
 ("module|import|package", "A module is a .py file you can import. A package is a folder of modules."),
 ("pip|install library|install package", "Run `python -m pip install name`."),
 ("user input|take input", "`name = input('Name: ')` returns a string."),
 ("decorator", "A decorator adds behaviour to a function, written as `@name` above it."),
 ("generator|yield", "A generator produces values one at a time using `yield`, saving memory."),
]

# Comparison answers
COMPARISONS = {
 ("list", "tuple"): """| Point | List | Tuple |
|---|---|---|
| Syntax | `[1, 2]` | `(1, 2)` |
| Changeable | Yes | No |
| Methods | Many | count, index |
| Use | Changing data | Fixed records |""",
 ("dict", "set"): """| Point | Dictionary | Set |
|---|---|---|
| Stores | Key-value pairs | Single values |
| Empty one | `{}` | `set()` |
| Access | By key | Check with `in` |
| Duplicates | No duplicate keys | No duplicates |""",
}

# Example programs
PROGRAMS = {
    "even odd": "n = int(input('Enter a number: '))\nprint('Even' if n % 2 == 0 else 'Odd')",
    "factorial": "n = int(input('Enter a number: '))\nif n < 0:\n    print('Not defined for negative numbers')\nelse:\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    print(result)",
    "fibonacci": "n = int(input('How many terms? '))\na, b = 0, 1\nfor _ in range(n):\n    print(a)\n    a, b = b, a + b",
    "prime": "n = int(input('Enter a number: '))\nprime = n > 1 and all(n % i for i in range(2, int(n ** 0.5) + 1))\nprint('Prime' if prime else 'Not prime')",
    "palindrome": "s = input('Enter text: ').lower()\nprint('Palindrome' if s == s[::-1] else 'Not a palindrome')",
    "reverse string": "s = input('Enter text: ')\nprint(s[::-1])",
}

FILLER = r"\b(what|whats|is|are|a|an|the|how|do|does|i|to|in|python|can|you|explain|me|define|tell|about|please|of|use|used)\b"
UNKNOWN = "Sorry, I don't have that in my knowledge base."

def clean(text):
    t = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return " ".join(re.sub(FILLER, " ", t).split()) or t.strip()

questions, answers = [], []
for phrases, answer in KNOWLEDGE:
    for p in phrases.split("|"):
        questions.append(clean(p))
        answers.append(answer)

vectorizer = make_union(
    TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"\w+"),
    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)),
)
matrix = vectorizer.fit_transform(questions)

def reply(question, threshold=0.35):
    """Returns (answer, confidence 0..1)."""
    q = question.lower()
    if re.search(r"\b(program|code)\b", q):
        for name, code in PROGRAMS.items():
            if all(word in q for word in name.split()):
                return f"```python\n{code}\n```", 1.0
        return "I don't have that program yet.", 0.0
    if re.search(r"\b(differences?|vs|versus|compare)\b", q):
        for (a, b), table in COMPARISONS.items():
            if re.search(rf"\b{a}", q) and re.search(rf"\b{b}", q):
                return table, 1.0
        return "I don't have that comparison yet.", 0.0
    scores = cosine_similarity(vectorizer.transform([clean(question)]), matrix)[0]
    best = scores.argmax()
    if scores[best] < threshold:
        return UNKNOWN, float(scores[best])
    return answers[best], float(scores[best])