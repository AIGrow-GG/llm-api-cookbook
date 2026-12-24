"""How wrong is counting characters? OpenAI's tokenizer against two rules of thumb.

pip install tiktoken && python measure.py        (downloads the tokenizer once)
"""

from pathlib import Path

import tiktoken

HERE = Path(__file__).parent
# One paragraph in three languages, then two files of this repository.
ENGLISH = (
    "Prompt caching cuts cost and waiting time. Put what never changes at the start, and what changes with "
    "every request at the end. If the cache is never read, check the start for a date, the name of the user "
    "or a random number."
)
CHINESE = (
    "提示缓存可以降低成本和延迟。请把不变的内容放在前面，把每次请求都会变化的内容放在后面。"
    "如果缓存没有命中，请检查前缀中是否有日期、用户名或者随机编号。"
)
ITALIAN = (
    "La cache dei prompt riduce i costi e l'attesa. Metti all'inizio quello che non cambia mai e in fondo "
    "quello che cambia a ogni richiesta. Se la cache non viene mai letta, controlla che all'inizio non ci "
    "siano una data, il nome dell'utente o un numero casuale."
)
SAMPLES = {
    "English": ENGLISH,
    "Italian": ITALIAN,
    "Chinese": CHINESE,
    "Python": (HERE / "count_tokens.py").read_text(),
    "JSON": (HERE.parent / "11-openai-to-anthropic" / "cases.json").read_text(),
}

if __name__ == "__main__":
    encoding = tiktoken.get_encoding("o200k_base")
    print(f"{'':10}{'tokens':>8}{'characters / 4':>16}{'bytes / 3':>12}")
    for name, text in SAMPLES.items():
        tokens = len(encoding.encode(text))
        by_character, by_byte = len(text) / 4 / tokens - 1, len(text.encode()) / 3 / tokens - 1
        print(f"{name:10}{tokens:>8}{round(by_character * 100):>+15}%{round(by_byte * 100):>+11}%")
