"""Relaxed comparison of two answers."""
import re


def words(text):
    return set(re.findall(r'\w+', str(text).lower())) - {'the', 'a', 'an'}


def same(a, b):
    """True when at least half of all the words are shared."""
    a, b = words(a), words(b)
    return bool(a | b) and len(a & b) * 2 >= len(a | b)
