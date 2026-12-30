"""Relaxed comparison of two answers."""
import re


def words(text):
    return set(re.findall(r'\w+', str(text).lower())) - {'the', 'a', 'an'}


def same(a, b):
    """True when at least half of all the words are shared."""
    a, b = words(a), words(b)
    return bool(a | b) and len(a & b) * 2 >= len(a | b)


def alike(a, b):
    """Matching names where one holds all words of the other: 'the glacier' and 'glacier', not 'dry season' and 'wet season'."""
    return same(a, b) and (words(a) <= words(b) or words(b) <= words(a))
