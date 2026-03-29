#!/usr/bin/env python3
"""String similarity metrics — Jaccard, cosine, Jaro-Winkler, Hamming."""
import sys, math
from collections import Counter

def hamming(a, b):
    if len(a) != len(b): raise ValueError("Strings must be equal length")
    return sum(c1 != c2 for c1, c2 in zip(a, b))

def jaccard(a, b):
    sa, sb = set(a.split()), set(b.split())
    if not sa and not sb: return 1.0
    return len(sa & sb) / len(sa | sb)

def cosine_sim(a, b):
    ca, cb = Counter(a.split()), Counter(b.split())
    keys = set(ca) | set(cb)
    dot = sum(ca.get(k, 0) * cb.get(k, 0) for k in keys)
    ma = math.sqrt(sum(v**2 for v in ca.values()))
    mb = math.sqrt(sum(v**2 for v in cb.values()))
    return dot / (ma * mb) if ma and mb else 0

def jaro(s1, s2):
    if s1 == s2: return 1.0
    l1, l2 = len(s1), len(s2)
    window = max(l1, l2) // 2 - 1
    if window < 0: window = 0
    m1, m2 = [False]*l1, [False]*l2
    matches = transpositions = 0
    for i in range(l1):
        lo, hi = max(0, i-window), min(l2, i+window+1)
        for j in range(lo, hi):
            if not m2[j] and s1[i] == s2[j]:
                m1[i] = m2[j] = True; matches += 1; break
    if matches == 0: return 0.0
    k = 0
    for i in range(l1):
        if m1[i]:
            while not m2[k]: k += 1
            if s1[i] != s2[k]: transpositions += 1
            k += 1
    return (matches/l1 + matches/l2 + (matches - transpositions/2)/matches) / 3

def jaro_winkler(s1, s2, p=0.1):
    j = jaro(s1, s2)
    prefix = 0
    for i in range(min(4, len(s1), len(s2))):
        if s1[i] == s2[i]: prefix += 1
        else: break
    return j + prefix * p * (1 - j)

def main():
    if len(sys.argv) < 2: print("Usage: string_metric.py <demo|test>"); return
    if sys.argv[1] == "test":
        assert hamming("karolin", "kathrin") == 3
        assert abs(jaccard("the cat sat", "the cat") - 2/3) < 0.01
        assert abs(cosine_sim("a b c", "a b c") - 1.0) < 0.01
        assert cosine_sim("a", "b") == 0
        assert abs(jaro("martha", "marhta") - 0.944) < 0.01
        assert jaro("abc", "abc") == 1.0
        assert jaro("", "") == 1.0
        jw = jaro_winkler("martha", "marhta")
        assert jw > jaro("martha", "marhta")  # winkler boost
        try: hamming("ab", "abc"); assert False
        except ValueError: pass
        print("All tests passed!")
    else:
        a, b = "hello world", "hello there"
        print(f"Jaccard: {jaccard(a,b):.3f}"); print(f"Cosine: {cosine_sim(a,b):.3f}")
        print(f"Jaro-Winkler: {jaro_winkler(a,b):.3f}")

if __name__ == "__main__": main()
