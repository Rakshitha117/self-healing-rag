
import re


def refine(chunks, keep=4):
    facts = []
    seen = set()

    for chunk in chunks:
        if not chunk.evidence:
            continue

        sentences = re.split(r"(?<=[.!?])\s+|\n+", chunk.text)

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence or len(sentence) <= 10:
                continue

            # Keep only sentences containing the verified evidence quote.
            if chunk.evidence.casefold() not in sentence.casefold():
                continue

            key = (sentence.casefold(), chunk.source)
            if key not in seen:
                facts.append((sentence, chunk.source))
                seen.add(key)

    return facts[:keep]
