"""Alternative format with a fictional worked example and a verb-first schema."""

import sys
import extract
from evaluation_schema import PROPERTIES


def demonstrated(name, row):
    lines = []
    for i, prop in enumerate(PROPERTIES[row["family"]], 1):
        a, b, c = prop.split("|")
        lines.append(f"{i}: [{a}] {b} [{c}]")
    schema = "\n".join(lines)
    return extract.chat(
        name,
        f"""Read the passage and return a JSON array of [subject, relation ID, object] facts. Copy complete specific noun phrases exactly. Exclude guesses, denials and speculation. Use [] if none match.

Example passage: Strong coastal winds raised wave height. A tidal model was used to estimate peak water level.
Relations:
1: [weather condition] increases [variable]
2: [model] predicts or estimates [variable]
Answer: [["Strong coastal winds",1,"wave height"],["tidal model",2,"peak water level"]]

Passage: {row["text"]}
Relations:
{schema}
Return only the JSON array of facts supported by this passage.""",
    )


if __name__ == "__main__":
    extract.prompt = demonstrated
    extract.run(*sys.argv[1:])
