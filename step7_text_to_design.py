import json
import os
import re
import sys

import matplotlib.pyplot as plt

from step5_optimize import optimize
from step6_problem import SUPPORTS, ProblemSpec, boundary_conditions

CLAUDE_MODEL = "claude-sonnet-5-5"
OLLAMA_MODEL = "qwen2.5-coder:7b"

SYSTEM_PROMPT = f"""You convert an engineer's plain-English description of a 2D structural
design problem into a JSON specification for a topology optimizer.

Return ONLY one JSON object, no other text, with these keys:
- "name": short snake_case name
- "nelx", "nely": elements in x and y. Keep the requested aspect ratio. Default nely = 40, nelx <= 300.
- "volfrac": material fraction 0.05-0.9 ("40% material" -> 0.4). Default 0.4.
- "support": one of {SUPPORTS}
    left_edge = cantilever clamped on the left
    both_bottom_corners = bridge / simply supported beam
    mbb_symmetry = half MBB beam benchmark
- "loads": list of 1-4 objects {{"x", "y", "fx", "fy"}}. x, y are fractions of the domain
  (x=0 left, x=1 right, y=0 bottom, y=1 top). "fy": -1 = unit load pointing down.
- "rmin": 1.5 (use 2.5 if the user wants thicker members)

Never put a load on a fully supported edge. If something is not specified, use the defaults.

ALWAYS include at least one load. If the user gives no load position, use the standard one:
    left_edge -> {{"x": 1, "y": 0.5}}, both_bottom_corners -> {{"x": 0.5, "y": 1}},
    mbb_symmetry -> {{"x": 0, "y": 1}}, each with "fx": 0, "fy": -1.

Examples:
Input: "cantilever 2:1, 40% material"
Output: {{"name": "cantilever", "nelx": 80, "nely": 40, "volfrac": 0.4, "support": "left_edge",
         "loads": [{{"x": 1, "y": 0.5, "fx": 0, "fy": -1}}], "rmin": 1.5}}
Input: "MBB beam 3 by 1, 50% material"
Output: {{"name": "mbb_beam", "nelx": 120, "nely": 40, "volfrac": 0.5, "support": "mbb_symmetry",
         "loads": [{{"x": 0, "y": 1, "fx": 0, "fy": -1}}], "rmin": 1.5}}
Input: "bridge 3:1 with a load at the top middle, thick members"
Output: {{"name": "bridge", "nelx": 120, "nely": 40, "volfrac": 0.4, "support": "both_bottom_corners",
         "loads": [{{"x": 0.5, "y": 1, "fx": 0, "fy": -1}}], "rmin": 2.5}}"""


def extract_json(text):
    """The reply may contain extra text or ```json fences: take the {...} part."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1:
        raise ValueError(f"No JSON in LLM reply: {text[:200]}")
    return json.loads(text[start:end + 1])


def parse_with_ollama(prompt, model=OLLAMA_MODEL, max_attempts=3):
    """Local LLM. If its answer fails validation, send the error back so it can fix it."""
    import ollama
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}]
    for attempt in range(1, max_attempts + 1):
        reply = ollama.chat(model=model, messages=messages, format="json",
                            options={"temperature": 0})
        text = reply["message"]["content"]
        try:
            raw = extract_json(text)
            ProblemSpec.from_dict(raw)          # validate before accepting
            return raw
        except (ValueError, KeyError, TypeError) as err:
            print(f"Attempt {attempt} rejected: {err}")
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": f"That JSON is invalid: {err}. "
                                                     "Return the corrected JSON only."}]
    raise ValueError(f"The LLM gave no valid spec after {max_attempts} attempts")


def parse_with_claude(prompt):
    import anthropic
    client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY
    reply = client.messages.create(
        model=CLAUDE_MODEL, max_tokens=500, temperature=0,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return extract_json(reply.content[0].text)


def parse_offline(prompt):
    """Simple keyword rules, so the tool also works without any LLM."""
    t = prompt.lower()
    if "bridge" in t or "simply supported" in t:
        name, support, load = "bridge", "both_bottom_corners", (0.5, 1.0)
    elif "mbb" in t:
        name, support, load = "mbb_beam", "mbb_symmetry", (0.0, 1.0)
    else:
        name, support, load = "cantilever", "left_edge", (1.0, 0.5)
    if "bottom right" in t:
        load = (1.0, 0.0)
    elif "top right" in t:
        load = (1.0, 1.0)
    volfrac = 0.4
    m = re.search(r"(\d+)\s*%", t)
    if m:
        volfrac = int(m.group(1)) / 100
    return {"name": name, "nelx": 80, "nely": 40, "volfrac": volfrac,
            "support": support, "loads": [{"x": load[0], "y": load[1], "fx": 0.0, "fy": -1.0}]}


def fix_aspect_ratio(raw, prompt):
    """Arithmetic is done by code, not by the LLM: '3:1' or '3 by 1' -> nelx = 3 * nely."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?::|x|by)\s*(\d+(?:\.\d+)?)", prompt.lower())
    if m and float(m.group(2)) > 0:
        raw["nelx"] = round(float(m.group(1)) / float(m.group(2)) * int(raw["nely"]))
    return raw


if __name__ == "__main__":
    prompt = " ".join(sys.argv[1:]) or "cantilever beam, 2:1, load at the bottom right, 40% material"

    if os.environ.get("USE_OLLAMA"):
        raw, used = parse_with_ollama(prompt), f"Ollama ({OLLAMA_MODEL})"
    elif os.environ.get("ANTHROPIC_API_KEY"):
        raw, used = parse_with_claude(prompt), "Claude API"
    else:
        raw, used = parse_offline(prompt), "offline rules"
    raw = fix_aspect_ratio(raw, prompt)
    print(f"Parsed with {used}:")
    print(json.dumps(raw, indent=2))

    spec = ProblemSpec.from_dict(raw)       # validation: rejects bad LLM output
    fixed, f = boundary_conditions(spec)
    design, history = optimize(spec.nelx, spec.nely, spec.volfrac, fixed, f, rmin=spec.rmin)

    plt.imshow(design, cmap="gray_r", vmin=0, vmax=1)
    plt.title(f'"{prompt}"\ncompliance {history[-1]:.1f}', fontsize=9)
    plt.axis("off")
    plt.savefig(f"{spec.name}.png", dpi=150, bbox_inches="tight")
    print(f"Saved {spec.name}.png")