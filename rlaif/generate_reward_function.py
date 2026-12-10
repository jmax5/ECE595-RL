import argparse
import json
import os
import sys
from pathlib import Path
from urllib.request import Request, urlopen

from filelock import FileLock
from griffe import Function, ParameterKind, visit

from python_rewards import KEYS, read_reward_function


MODEL = "gpt-5.6-luna"
PROMPT_DIR = os.path.join(os.path.dirname(__file__), "prompt")
PROMPT_FILES = {
    "Hopper-v5": "hopper.txt",
    "HalfCheetah-v5": "halfcheetah.txt",
    "Swimmer-v5": "swimmer.txt",
    "Walker2d-v5": "walker2d.txt",
}


def valid_reward_format(code, inputs, allowed):
    if not isinstance(code, str) or not isinstance(inputs, (list, tuple)):
        return False
    for field in inputs:
        if field not in allowed:
            return False
    try:
        module = visit("rewards", Path("rewards.py"), code)
    except (SyntaxError, ValueError):
        return False
    reward = module.members.get("reward")
    if not isinstance(reward, Function) or "async" in reward.labels:
        return False
    params = list(reward.parameters)
    if not params or params[0].kind not in (ParameterKind.positional_only, ParameterKind.positional_or_keyword):
        return False
    return not any(param.required for param in params[1:])


def ask_llm(prompt, env_id):
    # ask the LLM to generate a reward function based on the prompt
    prompt += ('\nReturn a JSON object with two fields: "input", a list of only the state fields '
               'your function reads, and "reward_function", the Python code defining reward(step). '
               'Use step["field_name"] to read each input. Omit comments and docstrings.')
    body = dict(model=MODEL, input=prompt, text={"format": {"type": "json_object"}},
                store=False, max_output_tokens=2048)
    request = Request("https://api.openai.com/v1/responses", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    text = ""
    for item in result["output"]:
        for part in item.get("content", []):
            if part.get("type") == "output_text":
                text += part["text"]
    try:
        record = json.loads(text)
        inputs = record["input"]
        code = record["reward_function"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    allowed = ["world_x_speed"] if env_id == "Swimmer-v5" else KEYS[env_id]
    if valid_reward_format(code, inputs, allowed):
        return {"input": inputs, "reward_function": code}
    return None


def generate(reward_function_path, count, env_id="Hopper-v5"):
    with open(os.path.join(PROMPT_DIR, PROMPT_FILES[env_id])) as file:
        prompt = file.read().strip()
    saved_fields = KEYS[env_id]
    if env_id == "Swimmer-v5":
        saved_fields = (*saved_fields, "world_x_speed")
    for n in range(1, count + 1):
        folder = Path(reward_function_path) / f"sample_{n:02}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "reward.json"
        with FileLock(folder / ".generate.lock"):
            try:
                _, inputs, code = read_reward_function(path, env_id)
                if valid_reward_format(code, inputs, saved_fields):
                    continue
            except (FileNotFoundError, ValueError, KeyError, TypeError):
                pass
            for attempt in range(1, 6):
                record = ask_llm(prompt, env_id)
                if record is None:
                    print(f"Sample {n}, attempt {attempt}/5: invalid reward function.", flush=True)
                    continue
                temporary = folder / "reward.tmp"
                temporary.write_text(json.dumps(record, indent=2))
                temporary.replace(path)
                print(f"Saved {path}", flush=True)
                break
            else:
                sys.exit(f"Sample {n} failed after 5 attempts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=PROMPT_FILES, default="Hopper-v5")
    parser.add_argument("--reward_function_path", required=True, type=Path)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    generate(args.reward_function_path, args.count, args.env)
