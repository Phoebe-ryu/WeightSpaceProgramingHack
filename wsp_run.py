import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_cell(ns, filename):
    path = ROOT / filename
    code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
    exec(code, ns)


def extract_python(text):
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip() + "\n"
    if "def edit_weights" in text:
        return text.strip() + "\n"
    raise RuntimeError(f"No Python code block found in LLM output:\n{text}")


def ask_llm(prompt):
    proc = subprocess.run(
        ["opencode", "run", "--format", "json"],
        input=prompt,
        text=True,
        capture_output=True,
        cwd=ROOT,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"opencode failed ({proc.returncode}):\n{proc.stderr}")

    chunks = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "text":
            part = event.get("part", {})
            if part.get("type") == "text":
                chunks.append(part.get("text", ""))

    text = "".join(chunks) or proc.stdout
    return extract_python(text)


def apply_llm_code(ns, code):
    exec(compile(code, "<edit_weights>", "exec"), ns)
    if not callable(ns.get("edit_weights")):
        raise RuntimeError("LLM output did not define edit_weights(model, target_id, h_vec, device)")


def main():
    parser = argparse.ArgumentParser(description="Run split wsp_step*.py cells in one shared namespace.")
    parser.add_argument("--iterations", type=int, default=1, help="Number of edit/eval iterations.")
    parser.add_argument(
        "--until-exact-match",
        action="store_true",
        help="Keep iterating until the generated output exactly matches desired_output.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=50,
        help="Maximum iterations when --until-exact-match is set.",
    )
    args = parser.parse_args()
    max_iterations = args.max_iterations if args.until_exact_match else args.iterations

    ns = {"__name__": "__main__", "__file__": str(ROOT / "wsp_run.py")}

    print("step1")
    run_cell(ns, "wsp_step1.py")

    for i in range(max_iterations):
        prompt = ns["prompt"] if i == 0 else ns["next_prompt"]

        print(f"step2:opencode (iteration {i + 1}/{max_iterations})", flush=True)
        code = ask_llm(prompt)
        print(code)
        apply_llm_code(ns, code)

        print("step4: apply edit_weights")
        run_cell(ns, "wsp_step4_init.py")

        print("step3: evaluate")
        run_cell(ns, "wsp_step3.py")

        if args.until_exact_match and ns.get("done"):
            print(f"exact match reached after {i + 1} iteration(s)")
            break
    else:
        if args.until_exact_match:
            print(f"reached max iterations ({max_iterations}) without an exact match")


if __name__ == "__main__":
    main()
