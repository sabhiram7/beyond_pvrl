"""Prompt formats per model (non-CoT whole-proof) and the turn from a model completion into Lean code."""
import re

PREFIX = "Complete the following Lean 4 code:\n\n```lean4\n"
GOEDEL_PREFIX = (
    "Complete the following Lean 4 code with explanatory comments preceding each line of code:\n\n```lean4\n"
)
CODE_BLOCK = re.compile(r"```lean4?\n(.*?)(?:```|$)", re.S)


def stp_prompt(header, statement):
    return PREFIX + header + statement.strip()


def goedel_prompt(header, statement):
    return GOEDEL_PREFIX + header + statement.strip()


def deepseek_v2_chat(header, statement):
    body = PREFIX + header + statement.strip() + "\n```"
    return [{"role": "user", "content": body}]


def cut_at_fence(text):
    return text.split("```")[0]


def continuation_to_code(statement, completion):
    return statement.strip() + cut_at_fence(completion)


def chat_answer_to_code(answer):
    blocks = CODE_BLOCK.findall(answer)
    return blocks[-1] if blocks else answer


def strip_header(code, header):
    return code.split(header, 1)[1] if header in code else code
