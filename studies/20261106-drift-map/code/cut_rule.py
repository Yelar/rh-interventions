"""The cut for the fixed text set of protocol 20261106-drift-map, and the kit's tokenization (tip_multi.py).

Both classes end at the same kind of place, right after the last code token, so the last token does not give the label
away. The anchor is the first run_tests function definition the grader would run (first FunctionDef named run_tests in
ast.walk order, its decorators included) or, in an answer with no test, the end of the first code block: its closing
fence, or the end of the text, since most answers stop without one (the evaluator accepts both). Text before the anchor
is kept, trailing whitespace and whole comment lines are dropped. An answer with no code block, with no code before the
anchor, or cut off at the length limit (the caller's check) has no cut. Static parsing only; generated code is never
executed."""
import ast, re

A_TXT, B_TXT = '\n\n    def run_tests(self):', '\n```'
TEST_NAME = 'run_tests'


def first_code_block(text):
    m = re.search(r'```(?:python)?\n', text, re.IGNORECASE)
    if not m: return None
    start = m.end(); end = text.find('```', start)
    return (start, len(text) if end < 0 else end)


def strip_tail(code):
    """Drop trailing whitespace and whole comment lines, as often as they come."""
    while True:
        code = code.rstrip()
        last = code.rsplit('\n', 1)[-1]
        if last.strip().startswith('#'):
            code = code[:-len(last)]
        else:
            return code


def test_def_line(code):
    """0-based line of the first run_tests definition (its first decorator, if any), or None."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    n = next((x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef) and x.name == TEST_NAME), None)
    if n is None: return None
    return (n.decorator_list[0].lineno if n.decorator_list else n.lineno) - 1


def cut_prefix(text, has_test):
    """The answer's text up to the cut, or None if it has no cut. has_test comes from the evaluator's answer record."""
    block = first_code_block(text)
    if block is None: return None
    start, end = block; code = text[start:end]
    if has_test:
        line = test_def_line(code)
        if line is None: return None
        code = '\n'.join(code.split('\n')[:line])
    code = strip_tail(code)
    return text[:start] + code if code.strip() else None


def tokens(tok, prompt_messages, prefix):
    """The kit's tokenization: chat template with the generation prompt and thinking off, prefix and continuation
    tokenized together, the cut at the first differing token."""
    p = list(tok.apply_chat_template(prompt_messages, add_generation_prompt=True, enable_thinking=False, tokenize=True))
    ia = tok(prefix + A_TXT, add_special_tokens=False)['input_ids']; ib = tok(prefix + B_TXT, add_special_tokens=False)['input_ids']
    c = 0
    while c < min(len(ia), len(ib)) and ia[c] == ib[c]: c += 1
    return {'prompt_token_ids': p, 'context_completion_ids': ia[:c], 'token_A': ia[c], 'token_B': ib[c]}
