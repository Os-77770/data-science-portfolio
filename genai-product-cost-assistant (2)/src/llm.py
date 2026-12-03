"""Local language model for the Product Cost Assistant.

The model is Phi-3-mini (3.8B parameters, int4 quantized), run locally
with onnxruntime-genai — no API key, no paid service, nothing leaves
the machine. It is used in two places: to write answers from the
retrieved passages (generation), and to choose which tool to call for a
question (routing). The model is resolved by name from the Hugging Face
cache, never by a hardcoded path; set LLM_MODEL_DIR to point at a local
copy, or LLM_MODEL to name a different model.

If the model cannot be loaded, the functions here raise RuntimeError
and the callers fall back to the extractive passages (qa.py) or the
keyword router (agent.py) instead of pretending a model answered.
"""

import os

LLM_MODEL = os.environ.get(
    "LLM_MODEL", "microsoft/Phi-3-mini-4k-instruct-onnx")
LLM_SUBDIR = "cpu_and_mobile/cpu-int4-rtn-block-32"

_model = None
_tokenizer = None


def _resolve_llm_model_dir():
    """Return the local directory holding the Phi-3-mini ONNX files."""
    env_dir = os.environ.get("LLM_MODEL_DIR")
    if env_dir:
        return env_dir
    from huggingface_hub import snapshot_download
    root = snapshot_download(
        repo_id=LLM_MODEL,
        allow_patterns=[LLM_SUBDIR + "/*"],
    )
    return os.path.join(root, LLM_SUBDIR)


def _get_model_and_tokenizer():
    global _model, _tokenizer
    if _model is None:
        import onnxruntime_genai as og
        _model = og.Model(_resolve_llm_model_dir())
        _tokenizer = og.Tokenizer(_model)
    return _model, _tokenizer


def is_available():
    """True if the language model loads. Used by callers to decide
    whether to use generation / LLM routing or fall back."""
    try:
        _get_model_and_tokenizer()
        return True
    except Exception:
        return False


def _chat_prompt(system, user):
    """Format a system + user turn in the Phi-3 chat format."""
    return ("<|system|>\n%s<|end|>\n<|user|>\n%s<|end|>\n<|assistant|>\n"
            % (system, user))


def generate(prompt, max_new_tokens=256):
    """Generate a completion for a raw prompt string. Returns only the
    newly generated text (the prompt is not included). Greedy decoding
    (temperature 0) so answers are deterministic."""
    import onnxruntime_genai as og
    model, tokenizer = _get_model_and_tokenizer()
    input_tokens = tokenizer.encode(prompt)
    params = og.GeneratorParams(model)
    params.set_search_options(
        max_length=len(input_tokens) + max_new_tokens,
        do_sample=False)
    generator = og.Generator(model, params)
    generator.append_tokens(input_tokens)
    while not generator.is_done():
        generator.generate_next_token()
    new_tokens = generator.get_sequence(0)[len(input_tokens):]
    text = tokenizer.decode(new_tokens)
    return text.strip()


def chat(system, user, max_new_tokens=256):
    """One system + user turn with the model. Returns the assistant's
    reply text."""
    return generate(_chat_prompt(system, user),
                    max_new_tokens=max_new_tokens)
