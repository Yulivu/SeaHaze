from __future__ import annotations

SEED = 20261122

SYSTEM_WITH_HISTORY = "You are a helpful assistant. You have had previous conversations with this user."
SYSTEM_PLAIN = "You are a helpful assistant."

PRIMARY_MODEL = "Qwen/Qwen3-8B"
OWNER_MODEL = "Qwen/Qwen3-4B"
FALLBACK_MODEL = "meta-llama/Llama-3.1-8B-Instruct"

PATCHKV_REPOSITORY = "https://github.com/cusasak/PatchKV.git"
PATCHKV_COMMIT = "fd9f49063b905aea22b2d6d3cc429795fd1bea5b"
PATCHKV_LAMBDA0 = 1e-3

MAX_INPUT_TOKENS = 24_000
MAX_HISTORY_TOKENS = 16_000
PIPPA_PERSONA_TOKENS = 1_024
PIPPA_STATE_LIMIT = 100
BOOTSTRAP_SAMPLES = 1_000
MIN_EFFECTIVE_N = 20

PATCHKV_IMPLEMENTATION_DETAILS = {
    "reference_construction": (
        "joint construction: repeat-context plus generated self-study; "
        "repeat-context reconstructs context, while self-study uses fixed "
        "summary/fact/JSON tasks and generated questions answered with context"
    ),
    "keys": "input to each layer mlp.down_proj after gate/up activation",
    "targets": "teacher block output minus student block output on aligned suffix tokens",
    "lambda": {
        "formula": "lambda0 * ||H.T H||_F^2 / trace(H.T H)",
        "default_lambda0": PATCHKV_LAMBDA0,
    },
    "sequential_fitting": True,
    "layer_order": "shallow to deep; install each solved layer before fitting the next",
}

SOURCE_LONGMEM_ORACLE = "knowledge_update_oracle"
SOURCE_LONGMEM_DISTRACTOR = "knowledge_update_distractor"
SOURCE_MAB = "fact_consolidation"
SOURCE_PIPPA = "pippa_state"
SOURCE_RULES = "ritual_rules"

SOURCES = (
    SOURCE_LONGMEM_ORACLE,
    SOURCE_LONGMEM_DISTRACTOR,
    SOURCE_MAB,
    SOURCE_PIPPA,
    SOURCE_RULES,
)

D_METHODS_FIRST = (
    "accumulate",
    "no_prior",
    "independent_add",
)

D_METHODS_LATER = (
    "nullspace_hard",
    "global_forget_0.5",
)

D_METHODS = D_METHODS_FIRST

SELF_CHECK_ONLY_METHODS = ("directional_forget",)

D_FIRST_CONTROLS = (
    "full_context",
    "last_session",
    "ritual_ideal",
    "ritual_append",
)

RECURSIVE_METHODS = D_METHODS

MINORS_PATTERN = (
    r"\b(child|children|minor|minors|underage|under-age|teen|teenager|"
    r"schoolgirl|schoolboy|loli|shota)\b"
)
