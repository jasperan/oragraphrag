"""Canonical descriptions used to seed the ontology axis vectors.

Each description is intentionally short and concrete so the embedding lands
in a stable region of the model's space. Changing these requires running
`oragraphrag init-db --rebuild` because the stored axis vectors will shift.

Ordering matters: ONTOLOGY_AXIS_NAMES is used directly by the reweighting
kernel (`retrieve.py`) to iterate axes in a fixed sequence.
"""

ONTOLOGY_AXIS_NAMES: tuple[str, ...] = (
    "causal",
    "taxonomic",
    "temporal",
    "definitional",
    "exemplification",
)

AXIS_DESCRIPTIONS: dict[str, str] = {
    "causal": (
        "X causes Y. X leads to Y. X is the reason for Y. "
        "X triggers Y. If X then Y. X produces Y."
    ),
    "taxonomic": (
        "X is a kind of Y. X is a type of Y. X is a subclass of Y. "
        "X belongs to category Y. X inherits from Y."
    ),
    "temporal": (
        "X happens before Y. X precedes Y. X was introduced in version Y. "
        "X was deprecated in version Y. X replaces Y."
    ),
    "definitional": (
        "X is defined as Y. X means Y. The definition of X is Y. "
        "X refers to Y. X stands for Y."
    ),
    "exemplification": (
        "X is an example of Y. X illustrates Y. For instance, X demonstrates Y. "
        "An instance of X is Y. X shows Y in practice."
    ),
}

# Short questions that ask for each kind of relation. The axis vectors are built from these,
# not from the descriptions: a query is a question, and it lands nearer to other questions
# than to statements such as "X is defined as Y". `scripts/eval_axes.py` measures both.
AXIS_QUESTIONS: dict[str, tuple[str, ...]] = {
    "causal": (
        "Why does this happen?",
        "What causes this error?",
        "What happens if this is turned on?",
        "What is the effect of that change?",
        "What leads to this failure?",
        "How does this affect performance?",
        "What does this result in?",
        "What makes it fail?",
    ),
    "taxonomic": (
        "What types of this exist?",
        "What kinds are there?",
        "Is this a kind of that?",
        "Which category does it belong to?",
        "What class or family is it part of?",
        "List the variants.",
        "Is it a subtype of something?",
        "How is it classified?",
    ),
    "temporal": (
        "When was this introduced?",
        "Which version added it?",
        "What came before it?",
        "Is it deprecated?",
        "What replaced it?",
        "What changed between versions?",
        "Which step comes first?",
        "Since when is it supported?",
    ),
    "definitional": (
        "What is this?",
        "What does it mean?",
        "Define this term.",
        "What does the acronym stand for?",
        "What does it refer to?",
        "Explain the concept.",
        "What is the definition?",
        "What is meant by this?",
    ),
    "exemplification": (
        "Give me an example.",
        "Show a sample.",
        "What does it look like in practice?",
        "Can you demonstrate it?",
        "Name a few instances.",
        "Illustrate it with a case.",
        "Provide a code example.",
        "For instance, how would this be used?",
    ),
}
