"""contract.py — what a notebook is: seven parts, in order, each cell tagged with its part in cell metadata.

scaffold.py writes stubs from these names; validate.py gates against them. One place, so the two cannot drift.

    hook        one markdown cell: title block, the clinical question in two sentences, band, goal
    setup       one code cell: SEED, set_style, imports from shared/ and datasets/ (not one of the seven parts)
    explainer   one markdown cell: 🗣️ Plain · 💻 Developer · 🔬 Technical, once, for the method
    by-hand     one markdown cell + one code cell: the method on ≤ 10 patients, worked by hand and confirmed in code
    experiment  per manifest experiment: a "### Experiment N — <name>" heading, one code cell, one result cell
    failure     one code cell + one markdown cell: where the method breaks on this generator
    clinical    one markdown cell: Results · what a clinician would do differently · what they must not conclude ·
                retrospective and synthetic
    references  one markdown cell from refs:
    review      (optional, never the builder's) the reviewer's standing findings, verbatim and dated, appended by the
                loop after the last review round; always the last cell (G16). Written by scripts/review.py.
"""
from __future__ import annotations

PARTS = ("hook", "explainer", "by-hand", "experiment", "failure", "clinical", "references")
SETUP = "setup"
REVIEW = "review"
REVIEW_HEADING = "## Reviewer's findings"
TAGS = (PARTS[0], SETUP) + PARTS[1:] + (REVIEW,)  # every tag a cell may carry, in notebook order

REGISTERS = ("🗣️", "💻", "🔬")
CLINICAL_HEADINGS = ("Results", "What a clinician would do differently", "What they must not conclude",
                     "Retrospective and synthetic")

# The stub's placeholder sentences. A filled notebook contains none of them.
HOOK_Q = "_The clinical question, in two sentences:"
PLAIN = "_analogy a nurse follows first time; every term defined at first use_"
DEVELOPER = "_pseudocode, API, complexity, memory_"
TECHNICAL = "_notation, objective, assumptions_"
BY_HAND = "_The method on at most ten patients, worked by hand."
RESULT = "_What the output above shows — every number copied from it._"
FAILURE = "_Where the method broke, for which patients, and why — every number from the output above._"
CLIN_RESULTS = "_one bullet per experiment, numbers from the outputs_"
CLIN_DO = "_what a clinician would do differently, within the goal_"
CLIN_NOT = "_what they must not conclude — specific to this method and this dataset_"
CLIN_RETRO = "_this result is retrospective and synthetic; the bar for practice is prospective_"
PLACEHOLDERS = (HOOK_Q, PLAIN, DEVELOPER, TECHNICAL, BY_HAND, RESULT, FAILURE, CLIN_RESULTS, CLIN_DO, CLIN_NOT, CLIN_RETRO)


def part(cell) -> str | None:
    """The part tag a cell carries, or None."""
    tags = [t for t in cell.get("metadata", {}).get("tags", []) if t in TAGS]
    return tags[0] if len(tags) == 1 else None
