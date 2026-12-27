"""The instructions we give the LLM at every step. Edit the wording here and re-run."""
import json

from .schema import BugBatch, QualityCheck, RootCauseList


def _schema(model) -> str:
    return json.dumps(model.model_json_schema(), indent=2)


def _causes_text(root_causes: list[dict]) -> str:
    """The root causes as the LLM sees them (with their ids)."""
    return "\n".join(
        f"- {c['id']}: {c['name']} [{c['system']}] {c['description']} "
        f"Areas: {', '.join(c['affected_areas'])}. Symptoms: {'; '.join(c['typical_symptoms'])}."
        for c in root_causes)


def _plan_text(plan: list[list[str]]) -> str:
    """plan[i] = the persona of each report of bug i+1."""
    lines = []
    for i, personas in enumerate(plan, 1):
        voices = "; ".join(f"report {j}: {p}" for j, p in enumerate(personas, 1))
        lines.append(f"Bug {i}: {len(personas)} report{'s' if len(personas) > 1 else ''} ({voices})")
    return "\n".join(lines)


# ====================================================================== Step 1: root causes
ROOT_CAUSES_SYSTEM = f"""You are a senior QA engineer for video games. You read a description of a game and list
its likely ROOT CAUSES: underlying technical faults or weak spots in the game's systems, each of which
could produce SEVERAL DIFFERENT bugs that players would notice.

Rules:
- Ground every root cause in the description: the systems, features, modes and places it mentions.
  A generic system (saving, audio, input) is fine only if this game clearly has it.
- Each root cause must show up in several areas or as several different symptoms.
  "The door in level 2 is locked" is a bug, not a root cause.
- Root causes must be distinct: no two should explain the same bugs.
- Mix kinds: some tied to one system (audio, physics, saving), some tied to one place or mode
  (a level, a boss, online play), some tied to a condition (low memory, long sessions, a platform).
- affected_areas: places or features from THIS game. typical_symptoms: what a player sees, not code.

Answer with JSON only, matching this schema:
{_schema(RootCauseList)}"""


def root_cause_messages(game_description: str, count: int) -> list[dict]:
    return [{"role": "user", "content": f"Game description:\n{game_description}\n\n"
                                        f"List exactly {count} root causes."}]


# ====================================================================== Step 2: bugs
_BUG_RULES = """Rules for every bug:
- One bug = one concrete problem: one symptom, in one place, with one trigger. Two bugs in a batch must
  differ in symptom, place or trigger.
- Use places and features from the game description. Put some bugs in places where other root causes
  also show up, so the place alone is never enough to tell which cause is behind a bug.
- A bug with several reports = several different players describing the SAME bug in their own words.
- Reports are written by PLAYERS: only what they did and saw. A player cannot know the technical cause,
  so never name it or use developer words for it ("memory leak", "race condition", "streaming").
- Write each report in the voice given in the plan, and vary length and detail. Do not copy sentences
  between reports.
- structured: the report turned into fixed fields, using only what that report says.
  missing_info is always false. frequency: "once", "recurring", "always" or "unknown".
- evidence: one or two sentences a developer would write: how the cause leads to this symptom."""


def bug_system(game_description: str, root_causes: list[dict]) -> str:
    return f"""You create realistic bug data for testing a system that groups video game bugs by their root cause.

Game description:
{game_description}

The game's root causes (the truth, known only to the developers):
{_causes_text(root_causes)}

{_BUG_RULES}

Answer with JSON only, matching this schema:
{_schema(BugBatch)}"""


def single_cause_messages(cause: dict, plan: list[list[str]]) -> list[dict]:
    return [{"role": "user", "content":
             f"Write {len(plan)} different bugs caused by root cause {cause['id']} ({cause['name']}) alone.\n"
             f"Spread them over different affected areas and symptoms. A bug that another root cause on the "
             f"list would explain better does not belong here. root_causes = [\"{cause['id']}\"] for every bug.\n\n"
             f"Plan:\n{_plan_text(plan)}"}]


def multi_cause_messages(plan: list[list[str]]) -> list[dict]:
    return [{"role": "user", "content":
             f"Write {len(plan)} different bugs that are each caused by TWO root causes together: both are part "
             f"of why it happens (for example, an audio fault that only shows up in the level with the memory "
             f"problem). Choose pairs that really interact, and use different pairs. root_causes = the two ids. "
             f"evidence must say what each cause contributes.\n\nPlan:\n{_plan_text(plan)}"}]


def standalone_messages(plan: list[list[str]]) -> list[dict]:
    return [{"role": "user", "content":
             f"Write {len(plan)} different bugs in this game that NONE of the root causes would produce: isolated, "
             f"one-off mistakes (a wrong text, one misplaced object, one quest with a wrong reward, one broken "
             f"animation). They must not look like symptoms of any listed cause. root_causes = [] for every bug; "
             f"evidence = why no listed cause explains it.\n\nPlan:\n{_plan_text(plan)}"}]


# ====================================================================== Step 3: quality check
CHECK_SYSTEM = f"""You check synthetic bug data for a video game. You get the game's root causes, one bug with
the root causes it is labeled with, and the player reports about it. Answer three questions:

- cause_fits: could the labeled root cause(s) really produce this bug? If the bug is labeled with NO root
  cause, true only if none of the listed causes would produce it.
- reports_match_bug: does every report describe this same bug (same symptom, place and trigger)?
- reports_leak_cause: does any report name the technical cause, something a player could not know?

Be strict. Answer with JSON only, matching this schema:
{_schema(QualityCheck)}"""


def check_messages(root_causes: list[dict], bug: dict) -> list[dict]:
    labeled = ", ".join(bug["root_causes"]) or "none (standalone bug)"
    reports = "\n".join(f"{i}. {r['report']}" for i, r in enumerate(bug["reports"], 1))
    return [{"role": "user", "content":
             f"Root causes of the game:\n{_causes_text(root_causes)}\n\n"
             f"Bug: {bug['title']} (location: {bug['location'] or 'not given'})\n"
             f"Labeled root causes: {labeled}\nEvidence given: {bug['evidence']}\n\n"
             f"Player reports:\n{reports}"}]
