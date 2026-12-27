"""Validate the small, repository-relative handoff without loading any run data."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT/"AGENTS.md"
STATUS = ROOT/"docs/research/HANDOFF.md"


def read(path):
    return path.read_text(encoding="utf8")


def check(ok, item):
    if not ok:
        raise ValueError(str(item))


def main():
    skills = sorted((ROOT/".agents/skills").glob("piers-*/SKILL.md"))
    check(skills and "AGENTS.md" in read(ROOT/"agent.md"), "Missing entry")
    links = 0
    for p in [ENTRY, STATUS, ROOT/"agent.md", *skills]:
        text = read(p)
        if p in skills:
            check(p.relative_to(ROOT).as_posix() in read(ENTRY), p)
            header = rf"^---\nname: {re.escape(p.parent.name)}\ndescription: [^\n]+\n---\n"
            check(re.match(header, text), p)
        for link in re.findall(r"\]\(([^ )]+)\)", text):
            if link.startswith(("https://","#")):
                continue
            target = (p.parent/link.split("#")[0]).resolve()
            check(target.is_relative_to(ROOT) and target.exists(), (p,link))
            links += 1
        for path in re.findall(r"python -B (scripts/[\w./-]+\.py)", text):
            check((ROOT/path).is_file(), path)
    count = sum(len(read(p)) for p in [ENTRY, STATUS, ROOT/".agents/skills/piers-i1/SKILL.md"])
    print(f"PASS {len(skills)} skills, {links} links, I1 entry + status + skill: {count} characters")


if __name__ == "__main__":
    main()
