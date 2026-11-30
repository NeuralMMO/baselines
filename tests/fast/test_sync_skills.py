from scripts.sync_skills import canonical_skills, parse_frontmatter, pointer_text, repo_root, sync


def test_canonical_skills_are_unique_and_described():
	skills = canonical_skills(repo_root())
	assert set(skills) == {"setup", "plan-change", "review-change", "ship"}
	assert all(description for _, description in skills.values())


def test_redirects_are_in_sync():
	assert sync(repo_root(), check=True) == 0


def test_pointer_names_the_canonical_file():
	text = pointer_text("ship", "Prepare a change for push")
	meta = parse_frontmatter(text)
	assert meta["name"] == "ship"
	assert ".agents/skills/ship/SKILL.md" in text
