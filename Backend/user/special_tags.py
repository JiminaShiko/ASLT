"""Tree collection milestones shared by the profile and leaderboards."""

TAG_TIERS = (
    ("Seedling Patron", 1),
    ("Grove Guardian", 1),
    ("Forest Keeper", 3),
    ("Elder of the Grove", 3),
    ("Ancient Grove Keeper", 3),
)


def tag_milestones():
    milestones = []
    for name, levels in TAG_TIERS:
        for level in range(1, levels + 1):
            milestones.append({
                "name": name,
                "level": level if levels > 1 else 0,
                "trees": len(milestones) + 1,
            })
    return milestones


def earned_tag(claimed, fallback=""):
    if claimed > 0:
        milestones = tag_milestones()
        return milestones[min(claimed, len(milestones)) - 1]
    return {"name": fallback, "level": 0} if fallback else None
