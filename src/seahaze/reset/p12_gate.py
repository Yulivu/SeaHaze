"""Enable uniqueness masks only after three complete 100-event self-checks."""


def require_three_passing_selfchecks(report):
    judges = report.get("selfcheck", {}).get("judges", {})
    for family in ("qwen", "gemma", "llama"):
        result = judges.get(family, {})
        judged, correct = result.get("judged"), result.get("correct")
        if (type(judged) is not int or judged != 100 or type(correct) is not int
                or not 95 <= correct <= 100):
            raise ValueError("P12 three-judge self-check gate not met")
