import json, os
from pathlib import Path
from reward import NumericReward
from swift.plugin import orms

GROUP = int(os.environ.get("V8_GROUP", "8"))

class CountedNumericReward(NumericReward):
    def __call__(self, completions, solution, **kwargs):
        scores = super().__call__(completions, solution, **kwargs)
        if len(scores) % GROUP:
            raise ValueError(f"Expected complete groups of {GROUP} rollouts")
        n_equal = sum(len(set(scores[i:i + GROUP])) == 1 for i in range(0, len(scores), GROUP))
        with Path(os.environ["V8_COUNTS"]).open("a", encoding="utf-8") as f:
            f.write(json.dumps({"scored": len(scores), "same_reward_groups": n_equal, "groups": len(scores) // GROUP}) + "\n")
        return scores

orms["gsm_counted_numeric"] = CountedNumericReward
