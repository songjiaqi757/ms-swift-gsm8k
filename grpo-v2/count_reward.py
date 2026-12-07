import json
import os
from pathlib import Path

from reward import NumericReward
from swift.plugin import orms


class CountedNumericReward(NumericReward):
    def __call__(self, completions, solution, **kwargs):
        scores = super().__call__(completions, solution, **kwargs)
        if len(scores) % 4:
            raise ValueError("Expected complete groups of four rollouts")
        n_equal = sum(
            len(set(scores[i:i + 4])) == 1 for i in range(0, len(scores), 4)
        )
        with Path(os.environ["V2_REWARD_COUNTS"]).open("a", encoding="utf-8") as file:
            file.write(json.dumps({"scored": len(scores), "same_reward_groups": n_equal}) + "\n")
        return scores


orms["gsm_counted_numeric"] = CountedNumericReward
