from swift.plugin import ORM, orms

from verify import score


class NumericReward(ORM):
    shaped = False

    def __call__(self, completions, solution, **kwargs):
        return [
            score(completion, target, shaped=self.shaped)
            for completion, target in zip(completions, solution, strict=True)
        ]


class ShapedReward(NumericReward):
    shaped = True


orms["gsm_numeric"] = NumericReward
orms["gsm_shaped"] = ShapedReward
