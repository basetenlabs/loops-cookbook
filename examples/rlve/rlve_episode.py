"""One cryptarithmetic problem per episode, scored 1 when the answer makes the sum hold."""

from cryptarithmetic import Cryptarithmetic, last_answer
from pydantic import BaseModel, ConfigDict

from loops_cookbook.episodes import Episode, Grading, Sampling, Task
from loops_cookbook.runtime import JsonValue

SUFFIX = "\n\nPut your final answer, in exactly that format, between <answer> and </answer>."


class Problem(BaseModel):
    """One problem: a difficulty level and the seed that generates it."""

    model_config = ConfigDict(extra="forbid")
    level: int
    seed: int


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RlveEpisode(Episode[Problem, Options]):
    def __init__(self, task: Task[Problem], options: Options) -> None:
        super().__init__(task, options)
        self.problem = Cryptarithmetic(task.value.level, task.value.seed)
        self.reply = ""
        self.cut_off = False

    async def run(self, sample: Sampling) -> dict[str, JsonValue]:
        conversation = sample.model.conversation()
        prompt = self.problem.prompt() + SUFFIX
        reply = await conversation.generate(messages=[{"role": "user", "content": prompt}])
        self.reply = reply.content or ""
        # A reply cut off at the generation limit still trains, and grade() scores it 0.
        # Training then pushes down replies that run too long.
        self.cut_off = reply.stop_reason == "length"
        return {
            "tokens": len(reply.sample.completion_ids),
            "cut_off": self.cut_off,
            # Whether the reply has an <answer> block for grade() to read. It reads the last one.
            "tagged": last_answer(self.reply) is not None,
        }

    async def grade(self, grading: Grading) -> float:
        if self.cut_off:
            return 0.0
        return float(self.problem.correct(self.reply))
