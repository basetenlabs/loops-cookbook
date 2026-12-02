"""Cryptarithmetic problems, ported from RLVE-Gym's Cryptarithmetic environment.

The prompt, the generator and the check match RLVE-Gym at commit fe3c4d5:
https://github.com/Zhiyuan-Zeng/RLVE/tree/fe3c4d5/Gym/environments/cryptarithmetic
"""

# MIT License
#
# Copyright (c) 2025 Zhiyuan Zeng
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import random
import re

PROMPT = r"""Now consider a number system with base {N}, which uses digits d[0], d[1], ..., d[{N_minus_1}].
Each d[i] is a unique integer in the range [0, {N_minus_1}], but their actual values are unknown.

We define the number `d[i0]d[i1]...d[ik]` to represent the value `d[i0] * {N}^k + d[i1] * {N}^(k-1) + ... + d[ik] * {N}^0`,
where `d[i]` is the actual digit assigned to index `i`, and the number is visually written using the digits `d[i0]`, `d[i1]`, ..., `d[ik]`.

You are given the following equation in this unknown base-{N} digit system:
{addend_1}
+
{addend_2}
=
{sum_result}

Your task is to find one possible assignment of values (in decimal) for d[0], d[1], ..., d[{N_minus_1}] such that the equation holds true.

Output Format:
Your final answer should be a single line containing the decimal values of d[0], d[1], ..., d[{N_minus_1}], in order, separated by spaces.
Example: `{all_digits_in_order}` (do **NOT** include the backticks or quotes); this means d[0] = 0, d[1] = 1, ..., d[{N_minus_1}] = {N_minus_1}.
"""


def add(a: list[int], b: list[int], base: int) -> list[int]:
    """Add two numbers given as digit lists, least significant digit first."""
    total, carry = [], 0
    for i in range(max(len(a), len(b))):
        digit = (a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) + carry
        carry = digit // base
        total.append(digit % base)
    if carry:
        total.append(carry)
    return total


class Cryptarithmetic:
    """One addition in base N, with each digit written as d[i] and its value hidden."""

    def __init__(self, level: int, seed: int) -> None:
        # Level L is RLVE-Gym's L-th difficulty, at the hardest setting in its range.
        self.base = base = 3 + level
        length = max(base + 3, 2 * base)
        rng = random.Random(seed)
        # values[i] is the hidden value of d[i].
        self.values = list(range(base))
        rng.shuffle(self.values)
        self.index = {value: i for i, value in enumerate(self.values)}
        # The numbers are digit lists, least significant digit first, and none starts with 0.
        self.addend_1 = [rng.randint(0 if k < length - 1 else 1, base - 1) for k in range(length)]
        self.addend_2 = [rng.randint(0 if k < length - 1 else 1, base - 1) for k in range(length)]
        self.sum = add(self.addend_1, self.addend_2, base)

    def written(self, number: list[int]) -> str:
        return "".join(f"d[{self.index[digit]}]" for digit in reversed(number))

    def prompt(self) -> str:
        return PROMPT.format(
            N=self.base,
            N_minus_1=self.base - 1,
            addend_1=self.written(self.addend_1),
            addend_2=self.written(self.addend_2),
            sum_result=self.written(self.sum),
            all_digits_in_order=" ".join(str(i) for i in range(self.base)),
        )

    def correct(self, reply: str) -> bool:
        """Whether the reply's last <answer> block gives values that make the sum hold."""
        answer = last_answer(reply)
        if answer is None:
            return False
        try:
            values = [int(value) for value in answer.split()]
        except ValueError:
            return False
        if sorted(values) != list(range(self.base)):
            return False
        # Add the numbers with the answer's values, then compare the result digit by digit,
        # as d[i] indices, with the sum as written. A missing leading digit counts as 0.
        total = add(
            [values[self.index[digit]] for digit in self.addend_1],
            [values[self.index[digit]] for digit in self.addend_2],
            self.base,
        )
        expected = list(self.sum)
        if len(total) < len(expected):
            total.append(0)
        elif len(total) > len(expected):
            expected.append(0)
        answer_index = {value: i for i, value in enumerate(values)}
        return [answer_index[d] for d in total] == [self.index[d] for d in expected]


def last_answer(reply: str) -> str | None:
    """The text of the reply's last <answer> block, which is the one the check reads."""
    answers = re.findall(r"<answer>(.*?)</answer>", reply, re.DOTALL)
    return answers[-1] if answers else None
