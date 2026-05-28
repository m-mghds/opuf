# OPUF: Obfuscated Physically Unclonable Function
# Copyright (C) 2026 M_Mghds
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# any later version.


"""
OPUF simulation built on pypuf.

This module is written in the same importable style as the LP-PUF code:

    import numpy as np
    from opuf import OPUFv1

    opuf = OPUFv1(n=64, seed=321, m=4)
    challenges = np.random.choice([-1, 1], size=(1000, opuf.challenge_length))
    responses = opuf.eval(challenges)

The module does not execute experiments automatically when imported.
"""

import numpy as np
import pypuf.simulation
import pypuf.simulation.base
from pypuf.simulation.delay import InterposePUF


class OPUFSplitChallengeBlock(pypuf.simulation.base.Simulation):
    """
    Split an n-bit challenge into m consecutive partitions.

    Each partition is evaluated by one Arbiter PUF of length n//m. The block
    returns m response bits, one from each Arbiter PUF.
    """

    def __init__(self, n: int, seed: int, m: int, noisiness: float = 0):
        assert n > 0, f'n must be positive, got {n}'
        assert m > 0, f'm must be positive, got {m}'
        assert n % m == 0, f'n must be a multiple of m={m}, got n={n}'

        self.n = n
        self.m = m
        self.partition_length = n // m
        self.pufs = [
            pypuf.simulation.ArbiterPUF(
                n=self.partition_length,
                seed=self.seed(f'OPUFSplitChallengeBlock seed={seed} puf={i}'),
                transform=pypuf.simulation.ArbiterPUF.transform_id,
                noisiness=noisiness,
            )
            for i in range(m)
        ]

    @property
    def challenge_length(self) -> int:
        return self.n

    @property
    def response_length(self) -> int:
        return self.m

    def eval(self, challenges: np.ndarray) -> np.ndarray:
        assert challenges.ndim == 2, 'Challenges must be a 2D array with shape (N, n).'
        assert challenges.shape[1] == self.n, (
            f'Challenges must have length {self.n}, got {challenges.shape[1]}.'
        )

        num_challenges = challenges.shape[0]
        responses = np.empty(shape=(num_challenges, self.m))

        for i in range(self.m):
            start = i * self.partition_length
            end = start + self.partition_length
            responses[:, i] = self.pufs[i].eval(challenges[:, start:end])

        return responses


class OPUFObfuscatedInput(pypuf.simulation.base.Simulation):
    """
    OPUF obfuscated-input layer.

    This layer receives the original challenge together with the split-block
    output and forwards that combined vector to the multiplexer stage. This
    keeps the same behavior as the original better.py implementation while
    making the block importable and reusable.
    """

    def __init__(self, n1: int, n2: int):
        assert n1 > 0, f'n1 must be positive, got {n1}'
        assert n2 > 0, f'n2 must be positive, got {n2}'
        self.n1 = n1
        self.n2 = n2

    @property
    def challenge_length(self) -> int:
        return self.n1 + self.n2

    @property
    def response_length(self) -> int:
        return self.n1 + self.n2

    def eval(self, challenges: np.ndarray) -> np.ndarray:
        assert challenges.ndim == 2, 'Challenges must be a 2D array.'
        assert challenges.shape[1] == self.challenge_length, (
            f'Challenges must have length {self.challenge_length}, got {challenges.shape[1]}.'
        )
        return challenges


class OPUFMultiplexerPUF(pypuf.simulation.base.Simulation):
    """
    OPUF multiplexer layer.

    It uses InterposePUF instances as data signals and uses m select bits to
    choose one data signal. The select-index calculation intentionally follows
    the original better.py implementation using np.packbits and clipping.
    """

    def __init__(
        self,
        n: int,
        m: int,
        seed: int,
        noisiness: float = 0,
        data_signal_count: int = 16,
        k_down: int = 3,
        k_up: int = 3,
    ):
        assert n > 0, f'n must be positive, got {n}'
        assert m > 0, f'm must be positive, got {m}'
        assert data_signal_count > 0, (
            f'data_signal_count must be positive, got {data_signal_count}'
        )

        self.n = n
        self.m = m
        self.select_signal_length = m
        self.data_signal_count = data_signal_count
        self.data_signal_length = 1

        self.interpose_pufs = [
            InterposePUF(
                n=n,
                k_down=k_down,
                k_up=k_up,
                seed=self.seed(f'OPUFMultiplexerPUF seed={seed} path={i}'),
                noisiness=noisiness,
            )
            for i in range(data_signal_count)
        ]

    @property
    def challenge_length(self) -> int:
        return self.n + self.select_signal_length

    @property
    def response_length(self) -> int:
        return self.data_signal_length

    def eval(self, challenges: np.ndarray) -> np.ndarray:
        assert challenges.ndim == 2, 'Challenges must be a 2D array.'
        assert challenges.shape[1] == self.challenge_length, (
            f'Challenges must have length {self.challenge_length}, got {challenges.shape[1]}.'
        )

        # Data signals: one output from each InterposePUF path.
        data_signals = np.vstack([
            puf.eval(challenges[:, :self.n]).reshape(-1)
            for puf in self.interpose_pufs
        ]).T

        select_bits = challenges[:, self.n:self.n + self.select_signal_length]

        # Kept from the original better.py implementation by request.
        select_bits = select_bits.astype(int)
        select_index = np.packbits(select_bits, axis=1).squeeze()
        select_index = np.clip(select_index, 0, self.data_signal_count - 1)

        selected_output = data_signals[np.arange(len(challenges)), select_index]
        return selected_output


class OPUFv1(pypuf.simulation.base.Simulation):
    """
    Obfuscated PUF simulation.

    Architecture:
        1. OPUFSplitChallengeBlock: split n challenge bits into m partitions.
        2. OPUFObfuscatedInput: combine the original challenge and split output.
        3. OPUFMultiplexerPUF: use InterposePUF data paths and m select bits.

    The full OPUF takes n challenge bits and returns one response bit.
    """

    def __init__(
        self,
        n: int,
        seed: int,
        m: int = 4,
        noisiness_1: float = 0,
        noisiness_2: float = 0,
        data_signal_count: int = 16,
        k_down: int = 3,
        k_up: int = 3,
        debug: bool = False,
    ):
        super().__init__()
        assert n > 0, f'n must be positive, got {n}'
        assert m > 0, f'm must be positive, got {m}'
        assert n % m == 0, f'n must be a multiple of m={m}, got n={n}'

        self.n = n
        self.m = m
        self.seed_value = seed
        self.debug = debug

        self.layer = [
            OPUFSplitChallengeBlock(
                n=n,
                m=m,
                noisiness=noisiness_1,
                seed=self.seed(f'OPUFv1 seed={seed} layer=1'),
            ),
            OPUFObfuscatedInput(n1=n, n2=m),
            OPUFMultiplexerPUF(
                n=n + m,
                m=m,
                seed=self.seed(f'OPUFv1 seed={seed} layer=3'),
                noisiness=noisiness_2,
                data_signal_count=data_signal_count,
                k_down=k_down,
                k_up=k_up,
            ),
        ]

    @property
    def challenge_length(self) -> int:
        return self.layer[0].challenge_length

    @property
    def response_length(self) -> int:
        return self.layer[-1].response_length

    def eval(self, challenges: np.ndarray) -> np.ndarray:
        assert challenges.ndim == 2, 'Challenges must be a 2D array with shape (N, n).'
        assert challenges.shape[1] == self.challenge_length, (
            f'Challenges must have length {self.challenge_length}, got {challenges.shape[1]}.'
        )

        if self.debug:
            print('OPUF challenge:')
            print(challenges)

        split_output = self.layer[0].eval(challenges)
        obfuscated_output = self.layer[1].eval(
            np.concatenate((challenges, split_output), axis=1)
        )
        multiplexer_input = np.concatenate((obfuscated_output, split_output), axis=1)
        responses = self.layer[2].eval(multiplexer_input)
        return responses


# Backward-compatible alias in case old experiments used this class name.
# It still contains only OPUF naming and points to the cleaned OPUFv1 class.
OPUFv4WithObfuscatedInput = OPUFv1


__all__ = [
    'OPUFSplitChallengeBlock',
    'OPUFObfuscatedInput',
    'OPUFMultiplexerPUF',
    'OPUFv1',
    'OPUFv4WithObfuscatedInput',
]


if __name__ == '__main__':
    # Small example only. This code runs only when executing `python opuf.py`,
    # not when importing the module in experiments or notebooks.
    opuf = OPUFv1(n=32, seed=321, m=4)
    challenges = np.random.choice([-1, 1], size=(1, opuf.challenge_length))
    responses = opuf.eval(challenges)

    print('OPUF example')
    print('Challenges:')
    print(challenges)
    print('Responses:')
    print(responses)
