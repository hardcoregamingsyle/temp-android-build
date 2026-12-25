"""Toughened practice AIs: the same cut-out AIs with an image reader that faint patterns hardly move.

tests/harden.py makes them (and says why): what still fools them tends to fool AIs they never
met. They are only ever practised on, never used as judges; the untouched originals judge.
A toughened AI exists only once its file is in models/weights/hard; its name ends in "_h".
The finders (u2netp.py, more_finders.py, people.py, crowd.py, other_finders.py) can be toughened the same way.
"""
from __future__ import annotations

from .base import WEIGHTS, load_state
from .crowd import KINDS as OTHER_FINDERS
from .efficient_sam import EfficientSam
from .efficientvit_sam import EfficientVitSam
from .mobile_sam import MobileSam
from .more_finders import KINDS as SUBJECT_FINDERS
from .other_finders import KINDS as LATER_FINDERS
from .people import KINDS as PEOPLE_FINDERS
from .sam2_tiny import Sam2Tiny

FOLDER = WEIGHTS / "hard"
FINDERS = {**SUBJECT_FINDERS, **PEOPLE_FINDERS, **OTHER_FINDERS, **LATER_FINDERS}
KINDS = {kind.name: kind for kind in (MobileSam, EfficientSam, Sam2Tiny, EfficientVitSam)}
MARK = "_h"


def _toughened(kind):
    class Hard(kind):
        name = kind.name + MARK
        toughened = FOLDER / f"{kind.name}.pt"  # (`file` is where some of them keep their original weights)

        def __init__(self, finder=None):
            super().__init__(finder)
            self.net.image_encoder.load_state_dict(load_state(self.toughened), strict=True)
            self.freeze()

    return Hard


def _toughened_finder(kind):
    class Hard(kind):
        name = kind.name + MARK
        toughened = FOLDER / f"{kind.name}.pt"

        def build(self):
            net, last = super().build()
            net.load_state_dict(load_state(self.toughened), strict=True)
            return net, last

    return Hard


def finder_team(names):
    """The named finders, ready to practise on; "u2net_h" is the toughened U2-Net."""
    known = {**FINDERS, **{kind.name: kind for kind in map(_toughened_finder, FINDERS.values()) if kind.toughened.is_file()}}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"unknown finder {unknown[0]}; here are: {', '.join(known)}")
    return [known[n]() for n in names]


def here():
    """The toughened AIs whose files are here: {name: class}."""
    made = [_toughened(kind) for kind in KINDS.values()]
    return {kind.name: kind for kind in made if kind.toughened.is_file()}


def plain_names(names):
    """The AIs behind a team, toughened or not, each once."""
    return list(dict.fromkeys(n.removesuffix(MARK) for n in names))
