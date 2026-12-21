"""Battleship AI with an evading enemy ship.

Package layout
--------------
``config``      frozen Config dataclass (all parameters)
``geometry``    board/heading helpers + slow reference transitions
``transitions`` vectorised transition tables (numpy)
``enemies``     shared enemy action-probability function, belief propagation, radar
``game``        headless game engine (salvo, reveal, enemy move, radar)
``agents``      the nine syllabus-aligned firing agents
``match``       Match coordinator (game + agent + timing)
``metrics``     statistics (CI, Wilson interval, entropy)
``experiments`` multiprocessing experiment runner (headless)
``failure_analysis`` post-processing / failure analysis script
``plots``       matplotlib figures
``play``        console demo
``gui``         Tkinter GUI (imports no game logic of its own)
"""

from .config import BELIEF_AGENTS, ENEMIES, AGENTS, Config

__all__ = ["Config", "AGENTS", "ENEMIES", "BELIEF_AGENTS"]
__version__ = "1.0.0"
