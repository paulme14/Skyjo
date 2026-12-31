"""Schreibt ein trainiertes Spaltennetz als bot.js für die Handyversion.
Start: python neustart/handy/bot_exportieren.py [BOT.npz]"""
import base64
import datetime
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tisch_fitness import load_table_bot  # noqa: E402
from voll_net import NEURONS_ALL  # noqa: E402

path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "bots_trainiert" / "tisch_bot_grossmeister.npz"
genome = load_table_bot(path)
if len(genome) not in NEURONS_ALL:
    sys.exit("Die App spielt nur mit einem Spaltennetz (spalten_evolution.py, schnell_training.py).")
text = base64.b64encode(genome.astype("<f4").tobytes()).decode()
(HERE / "bot.js").write_text(f"// {path.name}, {len(genome)} Gewichte als float32, erzeugt von bot_exportieren.py\n"
                             f"const BOT = '{text}';\n"
                             f"const BOTNAME = '{path.stem}', BOTSTAND = '{datetime.date.today():%d.%m.%Y}';\n"
                             "if (typeof module !== 'undefined') module.exports = BOT;\n")
