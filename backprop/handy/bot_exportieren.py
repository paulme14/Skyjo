"""Schreibt einen Bot als bot.js für die Handyversion.
Start: python backprop/handy/bot_exportieren.py BOT (Name aus backprop/bots/ oder Pfad)"""
import base64
import datetime
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from netz import GENOM, VOLL, lade  # noqa: E402

name = sys.argv[1]
genome = lade(name)
if len(genome) not in (GENOM, VOLL):
    sys.exit("Die App spielt nur mit einem vollen oder mehrstufigen Netz.")
text = base64.b64encode(genome.astype("<f4").tobytes()).decode()
(HERE / "bot.js").write_text(f"// {Path(name).stem}, {len(genome)} Gewichte als float32, erzeugt von bot_exportieren.py\n"
                             f"const BOT = '{text}';\n"
                             f"const BOTNAME = '{Path(name).stem}', BOTSTAND = '{datetime.date.today():%d.%m.%Y}';\n"
                             "if (typeof module !== 'undefined') module.exports = BOT;\n")
