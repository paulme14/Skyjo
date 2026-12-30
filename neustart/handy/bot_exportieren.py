"""Schreibt einen trainierten Tisch-Bot als bot.js für die Handyversion.
Start: python neustart/handy/bot_exportieren.py [BOT.npz]"""
import base64
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tisch_fitness import load_table_bot  # noqa: E402

path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "bots_trainiert" / "tisch_bot_sieg.npz"
text = base64.b64encode(load_table_bot(path).astype("<f4").tobytes()).decode()
(HERE / "bot.js").write_text(f"// {path.name}, 2945 Gewichte als float32, erzeugt von bot_exportieren.py\n"
                             f"const BOT = '{text}';\n"
                             "if (typeof module !== 'undefined') module.exports = BOT;\n")
