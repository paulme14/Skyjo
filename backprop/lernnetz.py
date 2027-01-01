"""Das mehrstufige Netz in PyTorch und das Umrechnen in ein Genom für C und App."""
import numpy as np
import torch
from torch import nn

from netz import GENOM, NEURONEN, STUFE2, UNBENUTZT, VOLL, ZAHLEN

EINGABEN = 58


class Mehrstufig(nn.Module):
    """Eingabe (Z, 4, 58): vier Spalten. Ausgabe (Z,): erwarteter Punktabstand am Rundenende."""

    def __init__(self):
        super().__init__()
        self.spalte = nn.Linear(EINGABEN, NEURONEN)             # gleiche Gewichte für alle Spalten
        self.wert = nn.Linear(NEURONEN, 1, bias=False)          # Spaltenwert
        self.zahlen = nn.Linear(NEURONEN, ZAHLEN, bias=False)   # 8 Zahlen pro Spalte
        self.stufe2 = nn.Linear(ZAHLEN, STUFE2)
        self.korrektur = nn.Linear(STUFE2, 1, bias=False)
        self.nullpunkt = nn.Parameter(torch.zeros(1))           # verschiebt alles gleich, ändert keinen Zug

    def forward(self, x):
        h = torch.relu(self.spalte(x)).sum(dim=1)               # Neuronen über die vier Spalten addiert
        board = torch.relu(self.stufe2(self.zahlen(h)))
        return (self.wert(h) + self.korrektur(board) + self.nullpunkt).squeeze(1)

    def genom(self):
        """Die 4672 Gewichte in der Reihenfolge aus netz.py, ohne den Nullpunkt."""
        W1 = self.spalte.weight.detach().clone()
        W1[:, UNBENUTZT] = 0
        parts = [W1.T, self.spalte.bias, self.wert.weight, self.zahlen.weight.T,
                 self.stufe2.weight.T, self.stufe2.bias, self.korrektur.weight]
        return torch.cat([p.detach().reshape(-1) for p in parts]).numpy().astype(np.float32)

    def lade_genom(self, genome):
        """Umkehrung von `genom`, der Nullpunkt wird 0."""
        sizes = [EINGABEN * NEURONEN, NEURONEN, NEURONEN, NEURONEN * ZAHLEN, ZAHLEN * STUFE2, STUFE2, STUFE2]
        assert sum(sizes) == GENOM and sum(sizes[:3]) == VOLL
        W1, b1, W2, V, U, b2, u2 = torch.split(torch.tensor(np.asarray(genome, dtype=np.float32)), sizes)
        with torch.no_grad():
            self.spalte.weight.copy_(W1.reshape(EINGABEN, NEURONEN).T)
            self.spalte.bias.copy_(b1)
            self.wert.weight.copy_(W2[None])
            self.zahlen.weight.copy_(V.reshape(NEURONEN, ZAHLEN).T)
            self.stufe2.weight.copy_(U.reshape(ZAHLEN, STUFE2).T)
            self.stufe2.bias.copy_(b2)
            self.korrektur.weight.copy_(u2[None])
            self.nullpunkt.zero_()
        return self

    def skaliere(self, faktor, nullpunkt):
        """Ausgabe mal `faktor` plus `nullpunkt`. Ein positiver Faktor ändert keinen Zug."""
        with torch.no_grad():
            self.wert.weight.mul_(faktor)
            self.korrektur.weight.mul_(faktor)
            self.nullpunkt.mul_(faktor).add_(nullpunkt)
        return self
