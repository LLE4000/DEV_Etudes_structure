# -*- coding: utf-8 -*-
"""L'outil (HORS SUITE) qui écrit les registres des gardes de classe des notes (lot DH, G1).

    python3.12 tests/outils_notes/ecrire_registres.py --premiere-fois [garde…]   # écrit le registre de l'état du code
    python3.12 tests/outils_notes/ecrire_registres.py --retirer [garde…]         # le fait RÉTRÉCIR : retire les entrées
                                                                                  # qui ne se reproduisent plus
    python3.12 tests/outils_notes/ecrire_registres.py --vider [garde…]           # le vide (la mutation « registre vidé »)

``--premiere-fois`` refuse d'écraser un registre qui existe : un registre ne s'écrit qu'une fois (sur le 38a8e33).
``--retirer`` n'ajoute jamais rien : une faute nouvelle reste une faute (la garde rougit). Une suite n'appelle jamais
cet outil."""
import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ICI))

from outils_notes import corpus as CO  # noqa: E402
from outils_notes import gardes as G  # noqa: E402
from outils_notes import registre as RG  # noqa: E402


def main():
    args = sys.argv[1:]
    mode = next((a for a in args if a.startswith("--")), None)
    noms = [a for a in args if not a.startswith("--")] or list(RG.GARDES)
    if mode not in ("--premiere-fois", "--retirer", "--vider"):
        print(__doc__)
        sys.exit(2)
    if mode == "--vider":
        for nom in noms:
            RG.ecrire(nom, [])
            print(f"{nom} : registre vidé")
        return
    m = CO.assurer()
    for nom in noms:
        fs, _docs = G.fautes(nom, m)
        actuelles = RG.entrees(fs)
        if mode == "--premiere-fois":
            if os.path.exists(RG.chemin(nom)) and RG.charger(nom):
                print(f"{nom} : le registre existe déjà ({len(RG.charger(nom))} entrées) — rien n'est écrit")
                continue
            RG.ecrire(nom, actuelles)
            print(f"{nom} : {len(actuelles)} entrées écrites")
        else:
            reg = RG.charger(nom)
            _nouvelles, disparues = RG.comparer(actuelles, reg)
            reste = list(reg)
            for c in disparues:
                for i, e in enumerate(reste):
                    if RG.cle(e) == c:
                        del reste[i]
                        break
            RG.ecrire(nom, reste)
            print(f"{nom} : {len(reg) - len(reste)} entrées retirées, {len(reste)} restent")


if __name__ == "__main__":
    main()
