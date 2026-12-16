# -*- coding: utf-8 -*-
"""La GARDE DE CLASSE des TEXTES QUI SE TOUCHENT, SE CACHENT OU SE COUPENT dans les notes (lot DH, correction G1 du
16/12/2026 ; classe 1 de la demande du 15/12/2026 : « comprimée27,71 »).

Sur la lecture du PDF de chaque note du corpus (``tests/outils_notes/lecture_pdf.py`` : l'encre de chaque lettre lue
dans les polices du dépôt, sa visibilité sous la découpe, la ZONE de chaque texte — « dessin », « cartouche » —
déclarée par la source qui la peint et relevée au point d'écriture, ``ndc_pdf/releve_textes.py`` ; l'OCCULTATION par
ce qui est peint après), le juge ``tests/outils_notes/juge_dessins.py`` signale : l'encre commune à deux textes (plus
de 0,05 pt, un texte de dessin au moins) ; deux textes de DESSIN collés (côte à côte à moins d'1/6 de leur taille, l'un
sur l'autre à moins de 0,5 pt) ; deux autres textes qui se recouvrent de plus de 0,5 pt ; une lettre coupée par une
découpe ; une étiquette de dessin visible à moins de 85 % ; un texte posé sur le cartouche. Les dessins des notes du
garde-corps sont des zones marquées (le relevé des inventaires n'y voyait aucune zone).

Elle REMPLACE le contrôle « aucun chevauchement » de tests/test_note_a3.py (seuil de 0,8 pt sur des cadres rognés : il
laissait passer « r = 6 » qui cache 57 % de « dy = 2 », sur un de ses propres cas).

Elle prouve aussi que le RELEVÉ est INERTE : vingt notes de types différents, rendues relevé allumé et relevé éteint,
sont identiques à l'octet (``tests/outils_notes/inerte.py``).

Le REGISTRE (``tests/donnees/registres/textes_dessins.json``) garde les fautes du 38a8e33, chacune marquée de sa
correction (K1.1 profil, K1.2 cornière, K1.3 soudures, K1.4 assemblages, K1.5 garde-corps ; « hors plan » : plancher,
dalle, sections, fondations de grue, bois — à planifier). La garde ROUGIT sur une faute absente du registre ET sur une
entrée qui ne se reproduit plus.

Mesuré le 16/12/2026 (registre vidé, la garde rougit sur 38a8e33) : 1 017 fautes dans 555 documents. Mutation jouée
dans une copie : chaque texte des schémas (``rapport._peindre_prim``) peint une seconde fois, décalé de 0,3 de sa
taille → ROUGE (1 396 fautes dans 36 notes propres) ; le même clone dans ``ndc_pdf/svg._texte`` ne touche aucun
schéma A3 (vert). Inertie mesurée une fois contre 38a8e33 lui-même (``inerte.py --base``) : 31 notes de 9 sources,
identiques à l'octet sans crochet, crochets éteints et crochets allumés.

    /usr/bin/python3.12 tests/test_textes_dessins.py        (suite lente : le corpus, généré une fois par état du code)
"""
import json
import os
import subprocess
import sys
import tempfile

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "tests"))
os.chdir(RACINE)

from outils_notes import gardes as G  # noqa: E402

NOM = "textes_dessins"
OK, KO = [], []


def chk(nom, cond, info=""):
    (OK if cond else KO).append((nom, info))
    print(("  OK    " if cond else "  ECHEC ") + nom + (f"   [{str(info)[:1500]}]" if info and not cond else ""))


actuelles, registre, nouvelles, disparues, m = G.jouer(NOM, chk)
chk(f"aucun texte qui se touche, se cache ou se coupe hors du registre ({len(actuelles)} fautes, {len(registre)} entrées "
    "au registre)", not nouvelles, nouvelles[:15])
chk("chaque entrée du registre se reproduit encore (une faute corrigée sort du registre : il ne fait que rétrécir)",
    not disparues, disparues[:15])
G.bilan(NOM, actuelles, registre)

# le relevé est INERTE : relevé allumé ou éteint, les mêmes octets
with tempfile.TemporaryDirectory() as tmp:
    sorties = {}
    for mode in ("allume", "eteint"):
        sorties[mode] = os.path.join(tmp, mode + ".json")
        cmd = [sys.executable, os.path.join(RACINE, "tests", "outils_notes", "inerte.py"),
               os.path.join(m["dossier_rendus"], "entrees.pkl"), "20", sorties[mode]] + (["--eteint"] if mode == "eteint" else [])
        subprocess.run(cmd, cwd=RACINE, check=False, capture_output=True, env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
    a = json.load(open(sorties["allume"], encoding="utf-8")) if os.path.exists(sorties["allume"]) else {}
    b = json.load(open(sorties["eteint"], encoding="utf-8")) if os.path.exists(sorties["eteint"]) else {}
    differents = sorted(k for k in a if a.get(k) != b.get(k))
    genres = {k.split(":")[0] for k in a}
    chk(f"le relevé des textes est inerte : {len(a)} notes de {len(genres)} sources, rendues relevé allumé puis éteint, "
        "identiques à l'octet", a and a == b and len(a) >= 20 and not any(str(v).startswith("refus") for v in a.values()),
        differents[:5] or a)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
