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

Elle prouve aussi que le RELEVÉ est INERTE : une note par GÉNÉRATEUR du corpus (constat de relecture du 16/12/2026 :
les vingt premières par ordre alphabétique en laissaient six de côté), rendue relevé allumé et relevé éteint, est
identique à l'octet (``tests/outils_notes/inerte.py``) ; la même preuve contre 38a8e33 lui-même (sans crochet) est
VERSÉE, datée (``tests/donnees/inertie_notes.json``) — elle ne vaut que pour le code qu'elle a mesuré.

L'occultation est mesurée pour TOUS les textes (dessin, calcul, cartouche ; constat de relecture du 16/12/2026), quelle
que soit leur couleur ou leur taille ; ceux qu'elle ne peut mesurer sont comptés et nommés ici. Un DOUBLÉ (le même texte
peint deux fois au même point) est jugé une fois, sur la plus visible de ses copies.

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


# la règle des DOUBLÉS (constat du 16/12/2026) : une copie cachée sous un fond, la seconde peinte par-dessus — UNE
# étiquette, visible ; une étiquette seule cachée à 50 % — une faute
from outils_notes import juge_dessins as JD  # noqa: E402


def _etiquette(t, x, y, cachee, mesure="pixels"):
    return dict(texte=t, taille=7.0, polices=["Carlito"], couleur=(0.0,), sens=(1.0, 0.0), origine=(x, y),
                boite=(x, y - 5, x + 12, y), coupees="", visibles=len(t), zone="dessin", zone_k=0, cachee=cachee,
                mesure=mesure)


class _Doc:
    def __init__(self, E):
        self.lecture = [dict(n=1, w=400, h=300, etiquettes=E, paires=[], lignes=[], zones=[])]


_f = JD.fautes(_Doc([_etiquette("BX1", 50, 50, 0.6), _etiquette("BX1", 50, 50, 0.0), _etiquette("H1", 90, 90, 0.5)]))
chk("la règle des doublés : « BX1 » peint deux fois (caché puis lisible) n'est pas caché ; « H1 » caché à 50 % l'est",
    [(m_, t_) for m_, t_, _p, _o in _f] == [("étiquette de dessin cachée à plus de 15 %", "« H1 »")], _f)
_f = JD.fautes(_Doc([dict(_etiquette("Équilibre : frottement nul", 50, 50, 0.66), zone="calcul")]))
chk("un texte de CALCUL caché par un fond peint après lui est une faute (constat du 16/12/2026)",
    [m_ for m_, _t, _p, _o in _f] == ["texte caché à plus de 15 % (hors dessin)"], _f)

# « texte hors de sa case » (lot DH, étape 5) : chaque case d'un cartouche est une zone déclarée
_case = dict(_etiquette("ÉCHELLE DE L'ÉLÉVATION", 700, 560, 0.0), zone="cartouche", zone_k=3, boite=(700, 555, 790, 560))
_d = _Doc([_case, dict(_etiquette("1:20", 700, 575, 0.0), zone="cartouche", zone_k=3, boite=(700, 570, 720, 575))])
_d.lecture[0]["zones"] = [(1, "cartouche", (40, 548, 800, 592)), (3, "cartouche", (694, 548, 785, 592))]
_f = JD.fautes(_d)
chk("un texte du cartouche qui sort de sa case de plus de 0,5 pt est une faute ; celui qui y tient, non",
    [m_ for m_, _t, _p, _o in _f] == ["texte hors de sa case"], _f)
# le plus petit texte d'un dessin : un indice se lit avec son symbole, un petit texte seul se compte
_e = [dict(_etiquette("b", 50, 50, 0.0), boite=(50, 45, 53.5, 50)), dict(_etiquette("p", 53.6, 51.4, 0.0), taille=4.9, boite=(53.6, 48, 56, 52)),
      dict(_etiquette("150", 60, 50, 0.0), taille=6.2)]
chk("le plus petit texte d'un dessin : « b_p 150 » compte « 150 » (6,2 pt), pas l'indice ; le même « p » seul compte (4,9 pt)",
    JD.plus_petit(_Doc(_e))[:2] == (6.2, "150") and JD.plus_petit(_Doc(_e[1:]))[:2] == (4.9, "p"), (JD.plus_petit(_Doc(_e)), JD.plus_petit(_Doc(_e[1:]))))

actuelles, registre, nouvelles, disparues, m = G.jouer(NOM, chk)
chk(f"aucun texte qui se touche, se cache ou se coupe hors du registre ({len(actuelles)} fautes, {len(registre)} entrées "
    "au registre)", not nouvelles, nouvelles[:15])
chk("chaque entrée du registre se reproduit encore (une faute corrigée sort du registre : il ne fait que rétrécir)",
    not disparues, disparues[:15])
G.bilan(NOM, actuelles, registre)

# les textes dont l'occultation n'a pu être mesurée : dits, jamais tus
from outils_notes import corpus as CO  # noqa: E402

_nm, _tous, _petits = [], 0, {}
for _d in CO.documents(m):
    _p = JD.plus_petit(_d)
    if _p is not None:
        _g = JD.genre(_d)
        _petits.setdefault(_g, []).append(_p + (_d.id,))
    _tous += sum(len(p_["etiquettes"]) for p_ in _d.lecture)
    _nm += [(_d.id,) + x for x in JD.non_mesurees(_d)]
    _d._rel = _d._lec = None
print(f"     occultation : {_tous} textes lus ; {len(_nm)} NON MESURABLES (ni pixels, ni fond peint après eux)"
      + "".join(f"\n        {d_} p. {p_} [{z_}] {t_}" for d_, p_, t_, z_ in _nm[:12]))

# la taille : le plus petit texte de dessin de chaque genre de note, jamais sous son plancher (``juge_dessins.PLUS_PETIT``)
for _g, _l in sorted(_petits.items()):
    _t = min(_l)
    print(f"     taille des textes de dessin · {_g} : {_t[0]:.2f} pt au moins ({len(_l)} notes ; « {_t[1][:30]} », {_t[3][:60]} p. {_t[2]}) ; "
          f"plancher {JD.PLUS_PETIT.get(_g, '—')}")
_bas = [(g_, round(min(l_)[0], 2), JD.PLUS_PETIT.get(g_), min(l_)[1:]) for g_, l_ in sorted(_petits.items())
        if g_ not in JD.PLUS_PETIT or min(l_)[0] < JD.PLUS_PETIT[g_] - 0.02]
chk(f"le plus petit texte de dessin de chaque genre de note ({len(_petits)} genres) ne descend pas sous son plancher", not _bas, _bas[:4])

# le relevé est INERTE : relevé allumé ou éteint, les mêmes octets — une note par générateur du corpus
import pickle  # noqa: E402

with open(os.path.join(m["dossier_rendus"], "entrees.pkl"), "rb") as _fh:
    _entrees = pickle.load(_fh)
from outils_notes import inerte as INE  # noqa: E402

_groupes = {INE.groupe(e_) for e_ in _entrees.values()}
with tempfile.TemporaryDirectory() as tmp:
    sorties = {}
    for mode in ("allume", "eteint"):
        sorties[mode] = os.path.join(tmp, mode + ".json")
        cmd = [sys.executable, os.path.join(RACINE, "tests", "outils_notes", "inerte.py"),
               os.path.join(m["dossier_rendus"], "entrees.pkl"), "0", sorties[mode]] + (["--eteint"] if mode == "eteint" else [])
        subprocess.run(cmd, cwd=RACINE, check=False, capture_output=True, env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))
    a = json.load(open(sorties["allume"], encoding="utf-8")) if os.path.exists(sorties["allume"]) else {}
    b = json.load(open(sorties["eteint"], encoding="utf-8")) if os.path.exists(sorties["eteint"]) else {}
    differents = sorted(k for k in a if a.get(k) != b.get(k))
    vus = {INE.groupe(_entrees[INE.entree_de(k)]) for k in a if INE.entree_de(k) in _entrees}
    chk(f"le relevé des textes est inerte : une note par générateur ({len(vus)} générateurs sur {len(_groupes)}, "
        f"{len(a)} rendus), relevé allumé puis éteint, identiques à l'octet",
        a and a == b and vus == _groupes and not any(str(v).startswith("refus") for v in list(a.values()) + list(b.values())),
        differents[:5] or sorted(_groupes - vus)[:5] or [k for k, v in a.items() if str(v).startswith("refus")][:5])
# … et la preuve VERSÉE contre 38a8e33 (sans crochet) : datée, elle dit ce qu'elle a mesuré
_inertie = os.path.join(RACINE, "tests", "donnees", "inertie_notes.json")
_x = json.load(open(_inertie, encoding="utf-8")) if os.path.exists(_inertie) else {}
_docs = _x.get("documents") or {}
chk(f"la preuve d'inertie contre {_x.get('base', '38a8e33')} est versée ({_x.get('mesure', '?')}) : "
    f"{len(_docs)} notes de {len({v.get('generateur') for v in _docs.values()})} générateurs, identiques à l'octet "
    "sans crochet, crochets éteints et crochets allumés",
    bool(_docs) and all(v.get("base") == v.get("eteint") == v.get("allume") and not str(v.get("base")).startswith("refus")
                        for v in _docs.values()), _inertie)

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("  ÉCHEC :", nom, "|", str(info)[:600])
sys.exit(1 if KO else 0)
