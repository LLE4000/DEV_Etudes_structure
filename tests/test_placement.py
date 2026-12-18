# -*- coding: utf-8 -*-
"""LA RÈGLE DE PLACE LIBRE (``rdm/placement.py``, lot DH, K1.1) : ce qu'elle garantit, figé ici.

1. SES SEUILS sont ceux du JUGE des dessins des notes (``tests/outils_notes/juge_dessins.py``) : deux copies NOMMÉES —
   la règle et la mesure —, liées ici (une valeur changée d'un seul côté rougit).
2. SA RÈGLE, cas par cas : la boîte d'un texte (ses trois ancres, sa hauteur) ; deux textes côte à côte libres à 1/6 de la
   plus petite taille, pas en deçà ; l'un sur l'autre libres à 0,5 pt IMPRIMÉ, pas en deçà (l'échelle ``pt`` comptée) ; un
   recouvrement jamais ; deux boîtes en diagonale ne se gênent pas ; un obstacle sans texte se juge sur la taille du texte.
3. LE PLACEUR : le premier candidat libre est pris (et lui seul) ; sans place libre, un REFUS NOMMÉ, faux, qui dit ce qui
   gênait — et rien n'est pris.
4. SANS NUMPY : la règle tourne dans le navigateur ; elle se charge et place avec numpy, scipy et pandas INTERDITS
   (un sous-processus dont le chargeur les refuse) — et l'écriture des longueurs du moteur (``acier/barre/longueurs.py``).
5. LA BOÎTE CONTIENT L'ENCRE : sur la police des notes (Carlito), chaque glyphe d'un jeu de textes tient dans la boîte
   que la règle lui donne (le juge mesure l'encre : une place libre pour la règle l'est pour lui).

    /usr/bin/python3.12 tests/test_placement.py            (quelques secondes)
"""
import os
import subprocess
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
sys.path.insert(0, os.path.join(RACINE, "tests"))

from rdm import placement as PL  # noqa: E402

OK, KO = [], []


def chk(nom, vrai, info=""):
    (OK if vrai else KO).append((nom, info))
    print(("OK   " if vrai else "KO   ") + nom + ("" if vrai else f"  | {str(info)[:300]}"))


def larg(texte, taille, gras=False):
    """Une mesure de test : 0,5 du corps par caractère."""
    return 0.5 * taille * len(texte)


# ---------------------------------------------------------------- 1. les seuils : deux copies nommées, liées
print("== 1. les seuils de la règle et ceux du juge")
from outils_notes import juge_dessins as JD  # noqa: E402

chk("COTE_A_COTE de la règle = celui du juge (1/6 de la plus petite taille)", PL.COTE_A_COTE == JD.COTE_A_COTE == 1.0 / 6.0,
    (PL.COTE_A_COTE, JD.COTE_A_COTE))
chk("DESSUS de la règle = celui du juge (0,5 pt imprimé)", PL.DESSUS == JD.DESSUS == 0.5, (PL.DESSUS, JD.DESSUS))

# ---------------------------------------------------------------- 2. la règle
print("== 2. la règle, cas par cas")
b = PL.boite(100.0, 50.0, "abcd", 10.0, "start", larg)
chk("la boîte d'un texte : « start » à droite du point, sa hauteur de 0,85 du corps au-dessus de la ligne de base à 0,25 dessous",
    b == PL.Boite(100.0, 50.0 - 8.5, 120.0, 52.5), b)
chk("… « middle » centrée, « end » à gauche",
    PL.boite(100.0, 50.0, "abcd", 10.0, "middle", larg).x0 == 90.0 and PL.boite(100.0, 50.0, "abcd", 10.0, "end", larg).x1 == 100.0)
try:
    PL.boite(0, 0, "a", 10.0, "gauche", larg)
    mauvaise = None
except ValueError as err:
    mauvaise = str(err)
chk("… une ancre inconnue est refusée, nommée", mauvaise is not None and "gauche" in mauvaise, mauvaise)

A = PL.Boite(0.0, 0.0, 10.0, 10.0)
seuil = PL.COTE_A_COTE * 6.0                                  # (deux tailles, 6 et 9 : la plus petite compte)
juste = PL.Boite(10.0 + seuil, 2.0, 20.0, 8.0)
court = PL.Boite(10.0 + seuil * 0.99, 2.0, 20.0, 8.0)
chk("côte à côte : libre à 1/6 de la plus petite taille, gênant en deçà", not PL.gene(juste, 9.0, A, 6.0) and PL.gene(court, 9.0, A, 6.0),
    (PL.gene(juste, 9.0, A, 6.0), PL.gene(court, 9.0, A, 6.0)))
dessous = PL.Boite(2.0, 10.0 + 0.5, 8.0, 20.0)
pres = PL.Boite(2.0, 10.0 + 0.49, 8.0, 20.0)
chk("l'un sur l'autre : libre à 0,5 pt imprimé (pt = 1), gênant en deçà", not PL.gene(dessous, 6.0, A, 6.0) and PL.gene(pres, 6.0, A, 6.0))
chk("… l'échelle compte : un dessin imprimé à 0,5 pt par unité veut 1 unité (0,6 gêne), à 2 pt par unité 0,25 (0,3 ne gêne pas)",
    PL.gene(PL.Boite(2.0, 10.6, 8.0, 20.0), 6.0, A, 6.0, pt=0.5) and not PL.gene(PL.Boite(2.0, 10.3, 8.0, 20.0), 6.0, A, 6.0, pt=2.0))
chk("un recouvrement gêne toujours, même d'un rien", PL.gene(PL.Boite(9.99, 9.99, 30.0, 30.0), 6.0, A, 6.0))
chk("deux boîtes en diagonale (ni face à face en hauteur, ni en largeur) ne se gênent pas, même proches",
    not PL.gene(PL.Boite(10.01, 10.01, 20.0, 20.0), 6.0, A, 6.0))
chk("un obstacle sans texte (taille 0) : l'écart côte à côte se juge sur la taille du texte",
    PL.gene(PL.Boite(10.0 + PL.COTE_A_COTE * 12.0 * 0.99, 2.0, 30.0, 8.0), 12.0, A, 0.0)
    and not PL.gene(PL.Boite(10.0 + PL.COTE_A_COTE * 12.0, 2.0, 30.0, 8.0), 12.0, A, 0.0))
chk("ecarts : (côte à côte, None) face à face en hauteur ; (None, dessus) face à face en largeur ; (None, None) en diagonale",
    PL.ecarts(A, juste) == (seuil, None) and PL.ecarts(A, dessous) == (None, 0.5) and PL.ecarts(A, PL.Boite(11, 11, 12, 12)) == (None, None))

# ---------------------------------------------------------------- 3. le placeur
print("== 3. le placeur : le premier candidat libre, sinon un refus nommé")
P = PL.Placeur(larg)
p1 = P.placer("comprimée", 6.0, [(0.0, 20.0, "start")])
p2 = P.placer("27,71", 8.0, [(27.0 + 0.2, 20.0, "start"), (27.0 + 0.2, 20.0 + 9.5, "start")])
chk("« comprimée » posée ; « 27,71 » collé à sa droite (0,2 d'écart, sous 1/6 × 6 = 1) : refusé là, posé sur la ligne de plus",
    bool(p1) and bool(p2) and p2.y == 29.5 and len(P.pris) == 2, (p1, p2))
p3 = P.placer("x", 6.0, [(1.0, 20.0, "start"), (28.0, 29.5, "start")])
chk("aucun candidat libre : un REFUS, faux, qui nomme le texte et ce qui le gênait — et rien n'est pris",
    not p3 and isinstance(p3, PL.Refus) and "« x »" in p3.raison and "« comprimée »" in p3.raison and "« 27,71 »" in p3.raison
    and len(p3.essais) == 2 and len(P.pris) == 2, (p3.raison if not p3 else p3))
P.occuper(PL.Boite(50.0, 0.0, 60.0, 40.0))
p4 = P.placer("y", 6.0, [(52.0, 20.0, "start")])
chk("une place occupée hors de la règle (un trait, un fond) compte : refusé, « un obstacle »", not p4 and "un obstacle" in p4.raison,
    getattr(p4, "raison", p4))
chk("le refus sans candidat dit qu'il n'y en avait pas", "aucun candidat" in PL.Refus("z", 6.0).raison, PL.Refus("z", 6.0).raison)

# ---------------------------------------------------------------- 4. sans numpy
print("== 4. sans numpy, scipy ni pandas")
SONDE = r"""
import sys, importlib.abc
class Refus(importlib.abc.MetaPathFinder):
    def find_spec(self, nom, chemin, cible=None):
        if nom.split(".")[0] in ("numpy", "scipy", "pandas"):
            raise ImportError("interdit : " + nom)
        return None
sys.meta_path.insert(0, Refus())
sys.path.insert(0, sys.argv[1])
from rdm import placement as PL
P = PL.Placeur(lambda t, f, g: 0.5 * f * len(t))
assert P.placer("a", 6.0, [(0.0, 0.0, "start")])
from acier.barre import longueurs as LG
assert LG.metres(6.125) == "6,125"
print("sans numpy : OK")
"""
r = subprocess.run([sys.executable, "-c", SONDE, RACINE], capture_output=True, text=True, timeout=120)
chk("la règle se charge et place, et l'écriture des longueurs du moteur (acier/barre/longueurs.py, l'autre fichier neuf de "
    "l'étape) se charge et écrit, numpy, scipy et pandas INTERDITS (les dessins du choix de profilé, eux, chargent déjà numpy "
    "par acier/profiles/familles.py : rien de neuf)", r.returncode == 0 and "sans numpy : OK" in r.stdout, (r.stdout[-300:], r.stderr[-600:]))

# ---------------------------------------------------------------- 5. la boîte contient l'encre (la police des notes)
print("== 5. la boîte de la règle contient l'encre de ses lettres (Carlito, et la police de secours des glyphes absents)")
from fontTools.pens.boundsPen import BoundsPen  # noqa: E402
from fontTools.ttLib import TTFont  # noqa: E402

from ndc_pdf import fonts as FT  # noqa: E402
from ndc_pdf.svg import POLICE, POLICE_GRAS, largeur_texte  # noqa: E402

FT.register_all()
_GLYPHES = {}


def encre(police, ch):
    """La boîte d'encre du glyphe de ``ch`` dans ``police`` (en cadratins, y vers le haut) ; None : sans encre."""
    if police not in _GLYPHES:
        t = TTFont(os.path.join(FT.FONT_DIR, FT.FONTS[police]), lazy=True)
        _GLYPHES[police] = (t.getBestCmap(), t.getGlyphSet(), t["head"].unitsPerEm)
    cmap, gs, upem = _GLYPHES[police]
    bp = BoundsPen(gs)
    gs[cmap[ord(ch)]].draw(bp)
    return None if bp.bounds is None else tuple(v / upem for v in bp.bounds)


# (l'encre de chaque lettre comme le PDF la pose : les bornes de son glyphe, dans la police que le kit choisit — Carlito, ou
#  sa police de secours pour un glyphe absent —, à la somme des chasses des lettres qui la précèdent)
TEXTES = ["Évidement", "comprimée", "tendue", "27,71", "σadm,d = 95,26", "σadm/√3 = 54,99", "fy/γM0", "L1 = 6,125 m",
          "débord 0,125 m", "gÉjpqyÀÇ|()", "Permanentes", "NeigeToiture", "ABCDEFGHIJK0", "M (service)", "inclinée 30°",
          "Contrainte équivalente", "N = 1 234,5 kN"]
hors = []
for gras in (False, True):
    police = POLICE_GRAS if gras else POLICE
    for t in TEXTES:
        b_ = PL.boite(0.0, 0.0, t, 20.0, "start", lambda tt, f, g=gras: largeur_texte(tt, f, g), gras)
        x = 0.0
        for frag, pol in FT.split_runs(t, police):
            for ch in frag:
                e = encre(pol, ch)
                if e is not None:
                    gx0, gy0, gx1, gy1 = (v * 20.0 for v in e)
                    boite_ = (x + gx0, -gy1, x + gx1, -gy0)                       # (y vers le bas, comme la boîte)
                    if (boite_[0] < b_.x0 - 1e-6 or boite_[2] > b_.x1 + 1e-6 or boite_[1] < b_.y0 - 1e-6
                            or boite_[3] > b_.y1 + 1e-6):
                        hors.append((t, ch, pol, [round(v, 2) for v in boite_], [round(v, 2) for v in (b_.x0, b_.y0, b_.x1, b_.y1)]))
                x += FT.string_width(ch, pol, 20.0)
chk(f"{len(TEXTES)} textes, droits et gras : l'encre de chaque lettre tient dans la boîte de la règle", not hors, hors[:4])

print(f"\nRÉSULTAT : {len(OK)} OK, {len(KO)} échec(s)")
for nom, info in KO:
    print("   -", nom, "|", str(info)[:300])
sys.exit(1 if KO else 0)
