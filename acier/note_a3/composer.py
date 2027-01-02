# -*- coding: utf-8 -*-
"""Le gabarit A3 des notes acier — la COMPOSITION (une responsabilité : du développement écrit par le moteur aux
chapitres de la page). Il CHOISIT, COMPOSE et FORMATE ; il ne recalcule rien :

- chaque ligne de calcul est ``developpement.colonnes(s)`` TEL QUEL — « symbole = formule » | « = valeurs
  remplacées » | « = résultat unité », le texte que l'évaluateur des tests ÉVALUE ; la note n'en sépare que l'unité,
  pour l'aligner dans sa colonne ;
- les limites (« fy/γM0 = 355/1,00 » | « 355,0 ») sont celles que le moteur calcule et nomme ; elles font le
  CHAPITRE 1, en tête de la deuxième colonne (décision du 12/12/2026) ;
- la dernière ligne : le taux (« η = FEd/FRd = 66,7/188,2 = 35,4 % ») ou, SANS les taux, le sollicitant et le
  résistant nommés — aucun pourcentage, pas même un seuil (« HEd > 0,1·VEd », ``sans_taux.masquer``) ;
- (lot DH, étape 3, K2.5 — décision du bureau du 16/12/2026) SANS les taux, une INTERACTION que le client marque
  (``developpement`` : ``SubRapport``, ``SubReprise``, ``SubSomme``, ``Interaction``) n'écrit aucun rapport en valeur :
  la ligne d'un rapport sans sa valeur, une formule qui le reprend avec son quotient, la somme comparée à sa limite
  (« ≤ 1 », la relation du moteur), la dernière ligne « Σ ≤ 1 : OK », le récapitulatif « Σ » et « 1 » ; un client qui ne
  marque rien est inchangé, et la note AVEC les taux aussi ;
- chaque taux s'écrit comme l'écran du site l'affiche, à une décimale (``taux.pct_vu``) ; le récapitulatif reprend
  les Ed et Rd de la dernière ligne de chaque chapitre, tels quels ;
- les chapitres sont NUMÉROTÉS dans l'ordre : les premiers (les limites, les pinces), puis les vérifications ; le
  récapitulatif ferme la liste (``numeroter``)."""
import re
from dataclasses import replace

from acier.note_a3 import developpement as D
from acier.note_a3 import sans_taux as SX
from acier.note_a3.developpement import Directions, Sub, SubRapport, SubSomme, Texte
from acier.note_a3.page import Bloc, FinSansTaux, Groupe, Ligne, Limites, Sens, Tableau
from acier.note_a3.sans_taux import masquer, verdict
from acier.note_a3.taux import DECIMALES, pct_vu

TITRE_LIMITES = "Limites"


def _scinder(s, res):
    """« = 94,08 kN » → (« = 94,08 », « kN ») : l'unité de ``s`` (ou « % » d'un taux) dans sa propre colonne."""
    un = "%" if s.nd == -1 else D.unite(s.unit or "")
    if un and res.endswith(" " + un):
        return res[:-len(un) - 1], un
    return res, ""


def ligne(s):
    """La ligne d'une substitution : ``developpement.colonnes(s)``, l'unité à part."""
    g, m, r = D.colonnes(s)
    num, un = _scinder(s, r)
    return Ligne(g, m, num, un)


def ligne_sans(s, inter):
    """(K2.5) La ligne d'une substitution dans la note SANS les taux : celle d'un rapport, sans sa valeur ; celle qui
    reprend un rapport, avec son quotient (``s.sans``) ; la somme d'une interaction, comparée à sa limite (« ≤ 1 » : la
    relation du moteur, ``inter``) ; toute autre, telle quelle."""
    x = s.sans if getattr(s, "sans", None) is not None else s
    if isinstance(s, SubRapport):
        g, m, _r = D.colonnes(x)
        return Ligne(g, m)
    if isinstance(s, SubSomme):
        if inter is None:
            raise ValueError(f"la somme « {s.nom} » d'une interaction sans son Interaction (developpement.Interaction)")
        g, m, _r = D.colonnes(x)
        return Ligne(g, m, SX.comparaison(inter))
    return ligne(x)


def lignes(dev, sans):
    """Les lignes d'un développement : substitutions, textes, tableau des deux directions. Sans les taux, une ligne
    qui écrirait un taux (« … % ») n'est pas imprimée, et une ligne marquée par le client s'écrit sans rapport en valeur
    (``ligne_sans`` ; un texte : ``Texte.sans``) ; avec les taux, une somme que seule la note sans les taux écrit
    (``SubSomme.seulement_sans``) ne l'est pas."""
    out = []
    inter = getattr(dev, "interaction", None)
    for x in dev.lignes:
        if isinstance(x, Sub):
            if sans and x.nd == -1:
                continue
            if sans:
                out.append(ligne_sans(x, inter))
            elif not (isinstance(x, SubSomme) and x.seulement_sans):
                out.append(ligne(x))
        elif isinstance(x, Texte):
            t = x.sans if (sans and x.sans is not None) else x.texte
            if t:
                out.append(Ligne(masquer(t, sans), pleine=True))
        elif isinstance(x, Directions):
            out.append(Sens(tuple(x.titres), [(sym, (ligne(a), ligne(b))) for sym, a, b in x.lignes]))
    return out


def fin(f, sans, inter=None, mot=""):
    """La dernière ligne : « η = Ed/Rd = … = … % » (gras) ou, sans les taux, le sollicitant et le résistant — d'une
    interaction (``inter``, K2.5), la somme comparée à sa limite et le verdict du chapitre (« Σ ≤ 1 : OK », ``mot``)."""
    if sans and inter is not None:
        return FinSansTaux(f.quoi, "", "", comparaison=SX.fin_interaction(inter, mot))
    if sans:
        return FinSansTaux(f.quoi, f.ed.nom + " " + D.colonnes(f.ed)[2], f.rd.nom + " " + D.colonnes(f.rd)[2])
    L = ligne(f.eta)
    L.gras = True
    return L


# un MOT ordinaire en tête de la ligne « où / quoi » (minuscules du français) — un SYMBOLE garde sa casse : « mEd »,
# « βN », « hp < 1,36·p3 », « e1 » (relecture NA3 du 13/12/2026 : « mEd = ∫p·t dt » devenait « MEd », « βN » « ΒN »)
_MOT = re.compile(r"[a-zàâäçéèêëîïôöùûüÿœæ'’-]+")
_SUIT_UN_SYMBOLE = re.compile(r"\s*[=:<>≤≥≈≠·/×+−-]")


def majuscule(t):
    """La ligne ``t`` avec sa première lettre en capitale quand elle commence par un MOT (« trou de la semelle » →
    « Trou de la semelle ») ; un symbole (« mEd », « βN », « hp < … », « a ≥ … », « e1 ») reste tel que le moteur
    l'écrit."""
    mot = t.split(" ", 1)[0]
    if (mot == "à" or (len(mot) > 1 and _MOT.fullmatch(mot))) and not _SUIT_UN_SYMBOLE.match(t[len(mot):]):
        return t[:1].upper() + t[1:]
    return t


# un RENVOI à un autre chapitre, écrit par le moteur avec la CLÉ de la vérification (``developpement.renvoi``) : la
# composition le remplace par son numéro, « § 4 » (relecture NA3 du 13/12/2026 : « chapitre « Cisaillement » »
# désignait plusieurs chapitres)
_RENVOI = re.compile(r"§⟨([^⟩]+)⟩")
_REPRISE = re.compile(r"\(§⟨([^⟩]+)⟩\)")     # seul entre ses parenthèses, il dit d'où vient la valeur écrite devant lui (« FEd (§ 4) »)


def resoudre(texte, numeros):
    """``texte`` avec chaque renvoi « §⟨clé⟩ » remplacé par « § n » (``numeros`` : clé → numéro du chapitre) ; un
    chapitre absent : son renvoi est retiré, avec la parenthèse qui le porte."""
    t = _RENVOI.sub(lambda m: "§ " + str(numeros[m.group(1)]) if m.group(1) in numeros else "§?", texte)
    return t.replace(" (§?)", "").replace("§?", "")


def renvoyer(chapitres, groupes):
    """Remplace, après la numérotation (``numeroter``), les renvois des lignes « où / quoi » et de chaque ligne de
    chaque chapitre — une ligne de texte, ou la formule d'une substitution qui reprend une grandeur d'un autre
    chapitre (« Vpl,N,Rd = VRd,g (§ 9) », NA4) — par le numéro du chapitre visé."""
    blocs = list(chapitres) + [b for g in groupes for b in g.blocs]
    numeros = {k: b.numero for b in blocs for k in (b.cle, *b.avec)}
    for b in blocs:
        b.ou = resoudre(b.ou, numeros)
        for L in b.lignes:
            if isinstance(L, Ligne):
                L.gauche = resoudre(L.gauche, numeros)
    return numeros


def signe(t):
    """Un nombre écrit par ``acier.formats.F`` avec le signe moins typographique (« -89,0 » → « −89,0 »)."""
    return re.sub(r"(?<![\w,])-(?=\d)", "−", t)


def taux(eta, ok):
    """Un taux écrit dans une note A3 : une décimale, par la règle de l'écran du site."""
    return pct_vu(eta, ok, DECIMALES)


def bloc(dev, cle, titre, ref, eta, ok, sans, gouverne=False, en_verdict=True, mot=""):
    """Le chapitre d'une vérification active, de son développement ``dev`` (écrit par le moteur) : titre, référence,
    taux (aucun sans les taux), « où / quoi », lignes, dernière ligne ; Ed et Rd du récapitulatif : ceux de sa
    dernière ligne, tels quels — d'une interaction sans les taux (K2.5), sa somme et sa limite (« Σ », « 1 »).
    ``en_verdict`` faux : une vérification que le moteur donne en information (le taux en gris, « hors verdict » — ou
    ``mot``, celui de l'écran)."""
    inter = getattr(dev, "interaction", None) if sans else None
    ed, rd = (inter.somme, inter.limite) if inter is not None else (D.resultat_a3(dev.fin.ed), D.resultat_a3(dev.fin.rd))
    return Bloc(cle=cle, titre=titre, ref=ref, eta=eta, ok=bool(ok), taux="" if sans else taux(eta, ok),
                ed=ed, rd=rd, ou=masquer(majuscule(dev.ou), sans), lignes=lignes(dev, sans),
                fin=fin(dev.fin, sans, inter, verdict(bool(ok), bool(en_verdict), mot)), gouverne=gouverne,
                verdict=bool(en_verdict), mot=mot)


SEP_PIECES = " · "            # deux pièces aux mêmes limites partagent leurs lignes : « Cornières … · Poutre portée … »


def limites(lims, formules=True, **mise):
    """« Limites » : les limites que le moteur calcule et nomme, rangées par pièce — (usage, « fy/γM0 = 355/1,00 »,
    « 355,0 ») ; l'unité dans l'en-tête quand toutes la partagent. Deux pièces dont les lignes sont IDENTIQUES
    (même usage, même calcul, même valeur : deux pièces de la même nuance et de la même classe d'épaisseur) n'en
    impriment qu'une fois, sous leurs deux noms (``SEP_PIECES``) — une information à un seul endroit. ``formules`` faux : la formule
    est dans le nom de la pièce, le calcul n'écrit que ses valeurs (les efforts d'une barre ; sans calcul, le nom de la ligne dit d'où vient
    la sienne). ``mise`` : la mise en forme du tableau
    (``page.Limites`` : « tete », « colonnes »)."""
    pieces, unites = [], set()
    for L in lims:
        g, m, r = D.colonnes(L.sub)
        num, un = _scinder(L.sub, r)
        unites.add(un)
        if not pieces or pieces[-1][0] != L.piece:
            pieces.append((L.piece, []))
        pieces[-1][1].append((L.usage, ((g + " " + m) if formules or not m else m).strip().removeprefix("= "), num, un))
    commune = unites.pop() if len(unites) == 1 else ""
    reunies = []
    for p, us in pieces:
        meme = next((r for r in reunies if r[1] == us), None)
        if meme:
            meme[0].append(p)
        else:
            reunies.append(([p], us))
    return Limites([(SEP_PIECES.join(ps), [(u, cal, (num[2:] if num.startswith("= ") else num)
                                            + ("" if commune else " " + un)) for u, cal, num, un in us])
                    for ps, us in reunies], commune, **mise)


def chapitre_limites(lims):
    """Le CHAPITRE 1 : les limites (``developpement.Limite`` du moteur), en tête de la deuxième colonne — pas de
    verdict à droite de son titre."""
    return Bloc(cle="limites", titre=TITRE_LIMITES, ref="", eta=None, ok=None, lignes=[limites(lims)])


def chapitre_tableau(cle, titre, ref, tableau, ok):
    """Un chapitre fait d'un tableau qui VÉRIFIE (les pinces et entraxes) : son verdict à droite du titre (OK /
    NON OK, jamais de taux), le tableau dessous."""
    return Bloc(cle=cle, titre=titre, ref=ref, eta=None, ok=bool(ok), lignes=[tableau])


def numeroter(chapitres, groupes, synthese=False):
    """Numérote les chapitres dans l'ordre d'impression — les premiers (``chapitres`` : limites, pinces), puis les
    vérifications de chaque groupe — et rend le numéro du récapitulatif, qui ferme la liste. ``synthese`` (02/01/2027) : dans
    l'ordre d'``ordre`` ; son tableau des vérifications n'a pas de numéro."""
    n = 1
    for b in [*chapitres, *(ordre(groupes) if synthese else [b for g in groupes for b in g.blocs])]:
        b.numero = n
        n += 1
    return n


def suites(groupes, avant=False):
    """(À la synthèse) Les chapitres des vérifications, sauf celle qui décide, dans l'ordre d'impression : [(titre du groupe, [blocs])] —
    ``avant`` : ceux dont elle reprend une valeur (``Bloc.rang`` < 0) ; sinon les autres, une suite après l'autre (``ranger``)."""
    pris = [b for g in groupes for b in g.blocs if not b.gouverne and (b.rang < 0) == avant]
    return [(g.titre, bs) for r in sorted({b.rang for b in pris}) for g in groupes
            if (bs := [b for b in g.blocs if b.rang == r and not b.gouverne])]


def ordre(groupes):
    """Les chapitres des vérifications dans l'ordre d'impression d'une note à la synthèse."""
    debut, fin_ = ([b for _t, bs in suites(groupes, avant) for b in bs] for avant in (True, False))
    return debut + [b for g in groupes for b in g.blocs if b.gouverne] + fin_


def ranger(groupes, devs, faits=()):
    """Chaque calcul AVANT celui qui le reprend (le propriétaire, 02/01/2027 : « les données puis les résolutions dans l'ordre et que tout
    soit logique »), et chaque groupe d'une traite : les groupes et leurs chapitres, remis dans leur ordre d'impression, avec leur ``rang``.
    Ce qu'un chapitre reprend se lit de ses lignes — un renvoi du moteur à une valeur (« (§ n) »), ou un terme que ni ses lignes d'avant, ni
    ``faits`` (les limites, les distances) ne calculent, et qu'une autre vérification calcule. D'abord ce que reprend celle qui décide, de
    proche en proche, puis elle ; ensuite les groupes déjà entamés, puis les autres dans l'ordre du moteur, chacun après ceux dont il reprend
    une valeur (deux groupes qui se reprennent l'un l'autre : le seul chapitre qu'il faut passe devant). ``devs`` : le développement de
    chaque vérification, par clé."""
    def mot(nom, valeur, *_):
        return nom.split(" (")[0], valeur
    blocs = {b.cle: b for g in groupes for b in g.blocs}
    dit = {k: b.cle for b in blocs.values() for k in (b.cle, *b.avec)}
    calcule, libres = {}, {}
    for k in blocs:
        vus, libres[k] = {mot(s.nom, s.res) for s in faits}, []
        for s in D.substitutions(devs[k]):
            libres[k] += [t for t in (mot(*v) for v in s.vals.values()) if t not in vus]
            if s.template:
                vus.add(mot(s.nom, s.res))
                calcule.setdefault(mot(s.nom, s.res), []).append(k)
    sources = {}                                         # de chaque valeur reprise, les chapitres qui la calculent
    for k, b in blocs.items():
        renvois = [[dit[c]] for t in (b.ou, *(L.gauche for L in b.lignes if isinstance(L, Ligne))) for c in _REPRISE.findall(t) if c in dit]
        sources[k] = [ks for ks in renvois + [calcule.get(t) for t in libres[k]] if ks and k not in ks]
    groupe = {b.cle: i for i, g in enumerate(groupes) for b in g.blocs}
    suite, finis = [], []                                # les chapitres dans leur ordre, les groupes déroulés

    def manquent(k):
        return [ks[0] for ks in sources[k] if not any(x in suite for x in ks)]

    def poser(k, pile=()):
        if k not in suite and k not in pile:
            for x in manquent(k):
                poser(x, (*pile, k))
            suite.append(k)

    def derouler(i, pile=()):
        if i not in finis and i not in pile:
            for b in groupes[i].blocs:
                for x in manquent(b.cle) if b.cle not in suite else ():
                    if groupe[x] != i:
                        derouler(groupe[x], (*pile, i))
                        poser(x)                         # (deux groupes qui se reprennent : ce chapitre seul)
            for b in groupes[i].blocs:
                poser(b.cle)
            finis.append(i)
    for k in [k for k, b in blocs.items() if b.gouverne]:
        poser(k)
    decide = len(suite)
    for i in [*dict.fromkeys(groupe[k] for k in suite), *range(len(groupes))]:
        derouler(i)
    for n, k in enumerate(suite):                        # (un rang par suite de chapitres d'un même groupe ; négatif : avant celle qui décide)
        meme = n and n != decide and groupe[suite[n - 1]] == groupe[k]
        blocs[k].rang = blocs[suite[n - 1]].rang if meme else n - decide
    for g in groupes:
        g.blocs.sort(key=lambda b: suite.index(b.cle))
    groupes.sort(key=lambda g: suite.index(g.blocs[0].cle))


_LETTRES = re.compile(r"\b(Aile|Appui)s? ([A-Z](?:(?:, [A-Z])* et [A-Z])?)\b")


def _ensemble(a, b):
    """« Aile B – cisaillement brut » et « Aile A – … » → « Ailes A et B – cisaillement brut » (« Appuis A et B », « Appui C » →
    « Appuis A, B et C ») ; None quand les deux textes diffèrent par autre chose que leur lettre."""
    la, lb = _LETTRES.search(a), _LETTRES.search(b)
    if not (la and lb and _LETTRES.sub(r"\1", a) == _LETTRES.sub(r"\1", b)):
        return None
    *debut, fin_ = sorted(set(re.findall("[A-Z]", la.group(2) + lb.group(2))))
    return _LETTRES.sub(lambda m: f"{m.group(1)}s {', '.join(debut)} et {fin_}", a) if debut else None


def _lieux(a, b, deja):
    """Les « où » de deux vérifications réunies : leur lettre, ou la seule partie qui change (« … · x = 0,00 m », « … · x = 6,00 m »),
    des deux — d'un troisième appui (``deja``) : « x = 0,00 m, x = 6,00 m et x = 12,00 m ». None s'ils disent autre chose."""
    pa, pb = a.split(" · "), b.split(" · ")
    if a == b or _ensemble(a, b):
        return _ensemble(a, b) or a
    if len(pa) != len(pb) or sum(x != y for x, y in zip(pa, pb)) > 1:
        return None
    return " · ".join(x if x == y else f"{x.replace(' et ', ', ') if deja else x} et {y}" for x, y in zip(pa, pb))


def _references(a, b):
    """Les références de deux vérifications réunies : celles de ``a``, puis de ``b`` ce qui n'en est pas un paragraphe."""
    (ta, na), (tb, nb) = ((t, n) for t, _s, n in (a.partition("  ["), b.partition("  [")))
    pa = ta.split(" · ")
    if na != nb:
        return f"{a} ; {b}"
    return " · ".join(pa + [q for q in tb.split(" · ") if not any(q.startswith(p) for p in pa)]) + (f"  [{na}" if na else "")


def reunir(groupes):
    """Deux vérifications IDENTIQUES d'un même groupe (02/01/2027 : « aile A, aile B : quatre fois le même calcul ») — mêmes lignes, ou
    l'une qui renvoie à l'autre pour ses valeurs, et mêmes Ed, Rd, taux et verdict — n'ont qu'un chapitre, qui les nomme toutes les
    deux (``Bloc.avec`` : la clé de celle qu'il dit aussi)."""
    def memes(a, b):
        return ((a.ed, a.rd, a.eta, a.ok, a.verdict, a.fin) == (b.ed, b.rd, b.eta, b.ok, b.verdict, b.fin) and b.ok is not None
                and not b.gouverne and all(L in a.lignes or (isinstance(L, Ligne) and f"§⟨{a.cle}⟩" in L.gauche) for L in b.lignes))
    for g in groupes:
        for a in list(g.blocs):
            for b in [b for b in g.blocs if b is not a]:
                titre, ou = _ensemble(a.titre, b.titre), _lieux(a.ou, b.ou, bool(a.avec))
                if a in g.blocs and titre and ou is not None and memes(a, b):
                    a.titre, a.ou, a.ref, a.avec = titre, ou, _references(a.ref, b.ref), (*a.avec, b.cle)
                    g.blocs.remove(b)
    return groupes


EN_FIN = 10 ** 6              # le rang d'un chapitre qui s'imprime après toutes les vérifications


def informations(blocs):
    """[le groupe « Pour information »] : les ``blocs`` sans verdict qui calculent ce que la conclusion ou les hypothèses citent sans qu'une
    vérification l'écrive — en fin de note, où ils reprennent les résultats des vérifications ; [] sans aucun."""
    return [Groupe("Pour information", [replace(b, rang=EN_FIN) for b in blocs])] if blocs else []


def recap(groupes, sans, synthese=False):
    """Le récapitulatif : une ligne par vérification — N°, vérification, Ed, Rd, le taux (une décimale ; aucun sans
    les taux), le verdict. ``synthese`` : celle qui décide en tête, avec le nom de son groupe, puis les autres sous le leur
    (``synthese.verifications``) ; un chapitre de données n'y est pas."""
    if synthese:
        groupes = [g for g in groupes if any(b.ok is not None for b in g.blocs)]
    blocs = [b for g in groupes for b in g.blocs]
    if synthese:
        blocs = sorted((b for b in blocs if b.ok is not None), key=lambda b: not b.gouverne)
    noms = {b.cle: f"{g.titre.split(' (')[0]} · {b.titre}" for g in groupes for b in g.blocs if synthese and b.gouverne and len(groupes) > 1}
    # une vérification en information : « hors verdict », sans couleur (``etat`` None), calé à droite comme OK /
    # NON OK ; sa colonne s'élargit (un récapitulatif sans elle est inchangé)
    etat = [b.ok if b.verdict else None for b in blocs]
    info = not all(b.verdict for b in blocs)
    k = 0.06 if info else 0.0
    if sans:
        return Tableau(["N°", "Vérification", "Ed", "Rd", ""],
                       [[str(b.numero), noms.get(b.cle, b.titre), b.ed, b.rd, verdict(b.ok, b.verdict, b.mot)] for b in blocs],
                       droite=(0, 2, 3) + ((4,) if info else ()), largeurs=[0.07, 0.49 - k, 0.16, 0.18, 0.10 + k],
                       etat=etat)
    return Tableau(["N°", "Vérification", "Ed", "Rd", "taux", ""],
                   [[str(b.numero), noms.get(b.cle, b.titre), b.ed, b.rd, b.taux, verdict(b.ok, b.verdict, b.mot)] for b in blocs],
                   droite=(0, 2, 3, 4) + ((5,) if info else ()), largeurs=[0.07, 0.42 - k, 0.14, 0.16, 0.11, 0.10 + k],
                   etat=etat)
