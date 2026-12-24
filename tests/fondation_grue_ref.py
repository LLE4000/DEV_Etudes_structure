"""Fondation de grue - calcul de reference du module (verification rapide avant SCIA).

Dalle en beton arme deformable : plaque mince (Kirchhoff), element rectangle ACM 12 ddl
(w, dw/dx, dw/dy), grille reguliere, contour quelconque. Sol de Winkler (ressorts k x surface
tributaire aux noeuds) + Pasternak C2 en option. Sol en COMPRESSION SEULE par defaut
(le sol ne retient pas la dalle : les zones qui se soulevent sont liberees, iterations).
Unites : kN, m, kPa, MN/m3. w positif vers le bas ; contrainte de contact sigma = k.w.
Moments aux centres des elements : m > 0 = fibre inferieure tendue.

Charge de chaque plaque normalisee : la somme des forces verticales vaut exactement R, meme si la
plaque n'est pas alignee sur le maillage (sinon jusqu'a quelques % d'erreur).

Plots sous les pieds (option), prefabriques ou coules en place : poids du plot + reaction diffusee a
45 deg dans la hauteur du plot depuis une plaque de 0,50 x 0,50 (carre de 0,50 + 2 x hauteur, sans
depasser le plot), centre sur le pied. Plot coule en place : en plus, la dalle est plus epaisse sous
le plot (h + hauteur du plot), ce qui compte sa raideur.

Efforts pour le ferraillage (ELS, memes cas que la contrainte de contact) : moments mx, my, mxy et
efforts tranchants vx, vy aux noeuds, integres sur les bandes (largeur exacte), enveloppe de tous les
cas et de tous les k ; moments au point en chaque noeud. Principe d'armatures avec le treillis choisi
(renforts des bandes sous les pieds, zones rouges et renforts locaux hors des bandes) : principe_armatures.

Corrections du 24/12/2026 (second audit), chacune avec ses essais dans tests/test_audit2_saf.py ; T14 (sauf les plots coules)
et T19 (idem) ne changent pas : l'effort tranchant se compte du nu d'une plaque tournee (nu_charge), pres d'un bord il compte
l'effort que la plaque mince concentre au bord (tranchant_bande), et M et V se divisent par le beton sous la bande (coupe_bande) ;
les moments au point au bord d'un plot coule et a un angle rentrant se lisent cote dalle, en moyenne sur 0,50 m (AuPoint).

Usage : python fondation_grue_ref.py   -> tests T1 a T19 (T17 retire).
Dependances : numpy, scipy.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

KG_CM2 = 98.0665  # 1 kg/cm2 en kPa


# ---------------------------------------------------------------- element ACM
def _basis(x, y):
    p = np.array([1, x, y, x*x, x*y, y*y, x**3, x*x*y, x*y*y, y**3, x**3*y, x*y**3])
    px = np.array([0, 1, 0, 2*x, y, 0, 3*x*x, 2*x*y, y*y, 0, 3*x*x*y, y**3])
    py = np.array([0, 0, 1, 0, x, 2*y, 0, x*x, 2*x*y, 3*y*y, x**3, 3*x*y*y])
    pxx = np.array([0, 0, 0, 2, 0, 0, 6*x, 2*y, 0, 0, 6*x*y, 0])
    pyy = np.array([0, 0, 0, 0, 0, 2, 0, 0, 2*x, 6*y, 0, 6*x*y])
    pxy = np.array([0, 0, 0, 0, 1, 0, 0, 2*x, 2*y, 0, 3*x*x, 3*y*y])
    return p, px, py, pxx, pyy, pxy


def element(a, b, D, nu, c2):
    """Rigidite de flexion (+ Pasternak) d'un rectangle a x b, et matrice C^-1 des coefficients."""
    C = np.zeros((12, 12))
    for i, (xn, yn) in enumerate([(0, 0), (a, 0), (a, b), (0, b)]):
        p, px, py, *_ = _basis(xn, yn)
        C[3*i], C[3*i+1], C[3*i+2] = p, px, py
    Ci = np.linalg.inv(C)
    g, wg = np.polynomial.legendre.leggauss(4)
    Dm = D*np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1-nu)/2]])
    K = np.zeros((12, 12))
    for gi, wi in zip(g, wg):
        for gj, wj in zip(g, wg):
            x, y, w = a*(gi+1)/2, b*(gj+1)/2, wi*wj*a*b/4
            p, px, py, pxx, pyy, pxy = _basis(x, y)
            B = np.vstack([pxx, pyy, 2*pxy]) @ Ci
            Nx, Ny = px @ Ci, py @ Ci
            K += (B.T @ Dm @ B + c2*(np.outer(Nx, Nx) + np.outer(Ny, Ny)))*w
    return K, Ci


# ---------------------------------------------------------------- geometrie
def in_poly(X, Y, poly):
    """Point dans polygone (vectorise, lancer de rayon)."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    c = np.zeros(X.shape, bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i+1) % n]
        if y1 == y2:
            continue
        m = (y1 > Y) != (y2 > Y)
        xi = x1 + (Y-y1)*(x2-x1)/(y2-y1)
        c ^= m & (X < xi)
    return c


def _rot(cx, cy, pts, beta_deg):
    t = np.radians(beta_deg)
    return [(cx + x*np.cos(t) - y*np.sin(t), cy + x*np.sin(t) + y*np.cos(t)) for x, y in pts]


def legs(cx, cy, a, b, beta_deg=0.0):
    """Centres des pieds P1 (haut-gauche), P2 (haut-droite), P3 (bas-droite), P4 (bas-gauche),
    sens horaire vu du dessus, chassis non tourne. a = entraxe en x, b = entraxe en y."""
    return _rot(cx, cy, [(-a/2, b/2), (a/2, b/2), (a/2, -b/2), (-a/2, -b/2)], beta_deg)


def plate_poly(x, y, ap, bp, beta_deg=0.0):
    """Coins d'une plaque : haut-gauche puis sens horaire (avant rotation), comme NDC_TYPE.xlsx."""
    return _rot(x, y, [(-ap/2, bp/2), (ap/2, bp/2), (ap/2, -bp/2), (-ap/2, -bp/2)], beta_deg)


def aire(poly):
    """Aire d'un polygone (formule du lacet)."""
    n = len(poly)
    return 0.5*abs(sum(poly[i][0]*poly[(i+1) % n][1] - poly[(i+1) % n][0]*poly[i][1] for i in range(n)))


def centre_poly(poly):
    """Centre de gravite d'un polygone."""
    P = np.asarray(poly, float); x, y = P[:, 0], P[:, 1]; x1, y1 = np.roll(x, -1), np.roll(y, -1)
    c = x*y1 - x1*y; A = c.sum()/2
    return ((x + x1)*c).sum()/(6*A), ((y + y1)*c).sum()/(6*A)


def diffusion_45(p, h_pl, a_pl, b_pl, beta_deg=0.0, base=0.50):
    """Plot (prefabrique ou coule en place) : zone ou la reaction arrive sur la dalle. Diffusion a
    45 deg dans l'epaisseur du plot depuis une plaque de base x base (0,50 x 0,50) : carre centre sur la
    surface d'appui p, cotes paralleles aux axes du chassis (donc aux cotes du plot),
    cote = base + 2 x hauteur du plot, sans depasser le plot.
    Exemples : plot de 0,35 m -> 1,20 m ; plot de 0,20 m -> 0,90 m ; plot de 0,80 x 0,80 et 0,20 m -> 0,80 m."""
    xc, yc = centre_poly(p)
    c = base + 2*h_pl
    return plate_poly(xc, yc, min(c, a_pl), min(c, b_pl), beta_deg)


def nu_charge(p, beta_deg=0.0):
    """Nu d'une surface chargee, d'ou se compte V a d (correction du 24/12/2026, GRUE-11) : la surface elle-meme si ses
    cotes sont paralleles aux axes du chassis (donc aux bandes) ; sinon (platine a 45 deg, octogone, cercle en 48 cotes) le
    carre de meme aire, au meme centre de gravite, cotes paralleles au chassis. Exemple : platine 0,50 x 0,50 a 45 deg ->
    carre de 0,50 m, et non la pointe a 0,354 m du centre."""
    P = np.asarray(_rot(0.0, 0.0, p, -beta_deg), float)
    cotes = np.abs(np.roll(P, -1, axis=0) - P)
    if (cotes.min(axis=1) < 1e-6).all():
        return p
    c = np.sqrt(aire(p))
    return plate_poly(*centre_poly(p), c, c, beta_deg)


def _croise(p1, p2, q1, q2):
    """Vrai si les segments p1-p2 et q1-q2 se coupent franchement."""
    def o(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    return o(q1, q2, p1)*o(q1, q2, p2) < 0 and o(p1, p2, q1)*o(p1, p2, q2) < 0


def dans_dalle(contour, poly, tol=1e-3):
    """Polygone (plaque ou plot) entierement dans la dalle. Bord sur bord admis : le polygone est
    d'abord retreci de tol (1 mm) vers son centre. Puis : tous ses sommets dans le contour et aucun
    de ses cotes ne coupe un cote du contour (coin rentrant)."""
    P = np.asarray(poly, float)
    c = P.mean(axis=0)
    Q = [tuple(c + (q - c)*(1 - tol/max(np.linalg.norm(q - c), tol))) for q in P]
    if not in_poly([q[0] for q in Q], [q[1] for q in Q], contour).all():
        return False
    n, m = len(contour), len(Q)
    return not any(_croise(Q[i], Q[(i+1) % m], contour[j], contour[(j+1) % n])
                   for i in range(m) for j in range(n))


def _d_point_segment(p, a, b):
    p, a, b = np.asarray(p, float), np.asarray(a, float), np.asarray(b, float)
    t = np.clip(np.dot(p-a, b-a)/np.dot(b-a, b-a), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t*(b-a))))


def distance_plaques_bord(contour, plaques):
    """Distance mini entre plaques et contour (coins de plaque -> bords du contour et sommets du
    contour -> bords des plaques), et plaques entierement dans la dalle."""
    d = np.inf
    n = len(contour)
    for pl in plaques:
        for q in pl:
            for i in range(n):
                d = min(d, _d_point_segment(q, contour[i], contour[(i+1) % n]))
        for v in contour:
            for i in range(len(pl)):
                d = min(d, _d_point_segment(v, pl[i], pl[(i+1) % len(pl)]))
    dedans = all(dans_dalle(contour, pl) for pl in plaques)
    return d, dedans


def _morceaux_ligne(contour, p0, d):
    """Morceaux [t1, t2] de la droite p0 + t.d a l'interieur du contour, dans le repere (d, n) de la droite. Un bord
    qui la longe compte comme dedans (du beton d'un cote) ; deux morceaux qui se touchent n'en font qu'un."""
    p0, d = np.asarray(p0, float), np.asarray(d, float)
    n = np.array([-d[1], d[0]])
    q = np.asarray(contour, float) - p0
    s, v = q @ d, q @ n
    ts = set()
    for i in range(len(q)):
        j = (i + 1) % len(q)
        if abs(v[j] - v[i]) > 1e-12 and min(v[i], v[j]) <= 1e-9 and max(v[i], v[j]) >= -1e-9:
            ts.add(round(float(s[i] + (s[j] - s[i])*v[i]/(v[i] - v[j])), 9))
    ts, out = sorted(ts), []
    for t1, t2 in zip(ts[:-1], ts[1:]):
        m = p0 + d*(t1 + t2)/2
        if in_poly([m[0], m[0] + 1e-6*n[0], m[0] - 1e-6*n[0]], [m[1], m[1] + 1e-6*n[1], m[1] - 1e-6*n[1]], contour).any():
            if out and t1 - out[-1][1] < 1e-8:
                out[-1][1] = t2
            else:
                out.append([t1, t2])
    return out


def bandes_integration(contour, cx, cy, a, b, beta_deg=0.0, largeur=1.0, centres=None):
    """4 bandes d'integration passant par les plaques, le long des axes du chassis, limitees a la
    dalle : BX1 (P1-P2), BX2 (P4-P3), BY1 (P1-P4), BY2 (P2-P3). Largeur totale symetrique.
    Une bande que le contour coupe entre ses deux pieds (une encoche) : un morceau par pied, BX1-P1 et BX1-P2.
    centres : centres des 4 surfaces d'appui (P1..P4) s'ils different des axes d'appui
    (excentrement radial de la bibliotheque des chassis). pieds : les pieds de chaque bande (0 a 3)."""
    P = centres if centres is not None else legs(cx, cy, a, b, beta_deg)
    t = np.radians(beta_deg)
    ux, uy = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    out = []
    for nom, (i, j), u in (("BX1", (0, 1), ux), ("BX2", (3, 2), ux), ("BY1", (0, 3), uy), ("BY2", (1, 2), uy)):
        p0 = np.asarray(P[i])
        tj = float(np.dot(np.asarray(P[j]) - p0, u))
        for t1, t2 in _morceaux_ligne(contour, p0, u):
            la = [q for q, tq in ((i, 0.0), (j, tj)) if t1 <= tq <= t2]
            if la:
                out.append({"nom": nom + ("" if len(la) == 2 else f"-P{la[0] + 1}"), "debut": tuple(p0 + u*t1), "fin": tuple(p0 + u*t2),
                            "largeur": largeur, "pieds": tuple(la)})
    return out


# ---------------------------------------------------------------- positions de charge
def noms_cas(cas):
    """Noms des cas comme dans le module : jeu.lettre de la position (1.a, 1.b, ..., 3.h), dans l'ordre de cas."""
    out, n = [], {}
    for j, _ in cas:
        n[j] = n.get(j, 0) + 1
        out.append(f"{j}.{'abcdefghijklmnop'[n[j] - 1]}")
    return out


def positions(R, chassis_carre=True):
    """Toutes les positions physiques des 4 reactions (rotations + miroirs), doublons retires.
    Pied i recoit R[(i+k)%4] (rotation de k x 90 deg) ou R[(k-i)%4] (miroir).
    Chassis rectangulaire : rotations 0/180 deg et miroirs selon les 2 axes seulement."""
    ks_rot = (0, 1, 2, 3) if chassis_carre else (0, 2)
    ks_mir = (0, 1, 2, 3) if chassis_carre else (1, 3)
    out, seen = [], set()
    cand = [tuple(R[(i+k) % 4] for i in range(4)) for k in ks_rot]
    cand += [tuple(R[(k-i) % 4] for i in range(4)) for k in ks_mir]
    for r in cand:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


# ---------------------------------------------------------------- modele
class Dalle:
    def __init__(self, contour, h, k_MNm3, E_MPa=32800.0, nu=0.2, c2_MNm=0.0, maille=0.25, zones=()):
        """zones : [(polygone, epaisseur totale), ...] = parties plus epaisses de la dalle (plots
        coules en place). Un element prend l'epaisseur de la zone si son centre est dedans."""
        xs, ys = [p[0] for p in contour], [p[1] for p in contour]
        self.x0, self.y0 = min(xs), min(ys)
        Lx, Ly = max(xs)-self.x0, max(ys)-self.y0
        self.nx, self.ny = max(1, int(round(Lx/maille))), max(1, int(round(Ly/maille)))
        self.a, self.b = Lx/self.nx, Ly/self.ny
        self.k = k_MNm3*1000.0
        self.h, self.nu = h, nu
        self.D = E_MPa*1000.0*h**3/(12*(1-nu*nu))
        Kb, self.Ci = element(self.a, self.b, 1.0, nu, 0.0)        # flexion pour D = 1
        Kp, _ = element(self.a, self.b, 0.0, nu, c2_MNm*1000.0)    # Pasternak seul
        nnx = self.nx+1
        I, J = np.meshgrid(np.arange(self.nx), np.arange(self.ny))
        I, J = I.ravel(), J.ravel()
        act = in_poly(self.x0+(I+0.5)*self.a, self.y0+(J+0.5)*self.b, contour)
        self.I, self.J = I[act], J[act]
        self._garde = np.zeros((self.ny, self.nx), bool)          # elements gardes (grille)
        self._garde[self.J, self.I] = True
        self.De = np.full(len(self.I), self.D)                     # rigidite de flexion par element
        self.h_el = np.full(len(self.I), float(h))                 # epaisseur de chaque element
        for poly, hz in zones:
            dz = in_poly(self.x0+(self.I+0.5)*self.a, self.y0+(self.J+0.5)*self.b, poly)
            self.De[dz] = E_MPa*1000.0*hz**3/(12*(1-nu*nu))
            self.h_el[dz] = hz
        n = np.stack([self.J*nnx+self.I, self.J*nnx+self.I+1, (self.J+1)*nnx+self.I+1, (self.J+1)*nnx+self.I], 1)
        self.edofs = (3*n[:, :, None] + np.arange(3)).reshape(-1, 12)
        nn = nnx*(self.ny+1)
        self.ndof = 3*nn
        r = np.repeat(self.edofs, 12, 1).ravel()
        c = np.tile(self.edofs, (1, 12)).ravel()
        Ke = self.De[:, None]*Kb.ravel()[None, :] + Kp.ravel()[None, :]
        self.K0 = sp.csc_matrix((Ke.ravel(), (r, c)), shape=(self.ndof, self.ndof))
        area = np.zeros(nn)
        np.add.at(area, n.ravel(), self.a*self.b/4)
        self.area = area
        self.used = np.unique(self.edofs)
        s = (np.arange(8)+0.5)/8
        self.su, self.sv = [g.ravel() for g in np.meshgrid(s, s)]
        self.Ns = np.array([_basis(u*self.a, v*self.b)[0] @ self.Ci for u, v in zip(self.su, self.sv)])
        _, _, _, pxx, pyy, pxy = _basis(self.a/2, self.b/2)
        self.Bc = np.vstack([pxx, pyy, pxy]) @ self.Ci   # w_xx, w_yy, w_xy au centre

    def charge(self, q_uniforme=0.0, plaques=()):
        """Vecteur de charge : q uniforme sur la dalle + [(polygone, q kN/m2), ...]."""
        X = self.x0 + (self.I[:, None] + self.su[None, :])*self.a
        Y = self.y0 + (self.J[:, None] + self.sv[None, :])*self.b
        q = np.full(X.shape, float(q_uniforme))
        for poly, qp in plaques:
            q += qp*in_poly(X, Y, poly)
        Fe = (q @ self.Ns)*self.a*self.b/len(self.su)
        F = np.zeros(self.ndof)
        np.add.at(F, self.edofs.ravel(), Fe.ravel())
        return F

    def moments(self, x):
        """mx, my aux centres des elements (kNm/m), m > 0 = fibre inferieure tendue."""
        c = x[self.edofs] @ self.Bc.T
        mx = -self.De*(c[:, 0] + self.nu*c[:, 1])
        my = -self.De*(c[:, 1] + self.nu*c[:, 0])
        return mx, my

    def resoudre(self, Fs, sans_traction=True, maxit=30):
        """Resout plusieurs cas. Une seule factorisation tant que tous les ressorts sont actifs.
        Renvoie pour chaque cas un dict : sigma (noeuds), sigma_lin (calcul lineaire, traction
        possible), w (m), decolle (fraction de surface sans contact), mx, my, iterations."""
        u = self.used
        res = []
        on0 = self.area > 0
        lu_lin = None
        for F in Fs:
            on = on0.copy()
            for it in range(maxit):
                if lu_lin is not None and np.array_equal(on, on0):
                    lu = lu_lin
                else:
                    ks = np.where(on, self.k*self.area, 0.0)
                    Ks = sp.csc_matrix((ks, (3*np.arange(len(ks)), 3*np.arange(len(ks)))), shape=(self.ndof, self.ndof))
                    lu = spla.splu((self.K0 + Ks)[u][:, u].tocsc())
                    if np.array_equal(on, on0):
                        lu_lin = lu
                x = np.zeros(self.ndof)
                x[u] = lu.solve(F[u])
                w = x[0::3]
                if it == 0:
                    w_lin = w.copy()
                if not sans_traction:
                    break
                new = on0 & (w > 0)
                if np.array_equal(new, on):
                    break
                on = new
            mx, my = self.moments(x)
            res.append({"sigma": np.where(on, self.k*w, 0.0),
                        "sigma_lin": np.where(on0, self.k*w_lin, np.nan),
                        "w": np.where(on0, w, np.nan),
                        "decolle": float(self.area[on0 & ~on].sum()/self.area[on0].sum()),
                        "mx": mx, "my": my, "iterations": it+1, "x": x})
        return res


def verifier(contour, h, k, chassis, plaque, R_jeux, centre=None, beta=0.0, maille=0.25,
             E=32800.0, c2=0.0, gamma_beton=25.0, sans_traction=True, plaques=None, plots=None):
    """Toutes les positions de tous les jeux (ELS caracteristique : PP + reactions).
    plaques : 4 polygones (P1..P4, coordonnees globales, n sommets chacun) pour des surfaces
    d'appui quelconques (bibliotheque des chassis) ; sinon rectangles ap x bp centres sur les pieds.
    plots : None, ou (type, a, b, hauteur) = un plot a x b sous chaque pied, centre sur la surface
    d'appui, cotes paralleles aux axes du chassis.
      "prefabrique" : poids du plot sur tout le plot + reaction sur le carre de diffusion a 45 deg
                      (diffusion_45) ; rigidite de la dalle inchangee.
      "coule"       : pareil, et la dalle est plus epaisse sous le plot (h + hauteur du plot).
    Renvoie une liste de dicts par cas : jeu, R, sigma_max, sigma_min_lin (kPa), w_max (mm),
    decolle (%), m_pos, m_neg (kNm/m), charge_totale, reaction_sol (kN), iterations."""
    m = _modele(contour, h, k, chassis, plaque, R_jeux, centre, beta, maille, E, c2, gamma_beton,
                plaques, plots)
    d, cas, Fs = m["dalle"], m["cas"], m["Fs"]
    sol = d.resoudre(Fs, sans_traction)
    out = []
    for (j, r), s, F in zip(cas, sol, Fs):
        out.append({"jeu": j, "R": r, "sigma_max": float(s["sigma"].max()),
                    "sigma_min_lin": float(np.nanmin(s["sigma_lin"])),
                    "w_max": float(np.nanmax(s["w"])*1000), "decolle": 100*s["decolle"],
                    "m_pos": float(max(s["mx"].max(), s["my"].max())),
                    "m_neg": float(min(s["mx"].min(), s["my"].min())),
                    "charge_totale": float(F[0::3].sum()),
                    "reaction_sol": float((s["sigma"]*d.area).sum()),
                    "iterations": s["iterations"]})
    return out


def _modele(contour, h, k, chassis, plaque, R_jeux, centre=None, beta=0.0, maille=0.25, E=32800.0,
            c2=0.0, gamma_beton=25.0, plaques=None, plots=None):
    """Dalle, surfaces d'appui, plots et vecteurs de charge de tous les cas (ELS : PP + plots + R)."""
    if centre is None:
        xs, ys = [p[0] for p in contour], [p[1] for p in contour]
        centre = ((min(xs)+max(xs))/2, (min(ys)+max(ys))/2)
    a, b = chassis
    ap, bp = plaque
    if plaques is not None:
        pl = plaques
    else:
        pl = [plate_poly(x, y, ap, bp, beta) for x, y in legs(centre[0], centre[1], a, b, beta)]
    appuis = pl                                       # surfaces d'appui reelles (centres des bandes)
    pp, zones, h_pl = [], (), 0.0
    if plots is not None:
        typ, a_pl, b_pl, h_pl = plots
        pp = [plate_poly(*centre_poly(p), a_pl, b_pl, beta) for p in pl]
        if typ not in ("prefabrique", "coule"):
            raise ValueError("plots : type 'prefabrique' ou 'coule'")
        # charge : carre de diffusion a 45 deg depuis une plaque de 0,50 x 0,50, pour les deux types
        charge = [diffusion_45(p, h_pl, a_pl, b_pl, beta) for p in pl]
        if typ == "coule":                            # plot coule en place : dalle plus epaisse sous le plot
            zones = [(q, h + h_pl) for q in pp]
    else:
        typ, charge = None, pl
    d = Dalle(contour, h, k, E_MPa=E, c2_MNm=c2, maille=maille, zones=zones)
    Fg = d.charge(q_uniforme=gamma_beton*h)
    for q in pp:                                      # poids de chaque plot, somme exacte
        f = d.charge(plaques=[(q, 1.0)])
        Fg = Fg + f*(gamma_beton*h_pl*aire(q)/f[0::3].sum())
    Fp = []
    for p in charge:
        f = d.charge(plaques=[(p, 1.0)])
        Fp.append(f/f[0::3].sum())   # charge unitaire EXACTE : somme des forces verticales = 1 kN
    cas = [(j, r) for j, R in enumerate(R_jeux, 1) for r in positions(R, chassis_carre=(abs(a-b) < 1e-9))]
    Fs = [Fg + sum(r[i]*Fp[i] for i in range(4)) for _, r in cas]
    # nu de la zone chargee de chaque pied, pour l'effort tranchant a d : la plaque (nu_charge), le carre de diffusion d'un
    # plot prefabrique, ou le plot entier s'il est coule en place (V a d du nu du plot)
    zch = pp if typ == "coule" else [nu_charge(p, beta) for p in charge]
    return {"dalle": d, "cas": cas, "Fs": Fs, "appuis": appuis, "charge": charge, "plots": pp,
            "type_plot": typ, "zones_chargees": zch, "centre": centre, "chassis": (a, b), "beta": beta}


# ---------------------------------------------------------------- efforts pour le ferraillage
_COINS = [(0, 0), (1, 0), (1, 1), (0, 1)]


def champs_noeuds(d, x):
    """Moments mx, my, mxy (kNm/m) et efforts tranchants vx, vy (kN/m) aux noeuds.
    Moments : valeurs aux coins des elements, moyennees sur les elements voisins. Efforts tranchants :
    vx = -D (w,xxx + w,xyy), vy = -D (w,yyy + w,xxy) au centre des elements, moyennes aux noeuds.
    Convention : m > 0 = fibre inferieure tendue. Noeuds hors dalle : 0."""
    nn = d.ndof//3
    en = d.edofs[:, 0::3]//3
    X, Y = d.a/2, d.b/2
    z = np.zeros(12)
    pxxx, pxxy, pxyy, pyyy = z.copy(), z.copy(), z.copy(), z.copy()
    pxxx[6], pxxx[10] = 6, 6*Y
    pxxy[7], pxxy[10] = 2, 6*X
    pxyy[8], pxyy[11] = 2, 6*Y
    pyyy[9], pyyy[11] = 6, 6*X
    ue = x[d.edofs]
    vx = -d.De*(ue @ ((pxxx + pxyy) @ d.Ci))
    vy = -d.De*(ue @ ((pyyy + pxxy) @ d.Ci))
    M = np.zeros((nn, 3)); V = np.zeros((nn, 2)); cnt = np.zeros(nn)
    for ci, (u, v) in enumerate(_COINS):
        _, _, _, pxx, pyy, pxy = _basis(u*d.a, v*d.b)
        c = ue @ (np.vstack([pxx, pyy, pxy]) @ d.Ci).T
        m = np.stack([-d.De*(c[:, 0] + d.nu*c[:, 1]), -d.De*(c[:, 1] + d.nu*c[:, 0]),
                      -d.De*(1 - d.nu)*c[:, 2]], 1)
        np.add.at(M, en[:, ci], m); np.add.at(V, en[:, ci], np.stack([vx, vy], 1)); np.add.at(cnt, en[:, ci], 1)
    ok = cnt > 0
    M[ok] /= cnt[ok, None]; V[ok] /= cnt[ok, None]
    return M, V


def _interp(d, val, X, Y):
    """Interpolation bilineaire d'un champ nodal aux points (X, Y). Point hors des elements de la
    dalle : poids nul (renvoie 0)."""
    nnx = d.nx + 1
    fx = (np.asarray(X, float) - d.x0)/d.a; fy = (np.asarray(Y, float) - d.y0)/d.b
    i = np.clip(np.floor(fx).astype(int), 0, d.nx - 1); j = np.clip(np.floor(fy).astype(int), 0, d.ny - 1)
    u, v = fx - i, fy - j
    dedans = (fx >= -1e-9) & (fx <= d.nx + 1e-9) & (fy >= -1e-9) & (fy <= d.ny + 1e-9) & d._garde[j, i]
    n00 = j*nnx + i
    r = ((1-u)*(1-v)*val[n00] + u*(1-v)*val[n00+1] + u*v*val[n00+1+nnx] + (1-u)*v*val[n00+nnx])
    return np.where(dedans, r, 0.0)


def integrer_bande(d, val, p0, u, t0, t1, s, nt=None):
    """Integrale, sur la largeur t in [t0, t1] (exacte, bords interpoles), du champ nodal val, pour
    chaque abscisse s le long de l'axe p0 + s.u. Renvoie un tableau de meme taille que s."""
    n = np.array([-u[1], u[0]])
    if nt is None:
        nt = 2*int(np.ceil((t1 - t0)/min(d.a, d.b)*8)) + 1
    t = np.linspace(t0, t1, nt)
    S, T = np.meshgrid(s, t, indexing="ij")
    X = p0[0] + S*u[0] + T*n[0]; Y = p0[1] + S*u[1] + T*n[1]
    F = _interp(d, val, X.ravel(), Y.ravel()).reshape(S.shape)
    return np.trapezoid(F, t, axis=1)


def _rot_moments(M, u):
    """Moments dans le repere (u, n) : m_uu, m_nn, m_un."""
    c, s_ = u[0], u[1]
    mx, my, mxy = M[:, 0], M[:, 1], M[:, 2]
    muu = mx*c*c + my*s_*s_ + 2*mxy*c*s_
    mnn = mx*s_*s_ + my*c*c - 2*mxy*c*s_
    mun = (my - mx)*c*s_ + mxy*(c*c - s_*s_)
    return muu, mnn, mun


# ---------------------------------------------------------------- bords de la dalle (corrections du 24/12/2026)
def coupe_bande(contour, p0, u, L, b, s):
    """Beton sous une bande d'axe p0 + s.u et de largeur b, pour chaque abscisse s : (largeur de beton, t1, t2, x1, x2, tx1, ty1, tx2,
    ty2). La droite perpendiculaire a l'axe est coupee par chaque cote du contour ; entre deux coupures (1re-2e, 3e-4e...) il y a du
    beton. t1, t2 : ou il commence et finit dans la bande ; x1 (x2) : distance, en travers du bord, du cote +b/2 (-b/2) de la bande
    au bord libre le plus proche que la coupe traverse, 0 s'il est hors de la dalle ; (tx, ty) : la direction de ce bord, dans le sens
    de u. Dalle de 6,60 m, bande de 1,00 m a 0,30 m du bord : 0,80 m de beton."""
    n = np.array([-u[1], u[0]])
    out = np.zeros((len(s), 9))
    for i, si in enumerate(s):
        p = np.asarray(p0) + min(max(si, 1e-6), L - 1e-6)*u
        ts = []
        for q, r in zip(contour, list(contour[1:]) + [contour[0]]):
            aq, ar = (np.asarray(q, float) - p) @ u, (np.asarray(r, float) - p) @ u      # de part et d'autre de la coupe
            if (aq > 0) != (ar > 0):
                e = np.asarray(r, float) - np.asarray(q, float)
                ts.append(((np.asarray(q, float) - p) @ n + aq/(aq - ar)*(e @ n), tuple(e/np.hypot(*e)*np.sign(e @ u))))
        ts.sort()
        murs = [(A, B) for A, B in zip(ts[0::2], ts[1::2])]
        ts = [t for t, _ in ts]
        dedans = [(max(A, -b/2), min(B, b/2)) for A, B in zip(ts[0::2], ts[1::2]) if min(B, b/2) > max(A, -b/2) + 1e-9]
        if dedans:
            out[i, 0] = sum(B - A for A, B in dedans)
            out[i, 1], out[i, 2] = dedans[0][0], dedans[-1][1]
            bouts = {5: [B for A, B in murs if min(B[0], b/2) > max(A[0], -b/2) + 1e-9][-1], 7: [A for A, B in murs if min(B[0], b/2) > max(A[0], -b/2) + 1e-9][0]}
        for j, k, t in ((3, 5, b/2), (4, 7, -b/2)):
            pres = [(abs(t - tb)*abs(np.dot(e, u)), e) for A, B in murs if A[0] < t < B[0] for tb, e in (A, B)]
            out[i, j] = min(x for x, _ in pres) if pres else 0.0
            out[i, k:k + 2] = min(pres)[1] if pres else bouts[k][1] if dedans else u
    return out.T


def part_torsion(x, h):
    """Part f du moment de torsion m_sn qui passe dans la dalle a la distance x d'un bord libre. Plaque epaisse (Reissner) : m_sn
    s'annule au bord sur une couche en exp(-V10.x/h) ; f = (1 - exp(-V10.x/h))/(1 - exp(-V10)), 1 a partir de h.
    h = 0,50 : f(0,05) = 0,283 ; f(0,25) = 0,829 ; f(0,50) = 1."""
    return np.minimum(1.0, (1 - np.exp(-np.sqrt(10)*x/h))/(1 - np.exp(-np.sqrt(10))))


def bords_obliques(contour):
    """Cotes du contour qui ne suivent pas la grille (ni x, ni y constant)."""
    return [(np.asarray(q, float), np.asarray(r, float)) for q, r in zip(contour, list(contour[1:]) + [contour[0]])
            if abs(q[0] - r[0]) > 1e-9 and abs(q[1] - r[1]) > 1e-9]


def _dist(P, q, r):
    """Distance d'un point au segment qr."""
    e = r - q
    t = min(1.0, max(0.0, (P - q) @ e/(e @ e)))
    return np.hypot(*(P - q - t*e))


def bord_et_maille(contour, d, p0, u, L, b, s, coupe, zones):
    """Ce que la grille change pres d'un bord : (echelle, c1, c2, part, bouts).
    echelle : beton / largeur maillee sous la bande, en moyenne glissante sur 2,5 mailles de chaque cote (bord maille a une
    demi-maille pres) ; c1, c2 : ou la torsion se lit pour chaque bord de la bande, au premier point maille en rentrant dans la bande ;
    part : 1 a moins d'une demi-maille d'un bord oblique, 0 au-dela d'une et demie (V se tire alors des moments : pres d'un bord maille en
    escalier les derivees troisiemes ne convergent pas) ; bouts : longueurs de bande, a chaque extremite sur un bord oblique, ou
    V descend a 0 (deux mailles, sans depasser le nu interieur du premier pied)."""
    n = np.array([-u[1], u[0]])
    un = np.ones((d.nx + 1)*(d.ny + 1))
    a = max(d.a, d.b)
    beton, t1, t2 = coupe[0], coupe[1], coupe[2]
    maillee = integrer_bande(d, un, p0, u, -b/2, b/2, s)
    ech = np.ones(len(s))
    if np.abs(maillee - beton).max() > 1e-6:
        w = max(1, int(round(2.5*a/(s[1] - s[0]))))
        for i in range(len(s)):
            i0, i1 = max(0, i - w), min(len(s), i + w + 1)
            ech[i] = beton[i0:i1].sum()/max(maillee[i0:i1].sum(), 1e-9)
    c = []
    for bord, sg in ((t2, 1.0), (t1, -1.0)):
        ci = np.array(bord, float)
        for i in range(len(s)):
            for r in np.linspace(1e-6, 1.5*a, 13):        # (1e-6 : un bord exactement sur celui d'un element est dedans)
                t = bord[i] - sg*min(r, max(sg*bord[i] + b/2, 0.0))
                P = np.asarray(p0) + s[i]*u + t*n
                if _interp(d, un, [P[0]], [P[1]])[0] > 0.5:
                    ci[i] = t
                    break
        c.append(ci)
    part, bouts, obl = np.zeros(len(s)), [0.0, 0.0], bords_obliques(contour)
    if obl:
        for i in range(len(s)):
            pts = [np.asarray(p0) + s[i]*u + min(max(t, t1[i]), t2[i])*n for t in np.linspace(-b/2, b/2, 5)]
            loin = min(_dist(P, q, r) for P in pts for q, r in obl)/a
            part[i] = min(1.0, max(0.0, 1.5 - loin))
        for j, (P, nu) in enumerate(((np.asarray(p0), min(z[1] for z in zones)), (np.asarray(p0) + L*u, L - max(z[0] for z in zones)))):
            if min(_dist(P, q, r) for q, r in obl) < 1e-6:
                bouts[j] = max(0.0, min(2*a, nu))
    return ech, c[0], c[1], part, bouts


def tranchant_bande(d, V, M, mun, Mi, p0, u, L, b, s, d_v, f1, f2, grille, coupe, coins):
    """Effort tranchant d'une bande. Une plaque mince laisse courir, le long d'un bord libre, un effort concentre egal au moment de
    torsion m_tn (t le long du bord, n en travers) ; l'integrale des vx, vy ne le voit pas (dalle de 6,70 x 6,70 x 0,90, pieds a 0,10 m
    du bord : 167 kN lus, 325 en plaque epaisse). La coupe de la bande traverse la couche ou il passe, quel que soit l'angle :
    V = integrale - (1 - f1).m_tn(+b/2) + (1 - f2).m_tn(-b/2) ; pres d'un bord oblique, l'integrale vient des moments :
    [M(s + dl) - M(s - dl)]/(2 dl) + m(+b/2) - m(-b/2), dl = une maille, au plus d ; m : m_sn dans la dalle, m_tn au bord.
    Chassis tourne de 30 deg, pied a 0,05 m du bord : 171 kN/m avec m_sn, 266 avec m_tn, 282 en plaque epaisse."""
    ech, c1, c2, part, bouts = grille
    n = np.array([-u[1], u[0]])
    m, bord = [], []
    for c, x, t in ((c1, coupe[3], coupe[5:7]), (c2, coupe[4], coupe[7:9])):
        X, Y = p0[0] + s*u[0] + c*n[0], p0[1] + s*u[1] + c*n[1]
        mx, my, mxy = (_interp(d, M[:, k], X, Y) for k in range(3))
        bord.append(-t[0]*t[1]*mx + t[0]*t[1]*my + (t[0]**2 - t[1]**2)*mxy)            # t.M.n, n = (-ty, tx)
        m.append(np.where(x > 0, _interp(d, mun, X, Y), bord[-1]))
    Vi = integrer_bande(d, V[:, 0]*u[0] + V[:, 1]*u[1], p0, u, -b/2, b/2, s)
    if part.max() > 0:
        k = max(1, min(4, int(d_v/(s[1] - s[0]) + 1e-9)))
        i = np.arange(len(s)); g, dr = np.maximum(i - k, 0), np.minimum(i + k, len(s) - 1)
        Vi = (1 - part)*Vi + part*((Mi[dr] - Mi[g])/(s[dr] - s[g]) + m[0] - m[1])
    Vi = au_coin(s, Vi*ech - (1 - f1)*bord[0] + (1 - f2)*bord[1], coins)
    if bouts[0] > 0:
        z = s < bouts[0]
        Vi[z] = np.interp(bouts[0], s, Vi)*s[z]/bouts[0]
    if bouts[1] > 0:
        z = s > L - bouts[1]
        Vi[z] = np.interp(L - bouts[1], s, Vi)*np.maximum(L - s[z], 0.0)/bouts[1]
    return Vi


def coins_sous_la_bande(contour, d, h, p0, u, L, b, s, beton):
    """Les angles rentrants du contour sous une bande : [(s du coin, demi-longueur w, sens)]. w = une maille, ou h/2 ; sens = +1 si le
    beton se retrecit apres le coin, -1 avant, 0 s'il ne change pas (coin hors de la bande)."""
    a, n = max(d.a, d.b), np.array([-u[1], u[0]])
    P = [np.asarray(q, float) for q in contour]
    aire2 = sum(p[0]*q[1] - q[0]*p[1] for p, q in zip(P, P[1:] + P[:1]))
    out, w = [], max(a, h/2)
    for i, q in enumerate(P):
        e, f = q - P[i - 1], P[(i + 1) % len(P)] - q
        if (e[0]*f[1] - e[1]*f[0])*np.sign(aire2) >= -1e-9:
            continue
        sc, tc = (q - p0) @ u, (q - p0) @ n
        if abs(tc) < b/2 + a/2 and -w < sc < L + w:
            db = np.interp(min(max(sc + w, 0), L), s, beton) - np.interp(min(max(sc - w, 0), L), s, beton)
            out.append((float(sc), w, 0 if abs(tc) > b/2 or abs(db) < 1e-6 else int(-np.sign(db))))
    return sorted(out)


def au_coin(s, V, coins):
    """V (kN) passe sans saut un angle rentrant ; une plaque mince en fait un creux et une pointe qui montent quand la maille s'affine.
    Entre deux lectures a w du coin : deux droites jusqu'a la valeur au coin, prolongee du cote de la section reduite si V y monte."""
    out = np.array(V, float)
    v = lambda x: float(np.interp(min(max(x, s[0]), s[-1]), s, V))
    for i, (sc, w, sens) in enumerate(coins):
        a0 = max([s[0], sc - w] + [q + r/2 for q, r, _ in coins[:i] if q + r > sc - w])
        a1 = min([s[-1], sc + w] + [q - r/2 for q, r, _ in coins[i + 1:] if q - r < sc + w])
        if sens == 0:
            vc = v(a0) + (v(a1) - v(a0))*(min(max(sc, a0), a1) - a0)/(a1 - a0)
        else:
            pres, loin = (v(a1), v(a1 + w)) if sens > 0 else (v(a0), v(a0 - w))
            vc = 2*pres - loin if pres*loin > 0 and abs(pres) > abs(loin) else pres
        for j in np.flatnonzero((s > a0) & (s < a1)):
            out[j] = v(a0) + (vc - v(a0))*(s[j] - a0)/(sc - a0) if s[j] <= sc else vc + (v(a1) - vc)*(s[j] - sc)/(a1 - sc)
    return out


class AuPoint:
    """Lecture des moments au point (mx, my aux noeuds) pres d'un plot coule en place ou d'un angle rentrant du contour. Le moment y
    est un pic qui monte sans fin quand la maille s'affine, et la moyenne au noeud melange la dalle et le plot : a moins de 0,50 m
    d'un plot ou de l'angle, il se lit dans les elements de la dalle seulement, en moyenne sur 0,50 m en travers des barres (le
    long de y pour mx). La fenetre, centree sur le noeud, reste sur les aretes de la dalle et s'arrete au coin. Dalle de
    8 x 8 x 0,40, plots de 1,50 : 182 (maille 0,20) et 191 kNm/m (0,10) au lieu de 130 et 365 ; plaque a mailles sur le bord
    des plots : 173."""
    MOY = 0.50

    def __init__(self, contour, d, coules):
        nnx, nny = d.nx + 1, d.ny + 1
        self.d = d
        self.mince = d.De <= d.De.min()*(1 + 1e-9) if len(coules) else np.ones(len(d.De), bool)
        c = {(int(i), int(j)) for i, j in zip(d.I[self.mince], d.J[self.mince])}
        self.actif = np.zeros((nny, nnx), bool)
        for i, j in c:
            self.actif[j:j+2, i:i+2] = True
        s = [np.asarray(p, float) for p in contour]
        orient = np.sign(sum(p[0]*q[1] - q[0]*p[1] for p, q in zip(s, s[1:] + s[:1])))
        angles = [q for p, q, r in zip(s[-1:] + s[:-1], s, s[1:] + s[:1])
                  if orient*((q[0] - p[0])*(r[1] - q[1]) - (q[1] - p[1])*(r[0] - q[0])) < -1e-9]
        self.poids = None
        if not len(coules) and not angles:
            return
        X, Y = d.x0 + np.arange(nnx)*d.a, d.y0 + np.arange(nny)*d.b
        cotes = [(np.asarray(p, float), np.asarray(q, float)) for pl in coules for p, q in zip(pl, list(pl[1:]) + [pl[0]])]
        zone = np.zeros((nny, nnx), bool)
        for j in range(nny):
            for i in range(nnx):
                P = np.array([X[i], Y[j]])
                zone[j, i] = self.actif[j, i] and min([_dist(P, p, q) for p, q in cotes] + [np.hypot(*(P - q)) for q in angles]) <= self.MOY + 1e-9
        coupe_y, coupe_x = np.zeros((nny, nnx), bool), np.zeros((nny, nnx), bool)
        for q in [np.asarray(p, float) for pl in coules for p in pl] + angles:
            loin = sorted((np.hypot((X[i] - q[0])/d.a, (Y[j] - q[1])/d.b), j, i) for i in range(nnx) for j in range(nny)
                          if abs(X[i] - q[0]) < 2*d.a and abs(Y[j] - q[1]) < 2*d.b)
            trois = [z for z in loin if z[0] < 1.5 and sum((z[2] + k, z[1] + l) in c for k in (-1, 0) for l in (-1, 0)) == 3]
            _, jc, ic = (trois or loin)[0]
            coupe_y[jc, np.abs(X - X[ic]) <= self.MOY + 1e-9] = True
            coupe_x[np.abs(Y - Y[jc]) <= self.MOY + 1e-9, ic] = True
        # poids de chaque moyenne sur le debut et la fin des aretes : mx le long de y (arete (i, j)-(i, j+1)), my le long de x
        self.poids = []
        for sens in ("y", "x"):
            lignes, col, val, noeuds = [], [], [], []
            n_, pas, coupe = (d.ny, d.b, coupe_y) if sens == "y" else (d.nx, d.a, coupe_x)
            for j, i in zip(*np.nonzero(zone)):
                k, l = (j, i) if sens == "y" else (i, j)                   # k : rang le long de la ligne ; l : la ligne
                arete = (lambda a: (l - 1, a) in c or (l, a) in c) if sens == "y" else (lambda a: (a, l - 1) in c or (a, l) in c)
                coupee = lambda a: coupe[a, l] if sens == "y" else coupe[l, a]
                bas, haut = k, k
                while bas > 0 and arete(bas - 1) and not (bas != k and coupee(bas)):
                    bas -= 1
                while haut < n_ and arete(haut) and not (haut != k and coupee(haut)):
                    haut += 1
                m = self.MOY/pas
                for lo, hi in ([(bas, haut)] if not coupee(k) else [(bas, k), (k, haut)]):
                    if hi <= lo:
                        continue
                    a = min(max(k - m/2, lo), max(lo, hi - m)); b = min(a + m, hi)
                    r = len(noeuds); noeuds.append(j*nnx + i)
                    for e in range(int(np.floor(a + 1e-9)), int(np.ceil(b - 1e-9))):
                        u, v = max(a, e) - e, min(b, e + 1) - e
                        w1 = (v*v - u*u)/2/(b - a); w0 = (v - u)/(b - a) - w1
                        num = e*nnx + l if sens == "y" else l*d.nx + e
                        lignes += [r, r]; col += [2*num, 2*num + 1]; val += [w0, w1]
            taille = 2*(d.ny*nnx if sens == "y" else nny*d.nx)
            self.poids.append((np.array(noeuds, int), sp.csr_matrix((val, (lignes, col)), shape=(len(noeuds), taille))))

    def lire(self, x, M):
        """mx, my aux noeuds (nny x nnx) d'une solution x ; M : champs_noeuds (garde dans un plot coule et loin des coins)."""
        d = self.d
        nnx, nny = d.nx + 1, d.ny + 1
        coins = []
        ue = x[d.edofs[self.mince]]; De = d.De[self.mince]; I, J = d.I[self.mince], d.J[self.mince]
        for u, v in _COINS:
            _, _, _, pxx, pyy, _ = _basis(u*d.a, v*d.b)
            wxx, wyy = ue @ (pxx @ d.Ci), ue @ (pyy @ d.Ci)
            coins.append((-De*(wxx + d.nu*wyy), -De*(wyy + d.nu*wxx)))
        out = []
        for comp in (0, 1):
            nod, cnt = np.zeros(nnx*nny), np.zeros(nnx*nny)
            for ci, (u, v) in enumerate(_COINS):
                np.add.at(nod, (J + v)*nnx + I + u, coins[ci][comp]); np.add.at(cnt, (J + v)*nnx + I + u, 1)
            m = np.where(cnt > 0, nod/np.maximum(cnt, 1), M[:, comp])
            if self.poids is not None:
                noeuds, W = self.poids[comp]
                taille = W.shape[1]//2
                deb, fin, n = np.zeros(taille), np.zeros(taille), np.zeros(taille)
                if comp == 0:                             # aretes verticales : bord gauche (coins 0, 3), bord droit (1, 2)
                    cote = ((J*nnx + I, 0, 3), (J*nnx + I + 1, 1, 2))
                else:                                     # aretes horizontales : dessous (0, 1), dessus (3, 2)
                    cote = ((J*d.nx + I, 0, 1), ((J + 1)*d.nx + I, 3, 2))
                for num, c0, c1 in cote:
                    np.add.at(deb, num, coins[c0][comp]); np.add.at(fin, num, coins[c1][comp]); np.add.at(n, num, 1)
                f = np.zeros(2*taille)
                f[0::2], f[1::2] = deb/np.maximum(n, 1), fin/np.maximum(n, 1)
                lu = {}
                for k, v in zip(noeuds, W @ f):           # (deux fenetres a un coin : la plus forte)
                    if k not in lu or abs(v) > abs(lu[k]):
                        lu[k] = v
                m[list(lu)] = list(lu.values())
            out.append(m.reshape(nny, nnx))
        return out


def efforts(contour, h, k_liste, chassis, plaque, R_jeux, centre=None, beta=0.0, maille=0.20,
            E=32800.0, c2_rapport=0.1, gamma_beton=25.0, plaques=None, plots=None, largeur=0.5, d_v=None):
    """Efforts ELS pour le ferraillage : memes cas que la contrainte de contact (PP + plots + reactions,
    toutes les positions de tous les jeux, sol en compression seule), pour chaque k de k_liste
    (C2 = c2_rapport x k, comme le module), puis enveloppe.
    Renvoie un dict :
      bandes : par bande (BX1, BX2, BY1, BY2 : largeur `largeur`, axe par les pieds) : s (m), beton (largeur de
               beton sous la bande, m), Mmax, Mmin (kNm, integres sur ce beton), Vabs (kN) ; M_plus, M_moins = maxi et mini le long de la
               bande hors des plots coules en place (donc au nu du plot) ; M_plus_plot, M_moins_plot = dans
               les plots coules (information : section plus haute) ; V_d = |V| le plus fort par metre de beton a d ou
               plus du nu des zones chargees (plaque, carre de diffusion, ou plot coule entier) ; cas_M_plus, cas_M_moins,
               cas_V_d = (nom du cas, k) qui donnent chacune de ces valeurs ;
      noeuds : en chaque noeud, enveloppe des moments au point (kNm/m, comme la carte 2D de SCIA ; au bord d'un
               plot coule et a un angle rentrant : AuPoint) :
               inf_x = mx maxi, sup_x = mx mini, inf_y = my maxi, sup_y = my mini ;
      extremes : les plus forts de ces moments sur la dalle, hors plots coules ; a comparer a la carte 2D de
               SCIA ;
      grille : nx, ny (noeuds par ligne et par colonne), x0, y0, a, b, actif (noeuds de la dalle hors
               plots coules) ;
      pieds : centres des surfaces d'appui P1 a P4 ; largeur : largeur des bandes."""
    if d_v is None:
        d_v = h - 0.06
    res = None
    for k in k_liste:
        m = _modele(contour, h, k, chassis, plaque, R_jeux, centre, beta, maille, E, c2_rapport*k,
                    gamma_beton, plaques, plots)
        d = m["dalle"]
        cen = [centre_poly(p) for p in m["appuis"]]
        a, b = m["chassis"]
        bandes = bandes_integration(contour, m["centre"][0], m["centre"][1], a, b, beta, largeur, centres=cen)
        coules = m["plots"] if m["type_plot"] == "coule" else []
        geo = []
        for bd in bandes:
            p0, p1 = np.asarray(bd["debut"], float), np.asarray(bd["fin"], float)
            L = np.linalg.norm(p1 - p0); u = (p1 - p0)/L
            s = np.arange(0.0, L + 1e-9, maille/4)
            inter = []
            for i in bd["pieds"]:
                proj = [(np.asarray(v, float) - p0) @ u for v in m["zones_chargees"][i]]
                inter.append((min(proj), max(proj)))
            ok_v = np.all([(s <= s1 - d_v + 1e-9) | (s >= s2 + d_v - 1e-9) for s1, s2 in inter], axis=0)
            dans_pl = np.zeros(len(s), bool)              # axe de la bande dans un plot coule
            for q in coules:
                dans_pl |= in_poly(p0[0] + s*u[0], p0[1] + s*u[1], q)
            coupe = coupe_bande(contour, p0, u, L, largeur, s)
            porte = coupe[0] >= largeur/4 - 1e-9          # (assez de beton pour y lire un effort par metre)
            bord = (coupe[0], porte, part_torsion(coupe[3], h), part_torsion(coupe[4], h),
                    bord_et_maille(contour, d, p0, u, L, largeur, s, coupe, inter), coupe,
                    coins_sous_la_bande(contour, d, h, p0, u, L, largeur, s, coupe[0]))
            geo.append((bd, p0, u, s, ok_v & porte, dans_pl, L, bord))
        nnx, nny = d.nx + 1, d.ny + 1
        au_point = AuPoint(contour, d, coules)
        actif = au_point.actif                            # noeuds qui touchent la dalle ; dans un plot coule : exclus
        sol = d.resoudre(m["Fs"])
        if res is None:
            moins, plus = np.full((nny, nnx), np.inf), np.full((nny, nnx), -np.inf)
            res = {"bandes": [{"nom": bd["nom"], "debut": bd["debut"], "fin": bd["fin"], "s": s,
                               "Mmax": np.full(len(s), -np.inf), "Mmin": np.full(len(s), np.inf),
                               "Vabs": np.zeros(len(s)), "ok_v": ok_v, "dans_plot": dans_pl, "beton": bord[0], "porte": bord[1],
                               "dim": {"M_plus": (-np.inf, None, None), "M_moins": (np.inf, None, None),
                                       "V_d": (-np.inf, None, None)}}
                              for bd, p0, u, s, ok_v, dans_pl, L, bord in geo],
                   "noeuds": {"inf_x": plus.copy(), "sup_x": moins.copy(), "inf_y": plus.copy(), "sup_y": moins.copy()},
                   "extremes": {"inf_x": -np.inf, "inf_y": -np.inf, "sup_x": np.inf, "sup_y": np.inf},
                   "grille": {"nx": nnx, "ny": nny, "x0": d.x0, "y0": d.y0, "a": d.a, "b": d.b, "actif": actif},
                   "pieds": cen, "largeur": largeur}
        no, ex = res["noeuds"], res["extremes"]
        noms = noms_cas(m["cas"])
        for ic, sl in enumerate(sol):
            M, V = champs_noeuds(d, sl["x"])
            for rb, (bd, p0, u, s, ok_v, dans_pl, L, (beton, porte, f1, f2, grille, coupe, coins)) in zip(res["bandes"], geo):
                muu, mnn, mun = _rot_moments(M, u)
                Mi = integrer_bande(d, muu, p0, u, -bd["largeur"]/2, bd["largeur"]/2, s)
                Vi = tranchant_bande(d, V, M, mun, Mi, p0, u, L, bd["largeur"], s, d_v, f1, f2, grille, coupe, coins)
                Mi = Mi*grille[0]
                rb["Mmax"] = np.maximum(rb["Mmax"], Mi); rb["Mmin"] = np.minimum(rb["Mmin"], Mi)
                rb["Vabs"] = np.maximum(rb["Vabs"], np.abs(Vi))
                hp = ~dans_pl
                for cle_, v_, plus in (("M_plus", Mi[hp].max(), True), ("M_moins", Mi[hp].min(), False),
                                       ("V_d", (np.abs(Vi)[ok_v]*(bd["largeur"]/beton[ok_v])).max() if ok_v.any() else 0.0, True)):
                    if (v_ > rb["dim"][cle_][0] + 1e-9) if plus else (v_ < rb["dim"][cle_][0] - 1e-9):
                        rb["dim"][cle_] = (float(v_), noms[ic], k)
            mx, my = au_point.lire(sl["x"], M)
            no["inf_x"] = np.maximum(no["inf_x"], mx); no["sup_x"] = np.minimum(no["sup_x"], mx)
            no["inf_y"] = np.maximum(no["inf_y"], my); no["sup_y"] = np.minimum(no["sup_y"], my)
            ex["inf_x"] = max(ex["inf_x"], float(mx[actif].max())); ex["sup_x"] = min(ex["sup_x"], float(mx[actif].min()))
            ex["inf_y"] = max(ex["inf_y"], float(my[actif].max())); ex["sup_y"] = min(ex["sup_y"], float(my[actif].min()))
    for rb in res["bandes"]:
        hp, dp = ~rb["dans_plot"], rb["dans_plot"]
        rb["M_plus"] = float(rb["Mmax"][hp].max()); rb["M_moins"] = float(rb["Mmin"][hp].min())
        rb["M_plus_plot"] = float(rb["Mmax"][dp].max()) if dp.any() else None
        rb["M_moins_plot"] = float(rb["Mmin"][dp].min()) if dp.any() else None
        i = int(np.argmax(np.where(rb["ok_v"], rb["Vabs"]/np.maximum(rb["beton"], 1e-9), -1.0)))
        rb["V_d"], rb["b_V_d"] = (float(rb["Vabs"][i]), float(rb["beton"][i])) if rb["ok_v"].any() else (0.0, largeur)
        rb["cas_M_plus"], rb["cas_M_moins"], rb["cas_V_d"] = (rb["dim"][c][1:] for c in ("M_plus", "M_moins", "V_d"))
    return res


def _troncons(masque):
    """Troncons [i0, i1] (indices) ou masque est vrai."""
    out, i = [], 0
    while i < len(masque):
        if masque[i]:
            j = i
            while j + 1 < len(masque) and masque[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def _fusion(rects, cles=("x0", "x1", "y0", "y1")):
    """Fusionne les rectangles qui se chevauchent (garde l'aire cumulee et le m_dim le plus fort)."""
    rects = [dict(r) for r in rects]
    fusion = True
    while fusion:
        fusion = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                A, B = rects[i], rects[j]
                if (A["x0"] < B["x1"] - 1e-9 and B["x0"] < A["x1"] - 1e-9
                        and A["y0"] < B["y1"] - 1e-9 and B["y0"] < A["y1"] - 1e-9):
                    rects[i] = {"x0": min(A["x0"], B["x0"]), "x1": max(A["x1"], B["x1"]),
                                "y0": min(A["y0"], B["y0"]), "y1": max(A["y1"], B["y1"]),
                                "aire": A["aire"] + B["aire"], "m_dim": max(A["m_dim"], B["m_dim"])}
                    del rects[j]
                    fusion = True
                    break
            if fusion:
                break
    return rects


def principe_armatures(ef, contour, mRd, ancrage=0.80, echelle=None):
    """Principe d'armatures avec le treillis choisi (barres en x et en y, en bas et en haut).
    mRd : moment repris par le treillis, en kNm/m (> 0), par face et direction {"inf_x", "inf_y", "sup_x",
          "sup_y"} ; dans le module, il vient du moteur du module Dalles.
    echelle : rapport SCIA / module par face et direction (1 par defaut) : le module donne la forme, SCIA le
          niveau. Les moments du module sont multiplies par ce rapport.
    1. Bandes sous les pieds (BX : barres en x, BY : barres en y, largeur choisie 0,50 ou 1,00 m). Le long de
       la bande, la ou le moment de la bande par metre de BETON (M / beton sous la bande) depasse mRd : renfort de bande, sur toute
       la largeur de la bande, de la limite + ancrage de chaque cote, sans sortir de la bande. Hors plots coules
       en place (dans le plot, la section est plus haute). m_dim = le plus grand M / beton du troncon.
    2. Hors des bandes : la ou le moment au point (noeuds ; mx pour les barres en x, my pour les barres en y)
       depasse mRd : zone rouge. Chaque groupe de noeuds voisins donne un renfort local : rectangle parallele
       aux barres, une demi-maille autour des noeuds, + ancrage de chaque cote dans le sens des barres, sans
       sortir de la dalle ; rectangles qui se chevauchent fusionnes ; m_dim = le plus grand moment du groupe.
       Une bande ne couvre que ses barres : les noeuds d'une bande BX sont exclus pour les barres en x
       seulement. Noeuds des plots coules : exclus.
    Renvoie {"bandes": [dict(bande, cle, s0, s1, x0, x1, y0, y1, m_dim)], "locaux": {cle: [dict(x0, x1, y0, y1,
    aire (m2 de noeuds rouges), m_dim)]}} ; x0..y1 : rectangle englobant (bande non tournee : rectangle exact)."""
    from scipy import ndimage
    echelle = echelle or {}
    xs, ys = [p[0] for p in contour], [p[1] for p in contour]
    X0, X1, Y0, Y1 = min(xs), max(xs), min(ys), max(ys)
    g = ef["grille"]
    nnx, nny = g["nx"], g["ny"]
    X = g["x0"] + np.arange(nnx)[None, :]*g["a"] + 0*np.arange(nny)[:, None]
    Y = g["y0"] + np.arange(nny)[:, None]*g["b"] + 0*np.arange(nnx)[None, :]
    out = {"bandes": [], "locaux": {}}
    dans_bande = {"x": np.zeros((nny, nnx), bool), "y": np.zeros((nny, nnx), bool)}
    for bd in ef["bandes"]:
        sens = "x" if bd["nom"].startswith("BX") else "y"
        p0, p1 = np.asarray(bd["debut"], float), np.asarray(bd["fin"], float)
        L = np.linalg.norm(p1 - p0); u = (p1 - p0)/L; n = np.array([-u[1], u[0]])
        b = ef["largeur"]
        T = (X - p0[0])*n[0] + (Y - p0[1])*n[1]; S = (X - p0[0])*u[0] + (Y - p0[1])*u[1]
        dans_bande[sens] |= (np.abs(T) <= b/2 + 1e-9) & (S >= -1e-9) & (S <= L + 1e-9)
        s = bd["s"]
        for face in ("inf", "sup"):
            cle = f"{face}_{sens}"
            m = np.where(bd["porte"], (bd["Mmax"] if face == "inf" else -bd["Mmin"])/np.maximum(bd["beton"], 1e-9), 0.0)*echelle.get(cle, 1.0)
            dep = (m > mRd[cle] + 1e-9) & ~bd["dans_plot"]
            for i0, i1 in _troncons(dep):
                s0, s1 = max(0.0, s[i0] - ancrage), min(L, s[i1] + ancrage)
                c = [p0 + s0*u + n*b/2, p0 + s1*u + n*b/2, p0 + s1*u - n*b/2, p0 + s0*u - n*b/2]
                out["bandes"].append({"bande": bd["nom"], "cle": cle, "s0": s0, "s1": s1,
                                      "x0": min(v[0] for v in c), "x1": max(v[0] for v in c),
                                      "y0": min(v[1] for v in c), "y1": max(v[1] for v in c),
                                      "m_dim": float(m[i0:i1 + 1].max())})
    # fusion des troncons d'une meme bande qui se chevauchent
    fus = []
    for r in out["bandes"]:
        if fus and fus[-1]["bande"] == r["bande"] and fus[-1]["cle"] == r["cle"] and r["s0"] <= fus[-1]["s1"] + 1e-9:
            f = fus[-1]
            f["s1"] = max(f["s1"], r["s1"]); f["m_dim"] = max(f["m_dim"], r["m_dim"])
            for k_, fn in (("x0", min), ("y0", min), ("x1", max), ("y1", max)):
                f[k_] = fn(f[k_], r[k_])
        else:
            fus.append(dict(r))
    out["bandes"] = fus
    for cle in ("inf_x", "inf_y", "sup_x", "sup_y"):
        v = ef["noeuds"][cle]
        m = (v if cle.startswith("inf") else -v)*echelle.get(cle, 1.0)
        rouge = (m > mRd[cle] + 1e-9) & g["actif"] & ~dans_bande[cle[-1]]
        lab, nb = ndimage.label(rouge)
        rects = []
        for k in range(1, nb + 1):
            jj, ii = np.nonzero(lab == k)
            r = {"x0": max(X0, g["x0"] + (ii.min() - 0.5)*g["a"]), "x1": min(X1, g["x0"] + (ii.max() + 0.5)*g["a"]),
                 "y0": max(Y0, g["y0"] + (jj.min() - 0.5)*g["b"]), "y1": min(Y1, g["y0"] + (jj.max() + 0.5)*g["b"]),
                 "aire": len(ii)*g["a"]*g["b"], "m_dim": float(m[jj, ii].max())}
            lo, hi, LO, HI = ("x0", "x1", X0, X1) if cle.endswith("x") else ("y0", "y1", Y0, Y1)
            r[lo] = max(LO, r[lo] - ancrage); r[hi] = min(HI, r[hi] + ancrage)
            rects.append(r)
        out["locaux"][cle] = sorted(_fusion(rects), key=lambda r: (round(r["y0"], 6), round(r["x0"], 6)))
    return out


def sensibilite_k(contour, h, k_liste, chassis, plaque, R_jeux, **kw):
    """Valeurs dimensionnantes (toutes positions, tous jeux) pour chaque k."""
    lignes = []
    for k in k_liste:
        r = verifier(contour, h, k, chassis, plaque, R_jeux, **kw)
        lignes.append({"k": k,
                       "sigma_max": max(x["sigma_max"] for x in r),
                       "w_max": max(x["w_max"] for x in r),
                       "decolle": max(x["decolle"] for x in r),
                       "m_pos": max(x["m_pos"] for x in r),
                       "m_neg": min(x["m_neg"] for x in r)})
    return lignes


def proposer_rectangle(Lx, Ly, h, k, chassis, plaque, R_jeux, ecart=(0.0, 0.0), beta=0.0,
                       lim=0.5*KG_CM2, pas=0.05, dmax=6.0, maille=0.25, **kw):
    """Plus petit agrandissement d (multiple de pas, ajoute de chaque cote) tel que sigma max <= lim.
    Le chassis garde sa position par rapport au centre. Maille 0,25 m (une maille de 0,50 m peut
    sous-estimer de 4 % quand la plaque fait 0,50 m). Avec plusieurs k : prendre le k le plus raide."""
    def smax(d):
        L1, L2 = Lx + 2*d, Ly + 2*d
        r = verifier([(0, 0), (L1, 0), (L1, L2), (0, L2)], h, k, chassis, plaque, R_jeux,
                     centre=(L1/2 + ecart[0], L2/2 + ecart[1]), beta=beta, maille=maille, **kw)
        return max(x["sigma_max"] for x in r)
    lo, hi = 0, int(round(dmax/pas))
    if smax(0) <= lim:
        return 0.0, smax(0)
    if smax(hi*pas) > lim:
        return None, smax(hi*pas)
    while hi - lo > 1:
        mid = (lo + hi)//2
        if smax(mid*pas) <= lim:
            hi = mid
        else:
            lo = mid
    return hi*pas, smax(hi*pas)


# ---------------------------------------------------------------- tests
def _rect(Lx, Ly):
    return [(0, 0), (Lx, 0), (Lx, Ly), (0, Ly)]


if __name__ == "__main__":
    import time
    E, nu, k, h = 32800.0, 0.2, 12.0, 0.5
    D = E*1000*h**3/(12*(1-nu*nu))
    jeux = [(350, 440, 440, 350), (150, 150, 550, 550), (135, 100, 800, 135)]

    # T1 - charge uniforme : sigma = q partout
    d = Dalle(_rect(8, 8), h, k)
    s = d.resoudre([d.charge(q_uniforme=12.5)])[0]["sigma"]
    print(f"T1  uniforme 12,5 kPa : sigma = {s.min():.3f} a {s.max():.3f} kPa (attendu 12,5 +/- 0,2 %)")

    # T2 - charge ponctuelle sur grande dalle : Hertz w0 = P/(8 sqrt(kD)), sigma = P/(8 l^2)
    d = Dalle(_rect(28, 28), h, k)
    F = np.zeros(d.ndof)
    c = (d.ny//2)*(d.nx+1) + d.nx//2
    F[3*c] = 1000.0
    s = d.resoudre([F], sans_traction=False)[0]["sigma"]   # theorie elastique lineaire
    hertz = 1000.0/(8*np.sqrt(k*1000*D))*k*1000
    print(f"T2  Hertz P = 1000 kN : sigma max = {s[c]:.2f} kPa ; theorie {hertz:.2f} kPa ({100*(s[c]/hertz-1):+.2f} %)")

    # T3 - limite rigide (E x 1000), calcul LINEAIRE (traction admise) : 77,4 / -15,9 kPa a la main
    r = verifier(_rect(8, 8), h, k, (6, 6), (0.5, 0.5), [jeux[2]], E=E*1000, sans_traction=False)
    print(f"T3  rigide lineaire jeu 3 : sigma max = {r[0]['sigma_max']:.1f} ; min = {r[0]['sigma_min_lin']:.1f} kPa (attendu 77,4 / -15,9)")

    # T4 - dalle type NDC_TYPE : 8 x 8 x 0,50, k = 12, chassis 6 x 6 centre, plaques 0,5 x 0,5
    t = time.time()
    r = verifier(_rect(8, 8), h, k, (6, 6), (0.5, 0.5), jeux)
    dt = time.time() - t
    print(f"T4  dalle type ({len(r)} cas, {dt:.2f} s) :")
    for j in (1, 2, 3):
        rr = [x for x in r if x["jeu"] == j]
        m = max(x["sigma_max"] for x in rr)
        print(f"    jeu {j} ({len(rr)} positions) : sigma max = {m:.1f} kPa = {m/KG_CM2:.2f} kg/cm2 ; "
              f"w max = {max(x['w_max'] for x in rr):.2f} mm ; decolle = {max(x['decolle'] for x in rr):.1f} %")
    pl_type = [plate_poly(x, y, 0.5, 0.5) for x, y in legs(4, 4, 6, 6)]
    print(f"    distance mini plaque-bord = {distance_plaques_bord(_rect(8, 8), pl_type)[0]:.3f} m")
    equilibre = list(r)

    # T4c - idem T4 jeu 3 avec C2x = C2y = k/10 = 1,2 MN/m (valeurs exportees dans le SAF)
    r = verifier(_rect(8, 8), h, k, (6, 6), (0.5, 0.5), [jeux[2]], c2=k/10)
    print(f"T4c dalle type jeu 3 avec C2 = k/10 : sigma max = {max(x['sigma_max'] for x in r):.1f} kPa")

    # T4b - grue decalee de +0,25 m en x et en y, jeu 3
    r = verifier(_rect(8, 8), h, k, (6, 6), (0.5, 0.5), [jeux[2]], centre=(4.25, 4.25))
    print(f"T4b grue decalee (+0,25 ; +0,25), jeu 3 : sigma max = {max(x['sigma_max'] for x in r):.1f} kPa sur {len(r)} positions")

    # T5 - poids propre seul (reactions nulles) : sigma = 25 x h partout
    r = verifier(_rect(8, 8), h, k, (6, 6), (0.5, 0.5), [(0, 0, 0, 0)])
    print(f"T5  poids propre seul, dalle type : {len(r)} cas ; sigma = {r[0]['sigma_min_lin']:.2f} a "
          f"{r[0]['sigma_max']:.2f} kPa (25 x h = {25*h:.1f} kPa)")

    # T7 - dalle en L, chassis 4,5 x 4,5 tourne de 30 deg, plaques 0,6 x 0,6
    Lc = [(0, 0), (12, 0), (12, 7), (7, 7), (7, 12), (0, 12)]
    r = verifier(Lc, h, k, (4.5, 4.5), (0.6, 0.6), jeux, centre=(4.2, 4.2), beta=30.0)
    pl = [plate_poly(x, y, 0.6, 0.6, 30.0) for x, y in legs(4.2, 4.2, 4.5, 4.5, 30.0)]
    dmin, dedans = distance_plaques_bord(Lc, pl)
    print(f"T7  dalle en L, chassis tourne 30 deg : {len(r)} positions ; sigma max = {max(x['sigma_max'] for x in r):.1f} kPa ; "
          f"plaques dedans = {dedans} ; distance mini = {dmin:.3f} m")
    equilibre += r

    # T8 - limite rigide en compression seule
    r = verifier(_rect(8, 8), h, k, (6, 6), (0.5, 0.5), [jeux[2]], E=E*1000)
    print(f"T8  rigide compression seule jeu 3 : sigma max = {r[0]['sigma_max']:.1f} kPa ; decolle = {r[0]['decolle']:.1f} % ; "
          f"{r[0]['iterations']} iterations (calcul rigide sans traction independant : 79,2 kPa, 7 %)")
    equilibre += r

    # T12 - surfaces d'appui de forme quelconque (comme la bibliotheque des chassis), dalle type, 3 jeux
    def platine_45(xc, yc, sx, sy, a_trav, b_long):
        u = np.array([sx, sy])/np.sqrt(2); v = np.array([-sy, sx])/np.sqrt(2)
        c = np.array([xc, yc])
        return [tuple(c + i*b_long/2*u + j*a_trav/2*v) for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    signes = [(-1, 1), (1, 1), (1, -1), (-1, -1)]          # P1 haut-gauche ... P4 bas-gauche
    centres = legs(4, 4, 6, 6)
    pl45 = [platine_45(x, y, sx, sy, 0.58, 0.40) for (x, y), (sx, sy) in zip(centres, signes)]
    r45 = verifier(_rect(8, 8), h, k, (6, 6), (0.5, 0.5), jeux, plaques=pl45)
    ang = np.linspace(0, 2*np.pi, 49)[:-1]
    plc = [[(x + 0.25*np.cos(t), y + 0.25*np.sin(t)) for t in ang] for x, y in centres]
    rc = verifier(_rect(8, 8), h, k, (6, 6), (0.5, 0.5), jeux, plaques=plc)
    aire48 = aire(plc[0])
    print(f"T12 platines 0,58 x 0,40 a 45 deg : sigma max = {max(x['sigma_max'] for x in r45):.1f} kPa ; "
          f"distance mini = {distance_plaques_bord(_rect(8, 8), pl45)[0]:.3f} m")
    print(f"T12 platines rondes D 0,50 (48 cotes, aire {aire48:.4f} m2) : sigma max = {max(x['sigma_max'] for x in rc):.1f} kPa ; "
          f"distance mini = {distance_plaques_bord(_rect(8, 8), plc)[0]:.3f} m")
    equilibre += r45 + rc
    e = 0.10                                                # excentrement radial (vers l'exterieur)
    cen_e = [(x + sx*e/np.sqrt(2), y + sy*e/np.sqrt(2)) for (x, y), (sx, sy) in zip(centres, signes)]
    bs = bandes_integration(_rect(8, 8), 4, 4, 6, 6, 0.0, 1.0, centres=cen_e)
    f3 = lambda v: f"{round(v, 6) + 0.0:.3f}"
    print("T12 bandes, excentrement radial 0,10 m : " + " ; ".join(
        f"{x['nom']} ({f3(x['debut'][0])}, {f3(x['debut'][1])}) -> ({f3(x['fin'][0])}, {f3(x['fin'][1])})" for x in bs))

    # T13 - plots 2,00 x 2,00 x 0,35 m sous les pieds, dalle type, 3 jeux. Charge sur le carre de diffusion
    #       dans les deux cas ; plots coules en place : dalle plus epaisse sous le plot (raideur comptee)
    for nom, typ in (("prefabriques", "prefabrique"), ("coules en place", "coule")):
        r = verifier(_rect(8, 8), h, k, (6, 6), (0.5, 0.5), jeux, plots=(typ, 2.0, 2.0, 0.35))
        sj = [max(x["sigma_max"] for x in r if x["jeu"] == j) for j in (1, 2, 3)]
        print(f"T13 plots {nom} : sigma max = {sj[0]:.1f} / {sj[1]:.1f} / {sj[2]:.1f} kPa (jeux 1 / 2 / 3) ; "
              f"w max = {max(x['w_max'] for x in r):.2f} mm ; decolle = {max(x['decolle'] for x in r):.1f} %")
        equilibre += r
    v = [max(x["sigma_max"] for x in verifier(_rect(12, 12), 0.4, 30.0, (6, 6), (0.5, 0.5), jeux, plots=pt))
         for pt in (None, ("prefabrique", 2.0, 2.0, 0.35), ("coule", 2.0, 2.0, 0.35))]
    print(f"T13 dalle 12 x 12 x 0,40, k = 30 : sans plot = {v[0]:.1f} ; prefabriques = {v[1]:.1f} ; "
          f"coules en place = {v[2]:.1f} kPa")
    # controles : zone epaissie sur toute la dalle = dalle de 0,85 m ; plot bord sur bord
    ch_ = [(q, R/0.25) for q, R in zip(pl_type, jeux[2])]
    s1, s2 = [dd.resoudre([dd.charge(q_uniforme=25*0.85, plaques=ch_)])[0]["sigma"].max()
              for dd in (Dalle(_rect(8, 8), h, k, zones=[(_rect(8, 8), 0.85)]), Dalle(_rect(8, 8), 0.85, k))]
    print(f"T13 controle : zone de 0,85 m sur toute la dalle = {s1:.2f} kPa ; dalle de 0,85 m = {s2:.2f} kPa")
    print("T13 controle : plot dans la dalle = "
          + " ; ".join(f"{dans_dalle(_rect(8, 8), plate_poly(1, 1, c, c))} (cote {c:.2f} m)" for c in (2.0, 2.2)))

    # T14 - efforts ELS pour le ferraillage (dalle type, k = 2 ; 5 ; 10, C2 = k/10, maille 0,20 m, d = 0,44 m) :
    #       enveloppe des 16 positions et des 3 k. Bandes de 0,50 m (defaut) ; une ligne avec 1,00 m
    t = time.time()
    efs = {}
    for nom, pt, lg in (("bandes de 0,50 m, sans plot", None, 0.5),
                        ("bandes de 0,50 m, plots prefabriques 2,00 x 2,00 x 0,35", ("prefabrique", 2.0, 2.0, 0.35), 0.5),
                        ("bandes de 0,50 m, plots coules en place 2,00 x 2,00 x 0,35", ("coule", 2.0, 2.0, 0.35), 0.5),
                        ("bandes de 1,00 m, sans plot", None, 1.0)):
        ef = efforts(_rect(8, 8), h, (2, 5, 10), (6, 6), (0.5, 0.5), jeux, plots=pt, largeur=lg, d_v=0.44)
        efs[nom] = ef
        B = ef["bandes"]; e_ = ef["extremes"]
        sym = max(max(x["M_plus"] for x in B) - min(x["M_plus"] for x in B),
                  max(x["M_moins"] for x in B) - min(x["M_moins"] for x in B),
                  max(x["V_d"] for x in B) - min(x["V_d"] for x in B))
        print(f"T14 {nom} : M+ = {B[0]['M_plus']:6.1f} kNm ({B[0]['M_plus']/lg:6.1f} kNm/m) ; "
              f"M- = {B[0]['M_moins']:6.1f} kNm ({B[0]['M_moins']/lg:6.1f} kNm/m) ; "
              f"V a d = {B[0]['V_d']:6.1f} kN ({B[0]['V_d']/lg:6.1f} kN/m) ; ecart entre les 4 bandes {sym:.2f}")
        print(f"    cas dimensionnants (BX1) : M+ {B[0]['cas_M_plus'][0]}, k = {B[0]['cas_M_plus'][1]:g} ; "
              f"M- {B[0]['cas_M_moins'][0]}, k = {B[0]['cas_M_moins'][1]:g} ; "
              f"V {B[0]['cas_V_d'][0]}, k = {B[0]['cas_V_d'][1]:g}")
        if B[0]["M_plus_plot"] is not None:
            print(f"    dans le plot coule (section h + 0,35 m, information) : M+ = {B[0]['M_plus_plot']:6.1f} kNm ; "
                  f"M- = {B[0]['M_moins_plot']:6.1f} kNm")
        print(f"    moments au point les plus forts (noeuds, hors plots coules) : mx = {e_['inf_x']:6.1f} / {e_['sup_x']:6.1f} ; "
              f"my = {e_['inf_y']:6.1f} / {e_['sup_y']:6.1f} kNm/m")
    print(f"    ({time.time()-t:.1f} s)")

    # T15 - integration sur la largeur exacte : champ lineaire f = 3 + y sur la bande y = 1,00 +/- 0,50
    #       (integrale exacte = 4,000), maille 0,20 (bords de bande au milieu des elements) et 0,25
    for mm in (0.20, 0.25):
        dd = Dalle(_rect(8, 8), h, k, maille=mm)
        f = 3 + dd.y0 + (np.arange(dd.ndof//3)//(dd.nx+1))*dd.b
        v = integrer_bande(dd, f, (0.0, 1.0), np.array([1.0, 0.0]), -0.5, 0.5, np.array([2.0, 4.1, 7.0]))
        yc = dd.y0 + (dd.J + 0.5)*dd.b; sel = (dd.I == 10) & (np.abs(yc - 1.0) < 0.5)
        naif = ((3 + yc[sel])*dd.b).sum()
        print(f"T15 maille {mm:.2f} : integrale = {v[0]:.3f} ; {v[1]:.3f} ; {v[2]:.3f} (exact 4,000) ; "
              f"centres d'elements strictement dans la bande : {naif:.3f}")

    # T16 - plots : carre de diffusion a 45 deg depuis une plaque de 0,50 x 0,50 (cote = 0,50 + 2 x hauteur,
    #       sans depasser le plot), centre sur la surface d'appui
    for nom, pq, hp, a_pl in (("plot 2,00 x 2,00 x 0,35", plate_poly(1, 7, 0.5, 0.5), 0.35, 2.0),
                              ("plot 2,00 x 2,00 x 0,20", plate_poly(1, 7, 0.5, 0.5), 0.20, 2.0),
                              ("plot 0,80 x 0,80 x 0,20", plate_poly(1, 7, 0.5, 0.5), 0.20, 0.8),
                              ("plot 2,00 x 2,00 x 0,35, platine 0,58 x 0,40 a 45 deg", platine_45(1, 7, -1, 1, 0.58, 0.40), 0.35, 2.0)):
        q = diffusion_45(pq, hp, a_pl, a_pl)
        xs_, ys_ = [v[0] for v in q], [v[1] for v in q]
        cx, cy = centre_poly(pq)
        print(f"T16 {nom} : carre {max(xs_)-min(xs_):.3f} x {max(ys_)-min(ys_):.3f} m, centre ({cx:.3f} ; {cy:.3f})")

    # T19 - principe d'armatures (principe_armatures) avec le treillis choisi. mRd = 97,3 kNm/m partout : valeur
    #       d'exemple pour le test (dans le module, mRd vient du moteur du module Dalles) ; ancrage 0,80 m.
    #       Renforts des bandes sous les pieds (largeur de bande choisie) + zones rouges hors des bandes.
    t = time.time()
    mRd_ex = {"inf_x": 97.3, "inf_y": 97.3, "sup_x": 97.3, "sup_y": 97.3}
    f2 = lambda v: f"{round(v, 6) + 0.0:.2f}"
    e107 = lambda pt, lg=0.5: efforts(_rect(10.7, 10.7), 0.5, (2, 5, 10), (6, 6), (0.5, 0.5), jeux, plots=pt,
                                      largeur=lg, d_v=0.44)
    e_107 = e107(None)
    cas19 = [("dalle type 8 x 8 x 0,50, bandes 0,50", _rect(8, 8), efs["bandes de 0,50 m, sans plot"], None),
             ("dalle type, bandes 1,00", _rect(8, 8), efs["bandes de 1,00 m, sans plot"], None),
             ("dalle type, plots coules en place, bandes 0,50", _rect(8, 8),
              efs["bandes de 0,50 m, plots coules en place 2,00 x 2,00 x 0,35"], None),
             ("dalle 10,70 x 10,70 x 0,50, bandes 0,50", _rect(10.7, 10.7), e_107, None),
             ("dalle 10,70, bandes 1,00", _rect(10.7, 10.7), e107(None, 1.0), None),
             ("dalle 10,70, plots prefabriques, bandes 0,50", _rect(10.7, 10.7), e107(("prefabrique", 2.0, 2.0, 0.35)), None),
             ("dalle 10,70, plots coules en place, bandes 0,50", _rect(10.7, 10.7), e107(("coule", 2.0, 2.0, 0.35)), None),
             ("dalle 10,70, bandes 0,50, SCIA = module x 1,10 en bas", _rect(10.7, 10.7), e_107, {"inf_x": 1.1, "inf_y": 1.1})]
    for nom, ctr, ef, ech in cas19:
        pa = principe_armatures(ef, ctr, mRd_ex, ancrage=0.80, echelle=ech)
        print(f"T19 {nom} :")
        for cle in ("inf_x", "inf_y", "sup_x", "sup_y"):
            rb = [r for r in pa["bandes"] if r["cle"] == cle]
            if rb:
                r = rb[0]
                txt_b = (f"{len(rb)} renfort(s) de bande ; 1er {r['bande']} x {f2(r['x0'])} a {f2(r['x1'])}, "
                         f"y {f2(r['y0'])} a {f2(r['y1'])}, m_dim {r['m_dim']:.1f}")
            else:
                txt_b = "bandes : treillis suffisant"
            rl = pa["locaux"][cle]
            if rl:
                r = rl[0]
                txt_l = (f"{len(rl)} zone(s) rouge(s), {sum(x['aire'] for x in rl):.2f} m2, max {max(x['m_dim'] for x in rl):.1f} ; "
                         f"1re x {f2(r['x0'])} a {f2(r['x1'])}, y {f2(r['y0'])} a {f2(r['y1'])}")
            else:
                txt_l = "hors bandes : treillis suffisant"
            print(f"    {cle} : {txt_b} | {txt_l}")
    print(f"    ({time.time()-t:.1f} s)")

    # T11 - equilibre : reaction du sol = charges, pour chaque cas de T4, T7, T8, T12 et T13
    ecart = max(abs(x["reaction_sol"] - x["charge_totale"])/x["charge_totale"] for x in equilibre)
    totaux = sorted(set(round(x["charge_totale"], 1) for x in equilibre))
    print(f"T11 equilibre sur {len(equilibre)} cas : ecart max reaction sol / charge = {100*ecart:.4f} % ; charges totales = {totaux} kN")

    # T18 - resultante du sol (integrale de sigma sur la dalle) contre les charges, cas 1.a, dalle type
    for nom, pt in (("sans plot", None), ("plots prefabriques 2,00 x 2,00 x 0,35", ("prefabrique", 2.0, 2.0, 0.35)),
                    ("plots coules en place 2,00 x 2,00 x 0,35", ("coule", 2.0, 2.0, 0.35))):
        m_ = _modele(_rect(8, 8), h, k, (6, 6), (0.5, 0.5), [jeux[0]], plots=pt)
        dd = m_["dalle"]; sl = dd.resoudre([m_["Fs"][0]])[0]
        resultante = float((sl["sigma"]*dd.area).sum())
        grue = float(sum(m_["cas"][0][1])); dalle_ = 25*h*64.0
        plots_ = 4*25*0.35*4.0 if pt else 0.0
        print(f"T18 {nom} : integrale de sigma sur la dalle = {resultante:.1f} kN ; grue {grue:.1f} + dalle {dalle_:.1f} "
              f"+ plots {plots_:.1f} = {grue + dalle_ + plots_:.1f} kN ; ecart {100*abs(resultante/(grue + dalle_ + plots_) - 1):.4f} %")

    # T9 - tableau par k (dalle type, 3 jeux, toutes positions)
    print("T9  dalle type, valeurs dimensionnantes par k :")
    for ln in sensibilite_k(_rect(8, 8), h, (2, 5, 10, 20, 30), (6, 6), (0.5, 0.5), jeux):
        print(f"    k = {ln['k']:>2} MN/m3 : sigma max = {ln['sigma_max']:6.1f} kPa ({ln['sigma_max']/KG_CM2:.2f} kg/cm2) ; "
              f"w max = {ln['w_max']:5.1f} mm ; decolle = {ln['decolle']:4.1f} %")

    # T10 - bandes d'integration (largeur 1,00 m)
    for nom, cont, cen, ch, be in (("dalle type", _rect(8, 8), (4, 4), (6, 6), 0.0), ("dalle en L", Lc, (4.2, 4.2), (4.5, 4.5), 30.0)):
        bs = bandes_integration(cont, cen[0], cen[1], ch[0], ch[1], be, 1.0)
        f3 = lambda v: f"{round(v, 6) + 0.0:.3f}"
        txt = " ; ".join(f"{x['nom']} ({f3(x['debut'][0])}, {f3(x['debut'][1])}) -> ({f3(x['fin'][0])}, {f3(x['fin'][1])})" for x in bs)
        print(f"T10 {nom} : {txt}")

    # T6 - dimensions proposees (dalle type, jeu 3, k = 12, limite 0,5 kg/cm2)
    t = time.time()
    for hh in (0.4, 0.5, 0.6, 0.8, 1.0):
        d_, s_ = proposer_rectangle(8, 8, hh, k, (6, 6), (0.5, 0.5), [jeux[2]])
        L = 8 + 2*d_
        print(f"T6  h = {hh:.2f} m -> L = {L:.2f} m ; sigma max = {s_:.1f} kPa ; beton {L*L*hh:.1f} m3")
    print(f"    ({time.time()-t:.1f} s)")
