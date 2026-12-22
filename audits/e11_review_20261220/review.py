"""Post hoc review of E11's committed output (911980a6). Scratch only; reads git objects, writes nothing in the repo."""
import csv, hashlib, io, json, math, subprocess, sys
from scipy import stats

REPO = "F:/gsplat"
C = "911980a6"
OUT = sys.argv[1]


def show(path, rev=C):
    return subprocess.run(["git", "-C", REPO, "show", f"{rev}:{path}"], capture_output=True, check=True).stdout


raw = show("kaggle/e11_analysis/e11_analysis.json")
open(OUT + "/e11_analysis_911980a6.json", "wb").write(raw)
print("sha256", hashlib.sha256(raw).hexdigest())
J = json.loads(raw.decode("utf-8"))

SC = ["bonsai", "counter", "kitchen", "room", "truck", "drjohnson", "playroom"]
ROWS = {
    "ogc_gram": ("sigma", "ogc_gram"),
    "ogc_gram_ft": ("sigma", "ogc_gram_ft"),
    "ogc_gram_ft_g": ("sigma", "ogc_gram_ft_g"),
    "refit_term": ("refit_term", None),
    "c3dgs": ("c3dgs_spread", "c3dgs"),
    "c3dgs_ft": ("c3dgs_spread", "c3dgs_ft"),
}


def node(name):
    a, b = ROWS[name]
    return J[a] if b is None else J[a][b]


def path(name):
    a, b = ROWS[name]
    return a if b is None else f"{a}.{b}"


# ---------------------------------------------------------------- A
print("\n=== A ===")
reg = J["readings"]["registered"]
sec = J["readings"]["secondary"]
for i, r in enumerate(reg):
    print(i, r["decision"], "|", r["se_form"], "| est", r["estimate"], "up", r["upper90"], "star", r["sigma_star"],
          "|", r["at_estimate"], "|", r["at_upper90"], "|", r["disclose_underestimated_se"])
print("R1 min star 0..3", min(reg[i]["sigma_star"] for i in range(4)))
print("R2 star range 20..23", min(reg[i]["sigma_star"] for i in range(20, 24)), max(reg[i]["sigma_star"] for i in range(20, 24)))
loo_reg = [6, 8, 10, 12, 14, 16, 18]
loo_n = [7, 9, 11, 13, 15, 17, 19]
for lab, idx in (("LOO registered", loo_reg), ("LOO sqrt(n)", loo_n)):
    ae = [i for i in idx if reg[i]["at_estimate"] == "below sigma_O*"]
    au = [i for i in idx if reg[i]["at_upper90"] == "below sigma_O*"]
    print(lab, "below at est", len(ae), ae, "below at up90", len(au), au)

shares = {}
for name in ROWS:
    ps = node(name)["per_scene"]
    tot = sum(ps.values())
    shares[name] = {s: ps[s] / tot for s in SC}
    big = max(ps, key=ps.get)
    print("R4/R5", name, "sum", tot, "largest", big, {s: round(shares[name][s], 4) for s in SC})

print("R6 c3dgs sigma", J["c3dgs_spread"]["c3dgs"]["pooled"]["sigma"], "c3dgs_ft sigma",
      J["c3dgs_spread"]["c3dgs_ft"]["pooled"]["sigma"], "sigma'_R", J["secondary_sigma_O"]["ogc_gram_ft"]["sigma_prime"],
      "sigma'_G", J["secondary_sigma_O"]["ogc_gram_ft_g"]["sigma_prime"], J["secondary_sigma_O"]["ogc_gram_ft_g"]["floored"],
      J["secondary_sigma_O"]["ogc_gram_ft_g"]["c3dgs_row"])
for a, b in (("ogc_gram", "ogc_gram_ft"), ("c3dgs", "c3dgs_ft")):
    pa, pb = node(a)["per_scene"], node(b)["per_scene"]
    print("R6 per-scene widen", a, "->", b, sum(pb[s] > pa[s] for s in SC), "of 7",
          {s: round(pb[s] / pa[s], 2) for s in SC})
cr = J["correlation_RG"]
print("R7", cr["rho"], cr["rho_ci90"], "se_z", cr["se_z"], "1/sqrt(12)", 1 / math.sqrt(12))

# ---------------------------------------------------------------- B
print("\n=== B ===")
k = 7


def bartlett(v, df_i=2):
    kk = len(v)
    N_k = df_i * kk
    sp = sum(v) / kk
    num = N_k * math.log(sp) - df_i * sum(math.log(x) for x in v)
    den = 1 + (1 / (3 * (kk - 1))) * (kk / df_i - 1 / N_k)
    t = num / den
    return t, stats.chi2.sf(t, kk - 1)


def dfeff(v):
    return sum(v) ** 2 / sum(x * x / 2 for x in v)


def up90_sigma(s2, df):
    return math.sqrt(s2 * df / stats.chi2.ppf(0.05, df))


def cochran_crit(alpha, kk, n):
    f = stats.f.ppf(1 - alpha / kk, n - 1, (n - 1) * (kk - 1))
    return 1 / (1 + (kk - 1) / f)


print("Cochran crit (formula, k 7, n 3): 5%", cochran_crit(0.05, 7, 3), "1%", cochran_crit(0.01, 7, 3))
B = {}
for name in ROWS:
    nd = node(name)
    ps = nd["per_scene"]
    v = [ps[s] for s in SC]
    s2 = sum(v) / 7
    assert abs(s2 - nd["pooled"]["sigma2"]) <= 1e-15 * max(1, s2) * 10, (name, s2, nd["pooled"]["sigma2"])
    t, p = bartlett(v)
    cc = max(v) / sum(v)
    de = dfeff(v)
    u = up90_sigma(s2, de)
    reg_u = nd["pooled"]["sigma_ci90"][1]
    vk = [ps[s] for s in SC if s != "kitchen"]
    s2k = sum(vk) / 6
    dek = dfeff(vk)
    uk = up90_sigma(s2k, dek)
    reg_k = up90_sigma(s2k, 12)
    B[name] = dict(s2=s2, sigma=math.sqrt(s2), bart=t, p=p, C=cc, Cscene=max(ps, key=ps.get), dfeff=de, up=u, reg_up=reg_u,
                   s2k=s2k, sigk=math.sqrt(s2k), dfk=dek, upk=uk, reg_upk=reg_k)
    print(f"{name}: path {path(name)}.per_scene | sigma2 {s2!r} sigma {math.sqrt(s2)!r}")
    print(f"   Bartlett chi2 {t!r} p {p!r} | Cochran C {cc!r} ({max(ps, key=ps.get)}) | df_eff {de!r} | up90 df_eff {u!r}"
          f" | registered up90 (df 14) {reg_u!r}")
    print(f"   no kitchen: sigma2 {s2k!r} sigma {math.sqrt(s2k)!r} df_eff {dek!r} up90 df_eff {uk!r} up90 df 12 {reg_k!r}")

# sigma_eq
r = B["refit_term"]
seq_up = r["up"] / math.sqrt(2)
seq_upk = r["upk"] / math.sqrt(2)
print("sigma_eq est", math.sqrt(r["s2"] / 2), "reg up90", J["refit_term"]["sigma_eq_ci90"][1], "df_eff up90", seq_up,
      "no-kitchen est", math.sqrt(r["s2k"] / 2), "no-kitchen df_eff up90", seq_upk)

print("\nRe-marks")
q_of = lambda d: "ogc_gram" if d.startswith("E5") else ("ogc_gram_ft" if d.startswith("E6") else "eq")
mk = lambda val, star: "below" if val < star else "NOT"
for i, rr in enumerate(reg):
    q = q_of(rr["decision"])
    if q == "eq":
        est, rup, dup = math.sqrt(r["s2"] / 2), J["refit_term"]["sigma_eq_ci90"][1], seq_up
    else:
        est, rup, dup = B[q]["sigma"], B[q]["reg_up"], B[q]["up"]
    st = rr["sigma_star"]
    m = (mk(est, st), mk(rup, st), mk(dup, st))
    agree = (m[0] == ("below" if rr["at_estimate"] == "below sigma_O*" else "NOT")) and \
            (m[1] == ("below" if rr["at_upper90"] == "below sigma_O*" else "NOT"))
    print(f"[{i}] star {st:.6f} est {est:.6f} {m[0]:5s} regup {rup:.6f} {m[1]:5s} dfeffup {dup:.6f} {m[2]:5s}"
          f" | json agrees {agree}")

# ---------------------------------------------------------------- R4 qualification: LOO cases' own six-scene pooled sigma_R
print("\nLOO six-scene sigma_R (post hoc)")
psR = J["sigma"]["ogc_gram_ft"]["per_scene"]
for i in range(6, 20):
    d = reg[i]["decision"]
    out = d.split("leave-one-out, ")[1].split(" out")[0]
    v6 = [psR[s] for s in SC if s != out]
    s6 = math.sqrt(sum(v6) / 6)
    up12 = up90_sigma(sum(v6) / 6, 12)
    print(f"[{i}] {out}-out {reg[i]['se_form']}: star {reg[i]['sigma_star']:.6f} sigma_R(6) {s6:.6f} {mk(s6, reg[i]['sigma_star'])}"
          f" up90 df12 {up12:.6f} {mk(up12, reg[i]['sigma_star'])}")

# ---------------------------------------------------------------- C: bundles
print("\n=== C ===")


def rows_of(sess, scene):
    t = show(f"kaggle/gn_e11/{sess}/gn11/gn5_results_{scene}.csv").decode("utf-8")
    return {r["config"]: r for r in csv.DictReader(io.StringIO(t, newline="")) if r.get("scene") == scene}


def meta_of(sess, scene):
    return json.loads(show(f"kaggle/gn_e11/{sess}/gn11/gn5_meta_{scene}.json").decode("utf-8"))


for scene in SC:
    latest = J["scenes"][scene]["session"]
    m = meta_of(latest, scene)
    info = []
    for v in (0, 1, 2):
        pr = m["processes"][f"j0_p0_o{v}"]
        fa = pr.get("final_attempt")
        att = [a for a in pr["attempts"] if a["attempt"] == fa]
        a = att[0] if att else {}
        info.append((v, fa, a.get("session"), a.get("image"), a.get("device"), len(pr["attempts"]),
                     [x.get("session") for x in pr["attempts"]]))
    print(scene, "latest", latest, info)
    print("   meta sessions:", json.dumps(m.get("sessions"), default=str)[:600])

RW = ["c3dgs", "c3dgs_ft", "ogc_gram", "ogc_gram_ft", "ogc_gram_ft_g"]
X = {}
for scene in SC:
    rs = rows_of(J["scenes"][scene]["session"], scene)
    X[scene] = {row: [float(rs[f"p0_o{v}_{row}"]["PSNR_ii"]) for v in (0, 1, 2)] for row in RW}
    X[scene]["_attempt_session"] = {row: [rs[f"p0_o{v}_{row}"].get("attempt") for v in (0, 1, 2)] for row in RW}
    X[scene]["_status"] = {row: [rs[f"p0_o{v}_{row}"].get("status") for v in (0, 1, 2)] for row in RW}
# S1 copy check for kitchen o0 and bonsai
for scene in ("kitchen", "bonsai"):
    r1 = rows_of("S1", scene)
    r2 = rows_of("S2", scene)
    same = all(r2.get(c) == r for c, r in r1.items())
    print(scene, "S1 configs", sorted(r1), "all held unchanged in S2:", same)


def var(a):
    m = sum(a) / len(a)
    return sum((t - m) ** 2 for t in a) / (len(a) - 1)


# cross-check per-scene variances against the JSON
mx = 0
for name in ("ogc_gram", "ogc_gram_ft", "ogc_gram_ft_g", "c3dgs", "c3dgs_ft"):
    for s in SC:
        mx = max(mx, abs(var(X[s][name]) - node(name)["per_scene"][s]))
for s in SC:
    d = [g - rr for g, rr in zip(X[s]["ogc_gram_ft_g"], X[s]["ogc_gram_ft"])]
    mx = max(mx, abs(var(d) - J["refit_term"]["per_scene"][s]))
print("max |per-scene var from bundles - JSON|", mx)
for name in ("ogc_gram", "ogc_gram_ft", "ogc_gram_ft_g", "c3dgs", "c3dgs_ft"):
    print("scipy bartlett raw", name, stats.bartlett(*[X[s][name] for s in SC]))
print("scipy bartlett raw refit_term",
      stats.bartlett(*[[g - rr for g, rr in zip(X[s]["ogc_gram_ft_g"], X[s]["ogc_gram_ft"])] for s in SC]))

for scene in ("kitchen", "bonsai"):
    print(f"\n{scene}")
    for row in RW:
        o0, o1, o2 = X[scene][row]
        m12 = (o1 + o2) / 2
        m3 = (o0 + o1 + o2) / 3
        dev = [abs(o0 - m3), abs(o1 - m3), abs(o2 - m3)]
        far = max(range(3), key=lambda i: dev[i])
        print(f"  {row}: o0 {o0!r} o1 {o1!r} o2 {o2!r} | o0 - mean(o1,o2) {o0 - m12!r} | |o1-o2| {abs(o1 - o2)!r}"
              f" | farthest from 3-mean: o{far} | status {X[scene]['_status'][row]} attempt {X[scene]['_attempt_session'][row]}")
