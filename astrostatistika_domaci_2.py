import io
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import chi2_contingency
from sklearn.mixture import GaussianMixture

# ==========================================================
# ADRESA NASA EXOPLANET ARCHIVE TAP SERVISA
# ==========================================================

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

# ==========================================================
# UCITAVANJE PODATAKA IZ NASA BAZE
# ==========================================================
# Koristimo SQL upit nad tabelom pscomppars koja sadrži
# parametre egzoplaneta (period, radijus, temperatura, metalnost...)

query = """
SELECT
    pl_name,
    hostname,
    sy_snum,
    sy_pnum,
    pl_orbper,
    pl_rade,
    pl_eqt,
    st_met,
    discoverymethod
FROM pscomppars
"""

# Slanje HTTP GET zahtjeva ka TAP serveru
# format="csv" znači da dobijamo tabelu u CSV formatu

r = requests.get(
    TAP_URL,
    params={"query": query, "format": "csv"},
    timeout=120
)

# Učitavanje CSV stringa u pandas DataFrame
exo = pd.read_csv(io.StringIO(r.text))

print("Broj planeta:", len(exo))

# ==========================================================
# DEFINICIJA VRUĆIH JUPITERA
# ==========================================================
# Hot Jupiter:
# - orbitalni period < 10 dana
# - radijus > 8 Zemljinih radijusa

exo["hot_jupiter"] = (
    (exo["pl_orbper"] < 10) &
    (exo["pl_rade"] > 8)
)

# Udio hot Jupitera u cijelom uzorku
HJ_fraction = 100 * exo["hot_jupiter"].mean()

print("\nUdio vrucih Jupitera:")
print(f"{HJ_fraction:.3f}%")

# ==========================================================
# UTICAJ METALNOSTI ZVIJEZDA
# ==========================================================
# Posmatramo samo zvijezde sa [Fe/H] > 0.4
# i provjeravamo koliko često imaju hot Jupitere

metal_rich = exo[exo["st_met"] > 0.4]

HJ_fraction_metal = 100 * metal_rich["hot_jupiter"].mean()

print("\nMetal-rich zvijezde:")
print(f"{HJ_fraction_metal:.3f}%")

# Hi-kvadrat test nezavisnosti:
# da li su metalnost i prisustvo hot Jupitera povezani

cont_table = pd.crosstab(
    exo["st_met"] > 0.4,
    exo["hot_jupiter"]
)

chi2, p, dof, exp = chi2_contingency(cont_table)

print("\nChi-square test")
print("p =", p)

# ==========================================================
# BOOTSTRAP PROCJENA NEODREĐENOSTI
# ==========================================================
# Bootstrap metoda: uzorkovanje sa vraćanjem
# omogućava procjenu distribucije statistika

metallicity = metal_rich["st_met"].dropna().values

N = len(metallicity)

mean_obs = np.mean(metallicity)
std_obs = np.std(metallicity, ddof=1)

Nboot = 10000

boot_mean = np.zeros(Nboot)
boot_std = np.zeros(Nboot)

for i in range(Nboot):

    # slučajno uzorkovanje sa vraćanjem
    sample = np.random.choice(
        metallicity,
        size=N,
        replace=True
    )

    boot_mean[i] = np.mean(sample)
    boot_std[i] = np.std(sample, ddof=1)

# Standardna devijacija bootstrap distribucija
# predstavlja empirijsku grešku procjene

sigma_mean_boot = np.std(boot_mean, ddof=1)
sigma_std_boot = np.std(boot_std, ddof=1)

# Analitičke formule za greške (pretpostavka normalnosti)

sigma_mean_theory = std_obs / np.sqrt(N)
sigma_std_theory = std_obs / np.sqrt(2*(N-1))

print("\nBOOTSTRAP")

print("Srednja vrednost =", mean_obs)
print("Std dev =", std_obs)

print("\nBootstrap sigma(mean) =", sigma_mean_boot)
print("Analiticka sigma(mean) =", sigma_mean_theory)

print("\nBootstrap sigma(std) =", sigma_std_boot)
print("Analiticka sigma(std) =", sigma_std_theory)

# Histogram bootstrap srednje vrijednosti
plt.figure(figsize=(8,5))
plt.hist(boot_mean, bins=50, density=True)
plt.xlabel("Srednja vrijednost [Fe/H]")
plt.ylabel("Gustina")
plt.title("Bootstrap raspodjela srednje vrijednosti")
plt.show()

# Histogram bootstrap standardne devijacije
plt.figure(figsize=(8,5))
plt.hist(boot_std, bins=50, density=True)
plt.xlabel("Standardna devijacija [Fe/H]")
plt.ylabel("Gustina")
plt.title("Bootstrap raspodjela standardne devijacije")
plt.show()

# ==========================================================
# GAUSSIAN MIXTURE MODEL (KLJUČNA ISPRAVKA)
# ==========================================================
# Radijusi planeta se transformišu u log prostor
# jer su raspoređeni preko više redova veličine
# i GMM bolje hvata strukturu u log skali

Rp = np.log10(
    exo["pl_rade"].dropna()
).values.reshape(-1,1)

M_values = np.arange(1,11)

models = []

for M in M_values:

    # GMM sa M Gaussovih komponenti
    gmm = GaussianMixture(
        n_components=M,
        random_state=1
    )

    gmm.fit(Rp)

    models.append(gmm)

# Akaike informacioni kriterijum
# manja vrijednost znači bolji model

AIC = [m.aic(Rp) for m in models]

best_index = np.argmin(AIC)

best_M = M_values[best_index]
best_model = models[best_index]

print("\nOptimalni broj komponenti (sve planete):", best_M)

# AIC graf
plt.figure(figsize=(8,5))
plt.plot(M_values, AIC, marker="o")
plt.xlabel("Broj komponenti M")
plt.ylabel("AIC")
plt.title("AIC za GMM (log10 Rp)")
plt.show()

# Vizualizacija fitovanog modela

x = np.linspace(
    Rp.min(),
    Rp.max(),
    2000
).reshape(-1,1)

pdf = np.exp(best_model.score_samples(x))

plt.figure(figsize=(8,5))
plt.hist(Rp, bins=80, density=True, alpha=0.5)
plt.plot(x, pdf, linewidth=3)
plt.xlabel("log10(Rp)")
plt.ylabel("Gustina")
plt.title(f"GMM fit (M={best_M})")
plt.show()

# ==========================================================
# GMM ZA TRANSIT PLANETE
# ==========================================================
# Ista analiza, ali samo za tranzitno otkrivene planete

transit = exo[
    exo["discoverymethod"] == "Transit"
]

Rp_transit = np.log10(
    transit["pl_rade"].dropna()
).values.reshape(-1,1)

models_tr = []

for M in M_values:

    gmm = GaussianMixture(
        n_components=M,
        random_state=1
    )

    gmm.fit(Rp_transit)

    models_tr.append(gmm)

AIC_tr = [m.aic(Rp_transit) for m in models_tr]

best_index_tr = np.argmin(AIC_tr)

best_M_tr = M_values[best_index_tr]
best_model_tr = models_tr[best_index_tr]

print("\nOptimalni broj komponenti (Transit):", best_M_tr)

plt.figure(figsize=(8,5))
plt.plot(M_values, AIC_tr, marker="o")
plt.xlabel("Broj komponenti M")
plt.ylabel("AIC")
plt.title("AIC za Transit planete (log10 Rp)")
plt.show()

# ==========================================================
# PLANETA NAJBLIŽA ZEMLJINOJ TEMPERATURI
# ==========================================================
# Tražimo planetu čija je Teq najbliža Zemljinoj (255 K)

query2 = """
SELECT
    pl_name,
    hostname,
    sy_snum,
    sy_pnum,
    disc_telescope,
    pl_bmasse,
    pl_orbeccen,
    pl_eqt
FROM pscomppars
"""

r = requests.get(
    TAP_URL,
    params={"query": query2, "format": "csv"},
    timeout=120
)

earth_df = pd.read_csv(io.StringIO(r.text))

earth_df = earth_df.dropna(subset=["pl_eqt"])

earth_teq = 255

idx = np.argmin(
    np.abs(earth_df["pl_eqt"] - earth_teq)
)

planet = earth_df.iloc[idx]

print("\nPlaneta najbliza Zemljinoj Teq")

print("Ime:", planet["pl_name"])
print("Broj zvijezda:", planet["sy_snum"])
print("Broj planeta:", planet["sy_pnum"])
print("Teleskop:", planet["disc_telescope"])
print("Masa [Mearth]:", planet["pl_bmasse"])
print("Ekscentricnost:", planet["pl_orbeccen"])
print("Teq:", planet["pl_eqt"])

# ==========================================================
# ECDF I INVERZNO UZORKOVANJE
# ==========================================================
# ECDF omogućava empirijsku kumulativnu distribuciju
# Inverzno uzorkovanje koristi ECDF za generisanje sintetičkih podataka

Teq = exo["pl_eqt"].dropna().values

Teq_sorted = np.sort(Teq)

N = len(Teq_sorted)

ECDF = np.arange(1, N+1)/N

plt.figure(figsize=(8,5))
plt.plot(Teq_sorted, ECDF)
plt.xlabel("Teq [K]")
plt.ylabel("ECDF")
plt.title("Empirijska kumulativna raspodjela")
plt.show()

# Generisanje sintetičkog uzorka
Nsyn = 1000

u = np.random.uniform(0, 1, Nsyn)

Teq_syn = np.interp(u, ECDF, Teq_sorted)

# Poređenje originalne i sintetičke raspodjele
plt.figure(figsize=(8,5))
plt.hist(Teq, bins=50, density=True, alpha=0.5, label="Original")
plt.hist(Teq_syn, bins=50, density=True, alpha=0.5, label="Sinteticki")

plt.xlabel("Teq [K]")
plt.ylabel("Gustina")
plt.title("Originalni i sinteticki uzorci")
plt.legend()
plt.show()
