import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, expon, uniform, laplace, skew, kurtosis
from scipy.optimize import curve_fit

# Data Loading
data = np.load('/home/uros/Downloads/sunspot.npz')
magnetic_field = (data['B'] * 1e-4).ravel()  # U Tesla
inclination = np.degrees(data['inc']).ravel()  # U stepenima
azimuth = np.degrees(data['az']).ravel()  # U stepenima

# Fitting and Plotting B
plt.hist(magnetic_field, histtype='step', bins=100, density=True);
################################################
hist_B, bins_B = np.histogram(magnetic_field, bins=100, density=True)
x_B = 0.5 * (bins_B[:-1] + bins_B[1:])
def model_B(x, w1, w2, mu, sigma, loc_exp, scale_exp, loc_uni, scale_uni):
    w3 = 1 - w1 - w2
    return (w1 * norm.pdf(x, mu, sigma) + w2 * expon.pdf(x, loc=loc_exp, scale=scale_exp) + w3 * uniform.pdf(x, loc=loc_uni, scale=scale_uni))
p0 = [0.5, 0.3, np.mean(magnetic_field), np.std(magnetic_field), 0, np.std(magnetic_field), np.min(magnetic_field), np.ptp(magnetic_field)]
params_B, _ = curve_fit(model_B, x_B, hist_B, p0=p0, maxfev=10000)
x_plot = np.linspace(min(magnetic_field), max(magnetic_field), 1000)
plt.hist(magnetic_field, bins=100, density=True, histtype='step', label='Magnetno polje (B)')
plt.plot(x_plot, model_B(x_plot, *params_B), label='Fit')
plt.legend()
plt.title('B fitovanje')
plt.grid(True)
plt.show()

# Fitting and Plotting θ
plt.hist(inclination, histtype='step', bins=100, density=True);
################################################
hist_t, bins_t = np.histogram(inclination, bins=100, density=True)
x_t = 0.5 * (bins_t[:-1] + bins_t[1:])
def model_θ(x, w1, mu, sigma, loc_exp, scale_exp):
    w2 = 1 - w1
    return (w1 * norm.pdf(x, mu, sigma) + w2 * expon.pdf(x, loc=loc_exp, scale=scale_exp))
p0_t = [0.7, np.mean(inclination), np.std(inclination), 0, np.std(inclination)]
params_t, _ = curve_fit(model_θ, x_t, hist_t, p0=p0_t, maxfev=10000)
x_plot_t = np.linspace(min(inclination), max(inclination), 1000)
plt.hist(inclination, bins=100, density=True, histtype='step', label='Podaci θ')
plt.plot(x_plot_t, model_θ(x_plot_t, *params_t), label='fitovanje')
plt.legend()
plt.title('θ fitovanje')
plt.grid(True)
plt.show()

# Fitting and Plotting φ
plt.hist(azimuth, histtype='step', bins=100, density=True);
################################################
loc_φ, scale_φ = np.mean(azimuth), np.std(azimuth)/np.sqrt(2)
x_plot_φ = np.linspace(min(azimuth), max(azimuth), 1000)
plt.hist(azimuth, bins=100, density=True, histtype='step', label='φ podaci')
plt.plot(x_plot_φ, laplace.pdf(x_plot_φ, loc=loc_φ, scale=scale_φ), label='Fitovanje Laplasovom raspodelom')
plt.legend()
plt.title('φ fitovanje')
plt.grid(True)
plt.show()

# Statistics and Additional Plots
def opis(x):
    mean = np.mean(x)
    std = np.std(x)
    median = np.median(x)
    q25, q75 = np.percentile(x, [25, 75])
    σ_G = q75 - q25
    return mean, std, median, σ_G, skew(x), kurtosis(x)
for ime, niz in zip(['B','θ','φ'], [magnetic_field, inclination, azimuth]):
    m, s, med, sg, sk, ku = opis(niz)
    print("Velicina:", ime)
    print("Srednja vrednost:", m)
    print("Standarna greska:", s)
    print("Medijana:", med)
    print("Razlika 75. i 25. percentila:", sg)
    print("Asimetričnost:", sk)
    print("Kurtiza:", ku)
    plt.hist(niz, bins=100, density=True, histtype='step');
    plt.axvline(m, color='r', label='Srednja vrednost')
    plt.axvline(med, color='g', label='Medijana')
    plt.legend()
    plt.title(ime)
    plt.grid(True)
    plt.show()
################################################