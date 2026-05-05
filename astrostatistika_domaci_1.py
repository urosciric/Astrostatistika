import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, expon, uniform, laplace, skew, kurtosis
from scipy.optimize import curve_fit

DATA_PATH = '/home/uros/Downloads/sunspot.npz'


def load_sunspot_data(path: str = DATA_PATH):
    data = np.load(path)
    magnetic_field = (data['B'] * 1e-4).ravel()
    inclination = np.degrees(data['inc']).ravel()
    azimuth = np.degrees(data['az']).ravel()
    return magnetic_field, inclination, azimuth


def model_magnetic_field(x, w1, w2, mu, sigma, loc_exp, scale_exp, loc_uni, scale_uni):
    w3 = 1 - w1 - w2
    return (
        w1 * norm.pdf(x, mu, sigma)
        + w2 * expon.pdf(x, loc=loc_exp, scale=scale_exp)
        + w3 * uniform.pdf(x, loc=loc_uni, scale=scale_uni)
    )


def fit_magnetic_field(field_values):
    hist_values, bin_edges = np.histogram(field_values, bins=100, density=True)
    x_values = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    p0 = [
        0.5,
        0.3,
        np.mean(field_values),
        np.std(field_values),
        0,
        np.std(field_values),
        np.min(field_values),
        np.ptp(field_values),
    ]
    params, _ = curve_fit(model_magnetic_field, x_values, hist_values, p0=p0, maxfev=10000)
    x_plot = np.linspace(min(field_values), max(field_values), 1000)
    return params, x_plot


def plot_magnetic_field(field_values, params):
    x_plot = np.linspace(min(field_values), max(field_values), 1000)
    plt.hist(field_values, bins=100, density=True, histtype='step', label='Magnetno polje (B)')
    plt.plot(x_plot, model_magnetic_field(x_plot, *params), label='Fit')
    plt.legend()
    plt.title('B fitovanje')
    plt.grid(True)
    plt.show()


def model_inclination(x, w1, mu, sigma, loc_exp, scale_exp):
    w2 = 1 - w1
    return w1 * norm.pdf(x, mu, sigma) + w2 * expon.pdf(x, loc=loc_exp, scale=scale_exp)


def fit_inclination(angle_values):
    hist_values, bin_edges = np.histogram(angle_values, bins=100, density=True)
    x_values = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    p0 = [0.7, np.mean(angle_values), np.std(angle_values), 0, np.std(angle_values)]
    params, _ = curve_fit(model_inclination, x_values, hist_values, p0=p0, maxfev=10000)
    x_plot = np.linspace(min(angle_values), max(angle_values), 1000)
    return params, x_plot


def plot_inclination(angle_values, params):
    x_plot = np.linspace(min(angle_values), max(angle_values), 1000)
    plt.hist(angle_values, bins=100, density=True, histtype='step', label='Podaci θ')
    plt.plot(x_plot, model_inclination(x_plot, *params), label='fitovanje')
    plt.legend()
    plt.title('θ fitovanje')
    plt.grid(True)
    plt.show()


def fit_azimuth(angle_values):
    loc = np.mean(angle_values)
    scale = np.std(angle_values) / np.sqrt(2)
    x_plot = np.linspace(min(angle_values), max(angle_values), 1000)
    return loc, scale, x_plot


def plot_azimuth(angle_values, loc, scale, x_plot):
    plt.hist(angle_values, bins=100, density=True, histtype='step', label='φ podaci')
    plt.plot(x_plot, laplace.pdf(x_plot, loc=loc, scale=scale), label='Fitovanje Laplasovom raspodelom')
    plt.legend()
    plt.title('φ fitovanje')
    plt.grid(True)
    plt.show()


def describe_distribution(values):
    mean = np.mean(values)
    std = np.std(values)
    median = np.median(values)
    q25, q75 = np.percentile(values, [25, 75])
    sigma_g = q75 - q25
    return mean, std, median, sigma_g, skew(values), kurtosis(values)


def report_statistics(data_sets, labels):
    for label, values in zip(labels, data_sets):
        mean, std, median, sigma_g, skewness, kurt = describe_distribution(values)
        print('Velicina:', label)
        print('Srednja vrednost:', mean)
        print('Standarna greska:', std)
        print('Medijana:', median)
        print('Razlika 75. i 25. percentila:', sigma_g)
        print('Asimetricnost:', skewness)
        print('Kurtiza:', kurt)
        plt.hist(values, bins=100, density=True, histtype='step')
        plt.axvline(mean, color='r', label='Srednja vrednost')
        plt.axvline(median, color='g', label='Medijana')
        plt.legend()
        plt.title(label)
        plt.grid(True)
        plt.show()


def main():
    magnetic_field, inclination, azimuth = load_sunspot_data()

    params_B, _ = fit_magnetic_field(magnetic_field)
    plot_magnetic_field(magnetic_field, params_B)

    params_t, _ = fit_inclination(inclination)
    plot_inclination(inclination, params_t)

    loc_phi, scale_phi, x_plot_phi = fit_azimuth(azimuth)
    plot_azimuth(azimuth, loc_phi, scale_phi, x_plot_phi)

    report_statistics([magnetic_field, inclination, azimuth], ['B', 'θ', 'φ'])


if __name__ == '__main__':
    main()