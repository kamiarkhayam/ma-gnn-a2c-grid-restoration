"""
landfall_intensity_dist_fitting

Fit distributions (Weibull, Lognormal, Exponential, Gamma) to HURDAT2 landfall
wind speeds. Goodness-of-fit metrics for hazard modeling.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import os
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Load the dataset (path relative to repository root)
_this_dir = os.path.dirname(os.path.abspath(__file__))
_codes_dir = os.path.dirname(_this_dir)
_base = os.path.dirname(_codes_dir)
file_path = os.path.join(_base, "inputs", "Data", "filtered_hurdat2_dataframe.csv")
data = pd.read_csv(file_path)

# Filter the data for landfall events
landfall_data = data[data['is_landfall'] == True]['wind_kts'].dropna()

# Define distributions to test
distributions = {
    'Weibull': stats.weibull_min,
    'Lognormal': stats.lognorm,
    'Exponential': stats.expon,
    'Gamma': stats.gamma,
}

# Fit each distribution and calculate goodness-of-fit metrics
fit_results = {}
for name, dist in distributions.items():
    # Fit the distribution
    params = dist.fit(landfall_data)
    
    # Compute goodness-of-fit metrics (e.g., KS test)
    ks_stat, ks_p_value = stats.kstest(landfall_data, lambda x: dist.cdf(x, *params))
    
    # Store the results
    fit_results[name] = {
        'params': params,
        'ks_stat': ks_stat,
        'ks_p_value': ks_p_value
    }

# Select the best distribution
best_fit_name = 'Weibull' if fit_results['Weibull']['ks_p_value'] > 0.05 else max(fit_results, key=lambda k: fit_results[k]['ks_p_value'])
best_fit = fit_results[best_fit_name]
best_dist = distributions[best_fit_name]

# Sample from the best-fit distribution
sample_size = 500
sampled_data = best_dist.rvs(*best_fit['params'], size=sample_size)

# Plot the results
plt.figure(figsize=(14, 10))

# Histogram of the data
plt.hist(landfall_data, bins=10, density=True, alpha=0.7, color='gray', label='Observed Data', edgecolor='black')

# Plot all tested distributions
x = np.linspace(landfall_data.min(), landfall_data.max(), 1000)
for name, dist in distributions.items():
    pdf = dist.pdf(x, *fit_results[name]['params'])
    linestyle = '-' if name == best_fit_name else '--'
    plt.plot(x, pdf, label=f'{name} (KS p={fit_results[name]["ks_p_value"]:.2f})', linewidth=2, linestyle=linestyle)

# Histogram of the sampled distribution
plt.hist(sampled_data, bins=10, density=True, alpha=0.4, color='lightcoral', label='Sampled Data', edgecolor='blue', histtype='stepfilled')

# Beautify the plot
plt.title('Distribution Fitting and Sampling for Landfall Wind Speed', fontsize=24)
plt.xlabel('Wind Speed (knots)', fontsize=22)
plt.ylabel('Density', fontsize=22)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
plt.grid(alpha=0.4)
plt.legend(fontsize=18)
plt.tight_layout()
plt.show()

# Display the fit results
print(f"Best Fit Distribution: {best_fit_name}")
for name, result in fit_results.items():
    print(f"{name} Distribution:")
    print(f"  Parameters: {result['params']}")
    print(f"  KS Statistic: {result['ks_stat']:.4f}")
    print(f"  KS p-value: {result['ks_p_value']:.4f}")
    print()
