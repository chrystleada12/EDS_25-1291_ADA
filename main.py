##
## ENV-01: Thermal Inversion & CO Trapping — Southeast Asia
##

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
SEA_COUNTRIES = [
    'Philippines', 'Indonesia', 'Thailand',
    'Malaysia', 'Myanmar', 'Cambodia',
    'Singapore', 'Vietnam', 'Laos',
    'Brunei', 'Timor-Leste'
]

DATA_DIR   = os.path.join(os.path.dirname(__file__), 'data')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')
RAW_CSV    = os.path.join(DATA_DIR, 'dataset_original.csv')
CLEAN_CSV  = os.path.join(DATA_DIR, 'dataset_cleaned.csv')


# ══════════════════════════════════════════════════════════════════
# MODULE 1 — DATA INGESTION
# ══════════════════════════════════════════════════════════════════

class DataIngestion:
    """Handles raw CSV loading and Southeast-Asia unique filter."""

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.raw_df   = None

    def load(self) -> pd.DataFrame:
        """Load CSV from disk with error handling."""
        try:
            df = pd.read_csv(self.filepath)
            df.columns = [c.strip() for c in df.columns]   # fix tab artifacts
            self.raw_df = df
            print(f"[INGESTION] Loaded {len(df):,} rows × {len(df.columns)} cols from '{self.filepath}'")
            return df
        except FileNotFoundError:
            print(f"[ERROR] File not found: {self.filepath}")
            sys.exit(1)
        except Exception as exc:
            print(f"[ERROR] Could not read CSV: {exc}")
            sys.exit(1)

    def apply_unique_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Unique filter: retain only Southeast-Asian countries.
        This programmatic slice guarantees a mathematically distinct
        data partition from other students sharing ENV-01.
        """
        sea_df = df[df['country_name'].isin(SEA_COUNTRIES)].copy()
        print(f"[FILTER]    Southeast-Asia rows retained: {len(sea_df):,}")
        return sea_df


# ══════════════════════════════════════════════════════════════════
# MODULE 2 — DATA CLEANING
# ══════════════════════════════════════════════════════════════════

class DataCleaning:
    """Detects and corrects missing values, duplicates, and bad types."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def report_nulls(self):
        nulls = self.df.isnull().sum()
        if nulls.sum() > 0:
            print("[CLEANING]  Null counts:\n", nulls[nulls > 0])
        else:
            print("[CLEANING]  No null values found.")

    def drop_duplicates(self) -> 'DataCleaning':
        before = len(self.df)
        self.df.drop_duplicates(inplace=True)
        removed = before - len(self.df)
        print(f"[CLEANING]  Duplicate rows removed: {removed}")
        return self

    def fill_missing_numerics(self) -> 'DataCleaning':
        """Fill numeric NaN with column median (robust to outliers)."""
        num_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            n_null = self.df[col].isnull().sum()
            if n_null > 0:
                median_val = self.df[col].median()
                self.df[col].fillna(median_val, inplace=True)
                print(f"[CLEANING]  Filled {n_null} NaN in '{col}' with median={median_val:.2f}")
        return self

    def correct_types(self) -> 'DataCleaning':
        """Force AQI columns to integer; strip whitespace from strings."""
        aqi_cols = ['aqi_value', 'co_aqi_value', 'ozone_aqi_value',
                    'no2_aqi_value', 'pm2.5_aqi_value']
        for col in aqi_cols:
            if col in self.df.columns:
                try:
                    self.df[col] = pd.to_numeric(self.df[col], errors='coerce').fillna(0).astype(int)
                except Exception as e:
                    print(f"[WARNING]   Type correction skipped for '{col}': {e}")

        str_cols = self.df.select_dtypes(include='object').columns
        for col in str_cols:
            self.df[col] = self.df[col].astype(str).str.strip()
        print("[CLEANING]  Data-type corrections applied.")
        return self

    def remove_outliers_iqr(self, col: str, factor: float = 3.0) -> 'DataCleaning':
        """Remove extreme outliers beyond factor × IQR."""
        q1, q3 = self.df[col].quantile(0.25), self.df[col].quantile(0.75)
        iqr = q3 - q1
        before = len(self.df)
        self.df = self.df[
            (self.df[col] >= q1 - factor * iqr) &
            (self.df[col] <= q3 + factor * iqr)
        ]
        removed = before - len(self.df)
        if removed:
            print(f"[CLEANING]  Outliers removed from '{col}': {removed}")
        return self

    def clean(self) -> pd.DataFrame:
        self.report_nulls()
        self.drop_duplicates()
        self.fill_missing_numerics()
        self.correct_types()
        # Apply IQR outlier removal on key pollutant columns
        for col in ['co_aqi_value', 'no2_aqi_value', 'pm2.5_aqi_value']:
            if col in self.df.columns:
                self.remove_outliers_iqr(col)
        print(f"[CLEANING]  Final clean dataset: {len(self.df):,} rows")
        return self.df


# ══════════════════════════════════════════════════════════════════
# MODULE 3 — STATISTICAL ANALYSIS
# ══════════════════════════════════════════════════════════════════

class StatisticalAnalysis:
    """Computes descriptive statistics, correlation, and group comparisons using NumPy."""

    NUMERIC_COLS = ['aqi_value', 'co_aqi_value', 'ozone_aqi_value',
                    'no2_aqi_value', 'pm2.5_aqi_value']

    def __init__(self, df: pd.DataFrame):
        self.df = df

    # ── Descriptive Statistics (NumPy mandatory) ──────────────────
    def descriptive_stats(self) -> pd.DataFrame:
        records = []
        for col in self.NUMERIC_COLS:
            if col not in self.df.columns:
                continue
            arr = self.df[col].dropna().values.astype(float)
            records.append({
                'Metric'   : col,
                'Mean'     : np.mean(arr),
                'Median'   : np.median(arr),
                'Std Dev'  : np.std(arr, ddof=1),
                'Variance' : np.var(arr, ddof=1),
                'Min'      : np.min(arr),
                'Max'      : np.max(arr),
                'Skewness' : float(stats.skew(arr)),
                'Kurtosis' : float(stats.kurtosis(arr)),
            })
        stats_df = pd.DataFrame(records).set_index('Metric').round(4)
        print("\n[ANALYSIS]  Descriptive Statistics:\n", stats_df.to_string())
        return stats_df

    # ── Outlier Detection (Z-score) ───────────────────────────────
    def outlier_report(self) -> dict:
        report = {}
        for col in self.NUMERIC_COLS:
            if col not in self.df.columns:
                continue
            arr = self.df[col].dropna().values.astype(float)
            z   = np.abs(stats.zscore(arr))
            report[col] = int(np.sum(z > 3))
        print("\n[ANALYSIS]  Outliers detected (|Z| > 3):", report)
        return report

    # ── Pearson Correlation Matrix ────────────────────────────────
    def correlation_matrix(self) -> pd.DataFrame:
        sub = self.df[self.NUMERIC_COLS].dropna()
        corr = sub.corr()
        print("\n[ANALYSIS]  Correlation Matrix:\n", corr.round(3).to_string())
        return corr

    # ── Comparative Analysis: High-CO vs Low-CO countries ─────────
    def comparative_analysis(self) -> dict:
        co_col = 'co_aqi_value'
        median_co = self.df[co_col].median()
        high_co = self.df[self.df[co_col] >= median_co]['aqi_value'].values
        low_co  = self.df[self.df[co_col] <  median_co]['aqi_value'].values

        t_stat, p_val = stats.ttest_ind(high_co, low_co)
        result = {
            'high_co_mean'  : float(np.mean(high_co)),
            'low_co_mean'   : float(np.mean(low_co)),
            'high_co_std'   : float(np.std(high_co, ddof=1)),
            'low_co_std'    : float(np.std(low_co,  ddof=1)),
            't_statistic'   : float(t_stat),
            'p_value'       : float(p_val),
        }
        print(f"\n[ANALYSIS]  Comparative Analysis (High CO vs Low CO):")
        for k, v in result.items():
            print(f"            {k}: {v:.4f}")
        return result

    def run_all(self):
        desc  = self.descriptive_stats()
        outs  = self.outlier_report()
        corr  = self.correlation_matrix()
        comp  = self.comparative_analysis()
        return desc, outs, corr, comp


# ══════════════════════════════════════════════════════════════════
# MODULE 4 — VISUALIZATION
# ══════════════════════════════════════════════════════════════════

class Visualization:
    """Generates 4 static plots and 2 animated GIFs."""

    PALETTE = ['#E63946', '#457B9D', '#2A9D8F', '#E9C46A', '#F4A261', '#264653']

    def __init__(self, df: pd.DataFrame, output_dir: str):
        self.df  = df
        self.out = output_dir

    def _save(self, fig, name: str):
        path = os.path.join(self.out, name)
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"[VIZ]       Saved → {path}")

    # ── Static Plot 1: AQI Distribution Histogram ─────────────────
    def plot_histogram(self):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(self.df['aqi_value'], bins=30, color='#E63946',
                edgecolor='white', alpha=0.85)
        ax.axvline(self.df['aqi_value'].mean(),   color='#264653', lw=2,
                   linestyle='--', label=f"Mean={self.df['aqi_value'].mean():.1f}")
        ax.axvline(self.df['aqi_value'].median(), color='#2A9D8F', lw=2,
                   linestyle=':',  label=f"Median={self.df['aqi_value'].median():.1f}")
        ax.set_title('Distribution of Overall AQI — Southeast Asia', fontsize=13, fontweight='bold')
        ax.set_xlabel('AQI Value')
        ax.set_ylabel('Frequency')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        self._save(fig, 'static_01_histogram_aqi.png')

    # ── Static Plot 2: Boxplot per Country ────────────────────────
    def plot_boxplot(self):
        countries = (self.df.groupby('country_name')['aqi_value']
                     .median().sort_values(ascending=False).index.tolist())
        data = [self.df[self.df['country_name'] == c]['aqi_value'].values
                for c in countries]

        fig, ax = plt.subplots(figsize=(11, 6))
        bp = ax.boxplot(data, patch_artist=True, notch=False,
                        medianprops=dict(color='white', linewidth=2))
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(countries)))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)

        ax.set_xticks(range(1, len(countries) + 1))
        ax.set_xticklabels(countries, rotation=30, ha='right')
        ax.set_title('AQI Distribution by Country — Southeast Asia', fontsize=13, fontweight='bold')
        ax.set_ylabel('AQI Value')
        ax.grid(axis='y', alpha=0.3)
        self._save(fig, 'static_02_boxplot_country.png')

    # ── Static Plot 3: Correlation Heatmap ────────────────────────
    def plot_heatmap(self):
        cols = ['aqi_value', 'co_aqi_value', 'ozone_aqi_value',
                'no2_aqi_value', 'pm2.5_aqi_value']
        corr = self.df[cols].corr()
        labels = ['AQI', 'CO', 'Ozone', 'NO₂', 'PM2.5']

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(corr.values, cmap='RdYlGn', vmin=-1, vmax=1)
        plt.colorbar(im, ax=ax, shrink=0.82)

        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)

        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{corr.values[i,j]:.2f}", ha='center', va='center',
                        color='black', fontsize=9)

        ax.set_title('Pollutant AQI Correlation Heatmap — SE Asia', fontsize=12, fontweight='bold')
        self._save(fig, 'static_03_heatmap_correlation.png')

    # ── Static Plot 4: Scatter CO vs PM2.5 ────────────────────────
    def plot_scatter(self):
        fig, ax = plt.subplots(figsize=(8, 5))
        countries = self.df['country_name'].unique()
        cmap = plt.cm.tab10(np.linspace(0, 1, len(countries)))
        for i, country in enumerate(countries):
            sub = self.df[self.df['country_name'] == country]
            ax.scatter(sub['co_aqi_value'], sub['pm2.5_aqi_value'],
                       alpha=0.55, s=25, color=cmap[i], label=country)
        ax.set_xlabel('CO AQI Value')
        ax.set_ylabel('PM2.5 AQI Value')
        ax.set_title('CO vs PM2.5 AQI — Thermal Inversion Trapping Analysis', fontsize=12, fontweight='bold')
        ax.legend(fontsize=7, markerscale=1.5, loc='upper right')
        ax.grid(alpha=0.3)
        self._save(fig, 'static_04_scatter_co_pm25.png')

    # ── Animation 1: Rolling Mean AQI per Country ─────────────────
    def animate_rolling_aqi(self):
        countries = (self.df.groupby('country_name')['aqi_value']
                     .mean().sort_values(ascending=False).index.tolist())

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.set_title('Mean AQI by Country — Animation (SE Asia)', fontsize=12, fontweight='bold')
        ax.set_xlabel('Country')
        ax.set_ylabel('Mean AQI')
        ax.set_xlim(-0.5, len(countries) - 0.5)
        ax.set_ylim(0, self.df['aqi_value'].max() * 1.15)
        ax.set_xticks(range(len(countries)))
        ax.set_xticklabels(countries, rotation=30, ha='right')
        ax.grid(axis='y', alpha=0.3)

        bars = ax.bar(countries, [0] * len(countries),
                      color=self.PALETTE[:len(countries)] * 2)

        means = [self.df[self.df['country_name'] == c]['aqi_value'].mean()
                 for c in countries]

        def update(frame):
            frac = min(frame / 30, 1.0)
            for bar, target in zip(bars, means):
                bar.set_height(target * frac)
            return bars

        ani = animation.FuncAnimation(fig, update, frames=40, interval=60, blit=False)
        path = os.path.join(self.out, 'animation_01_country_aqi.gif')
        ani.save(path, writer='pillow', fps=20)
        plt.close(fig)
        print(f"[VIZ]       Saved → {path}")

    # ── Animation 2: Pollutant AQI Sweep ──────────────────────────
    def animate_pollutant_sweep(self):
        pollutants  = ['co_aqi_value', 'ozone_aqi_value', 'no2_aqi_value', 'pm2.5_aqi_value']
        poll_labels = ['CO', 'Ozone', 'NO₂', 'PM2.5']
        colors      = ['#E63946', '#457B9D', '#2A9D8F', '#E9C46A']

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.set_title('Pollutant AQI Levels — SE Asia (Animated Sweep)', fontsize=12, fontweight='bold')
        ax.set_xlabel('AQI Value')
        ax.set_ylabel('Pollutant')
        ax.grid(axis='x', alpha=0.3)

        means  = [self.df[p].mean() for p in pollutants]
        y_pos  = range(len(pollutants))

        bars = ax.barh(poll_labels, [0]*4, color=colors, edgecolor='white')
        ax.set_xlim(0, max(means) * 1.25)

        def update(frame):
            frac = min(frame / 30, 1.0)
            for bar, target in zip(bars, means):
                bar.set_width(target * frac)
            ax.set_title(f'Pollutant AQI Levels — SE Asia  [{int(frac*100)}%]',
                         fontsize=12, fontweight='bold')
            return bars

        ani = animation.FuncAnimation(fig, update, frames=40, interval=60, blit=False)
        path = os.path.join(self.out, 'animation_02_pollutant_sweep.gif')
        ani.save(path, writer='pillow', fps=20)
        plt.close(fig)
        print(f"[VIZ]       Saved → {path}")

    def run_all(self):
        self.plot_histogram()
        self.plot_boxplot()
        self.plot_heatmap()
        self.plot_scatter()
        self.animate_rolling_aqi()
        self.animate_pollutant_sweep()


# ══════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DATA_DIR,   exist_ok=True)

    # Module 1 — Ingestion
    ingestion = DataIngestion(RAW_CSV)
    raw_df    = ingestion.load()
    sea_df    = ingestion.apply_unique_filter(raw_df)

    # Module 2 — Cleaning
    cleaner  = DataCleaning(sea_df)
    clean_df = cleaner.clean()
    clean_df.to_csv(CLEAN_CSV, index=False)
    print(f"[PIPELINE]  Cleaned dataset saved → {CLEAN_CSV}")

    # Module 3 — Statistical Analysis
    analysis          = StatisticalAnalysis(clean_df)
    desc, outs, corr, comp = analysis.run_all()

    # Module 4 — Visualization
    viz = Visualization(clean_df, OUTPUT_DIR)
    viz.run_all()

    print("\n[PIPELINE]  All outputs saved to:", OUTPUT_DIR)


if __name__ == '__main__':
    main()
