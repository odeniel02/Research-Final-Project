"""
EDS_TUPM-25-0841_OLARTE
Air Quality Index (AQI) Analysis Pipeline
Student: OLARTE, DENIEL A. | TUPM-25-0841 | BSECE 1B
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# MODULE 1: DATA INGESTION
# ─────────────────────────────────────────────
class DataIngestion:
    """Handles loading and initial validation of CSV datasets."""

    def __init__(self, base_path="."):
        self.base_path = base_path
        self.data = {}

    def load(self, filename, parse_dates=None):
        """Load a CSV file with robust error handling."""
        filepath = os.path.join(self.base_path, filename)
        try:
            df = pd.read_csv(filepath, parse_dates=parse_dates)
            print(f"[OK] Loaded '{filename}': {df.shape[0]} rows x {df.shape[1]} cols")
            self.data[filename] = df
            return df
        except FileNotFoundError:
            print(f"[ERROR] File not found: {filepath}")
            return None
        except Exception as e:
            print(f"[ERROR] Could not load '{filename}': {e}")
            return None


# ─────────────────────────────────────────────
# MODULE 2: DATA CLEANING
# ─────────────────────────────────────────────
class DataCleaning:
    """Detects and handles missing values, duplicates, and type errors."""

    def clean(self, df, name="DataFrame"):
        """Full cleaning pipeline: nulls, duplicates, type correction."""
        try:
            original_shape = df.shape
            print(f"\n[Cleaning] {name} | Shape: {original_shape}")

            # Missing values
            null_counts = df.isnull().sum()
            null_cols = null_counts[null_counts > 0]
            if not null_cols.empty:
                print(f"  Null values found:\n{null_cols.to_string()}")
            df = df.dropna(subset=["AQI"])
            print(f"  After dropping null AQI rows: {df.shape[0]} rows remaining")

            # Duplicates
            dup_count = df.duplicated().sum()
            if dup_count > 0:
                print(f"  Removing {dup_count} duplicate rows")
                df = df.drop_duplicates()

            # Numeric conversion
            numeric_cols = ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3", "AQI"]
            for col in numeric_cols:
                if col in df.columns:
                    try:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                    except Exception as e:
                        print(f"  [WARN] Could not convert '{col}': {e}")

            # AQI sanity check
            if "AQI" in df.columns:
                invalid = df["AQI"] < 0
                df.loc[invalid, "AQI"] = np.nan
                df = df.dropna(subset=["AQI"])

            print(f"  Final shape: {df.shape}")
            return df.reset_index(drop=True)

        except Exception as e:
            print(f"[ERROR] Cleaning failed: {e}")
            return df


# ─────────────────────────────────────────────
# MODULE 3: ANALYSIS (NumPy-based statistics)
# ─────────────────────────────────────────────
class Analysis:
    """Computes descriptive, distribution, correlation, and comparative statistics using NumPy."""

    def descriptive(self, df, col="AQI"):
        """Mean, Median, Std Dev, Variance using NumPy."""
        try:
            arr = df[col].dropna().values
            stats = {
                "Mean":     np.mean(arr),
                "Median":   np.median(arr),
                "Std Dev":  np.std(arr),
                "Variance": np.var(arr),
                "Min":      np.min(arr),
                "Max":      np.max(arr),
                "Count":    len(arr),
            }
            print(f"\n[Descriptive Stats] Column: {col}")
            for k, v in stats.items():
                print(f"  {k:10s}: {v:.4f}" if isinstance(v, float) else f"  {k:10s}: {v}")
            return stats
        except Exception as e:
            print(f"[ERROR] Descriptive stats failed: {e}")
            return {}

    def distribution(self, df, col="AQI"):
        """Skewness, data spread, and outlier detection using NumPy."""
        try:
            arr = df[col].dropna().values
            q1, q3 = np.percentile(arr, 25), np.percentile(arr, 75)
            iqr = q3 - q1
            skewness = (np.mean(arr) - np.median(arr)) / (np.std(arr) + 1e-9)
            outliers = arr[(arr < q1 - 1.5 * iqr) | (arr > q3 + 1.5 * iqr)]
            print(f"\n[Distribution Analysis] {col}")
            print(f"  Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}")
            print(f"  Skewness (Pearson): {skewness:.4f}")
            print(f"  Outliers detected: {len(outliers)}")
            return {"Q1": q1, "Q3": q3, "IQR": iqr, "Skewness": skewness, "Outliers": len(outliers)}
        except Exception as e:
            print(f"[ERROR] Distribution analysis failed: {e}")
            return {}

    def correlation(self, df):
        """Pearson correlation between pollutants and AQI."""
        try:
            cols = ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3", "AQI"]
            available = [c for c in cols if c in df.columns]
            corr_matrix = df[available].corr()
            print(f"\n[Correlation with AQI]")
            if "AQI" in corr_matrix:
                corr_aqi = corr_matrix["AQI"].drop("AQI").sort_values(ascending=False)
                print(corr_aqi.to_string())
            return corr_matrix
        except Exception as e:
            print(f"[ERROR] Correlation failed: {e}")
            return pd.DataFrame()

    def comparative(self, df):
        """Compare AQI across AQI_Bucket categories using NumPy."""
        try:
            if "AQI_Bucket" not in df.columns:
                print("[WARN] AQI_Bucket column not found.")
                return {}
            print(f"\n[Comparative Analysis] AQI by Bucket")
            results = {}
            for bucket, group in df.groupby("AQI_Bucket"):
                arr = group["AQI"].dropna().values
                results[bucket] = {
                    "Mean": np.mean(arr),
                    "Std":  np.std(arr),
                    "Count": len(arr)
                }
                print(f"  {bucket:15s}: Mean={np.mean(arr):.1f}, Std={np.std(arr):.1f}, n={len(arr)}")
            return results
        except Exception as e:
            print(f"[ERROR] Comparative analysis failed: {e}")
            return {}


# ─────────────────────────────────────────────
# MODULE 4: VISUALIZATION (Static)
# ─────────────────────────────────────────────
class Visualization:
    """Generates static plots: histogram, boxplot, scatter, heatmap, bar chart."""

    def __init__(self, output_dir="outputs"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        sns.set_theme(style="darkgrid")

    def histogram(self, df, col="AQI"):
        try:
            fig, ax = plt.subplots(figsize=(9, 5))
            ax.hist(df[col].dropna(), bins=40, color="#2196F3", edgecolor="white", alpha=0.85)
            ax.axvline(np.mean(df[col].dropna()), color="red", linestyle="--", label=f"Mean={np.mean(df[col].dropna()):.1f}")
            ax.axvline(np.median(df[col].dropna()), color="orange", linestyle="--", label=f"Median={np.median(df[col].dropna()):.1f}")
            ax.set_title("AQI Distribution (Histogram)", fontsize=14, fontweight="bold")
            ax.set_xlabel("AQI Value"); ax.set_ylabel("Frequency")
            ax.legend()
            path = os.path.join(self.output_dir, "static_histogram.png")
            plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
            print(f"[Saved] {path}")
        except Exception as e:
            print(f"[ERROR] Histogram: {e}")

    def boxplot(self, df):
        try:
            order = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
            present = [b for b in order if b in df["AQI_Bucket"].unique()]
            fig, ax = plt.subplots(figsize=(11, 6))
            df_box = df[df["AQI_Bucket"].isin(present)]
            colors = ["#4CAF50","#8BC34A","#FFC107","#FF9800","#F44336","#9C27B0"]
            bp = ax.boxplot([df_box[df_box["AQI_Bucket"] == b]["AQI"].dropna().values for b in present],
                            labels=present, patch_artist=True, notch=False)
            for patch, color in zip(bp["boxes"], colors[:len(present)]):
                patch.set_facecolor(color)
            ax.set_title("AQI Distribution by Bucket (Boxplot)", fontsize=14, fontweight="bold")
            ax.set_xlabel("AQI Bucket"); ax.set_ylabel("AQI Value")
            path = os.path.join(self.output_dir, "static_boxplot.png")
            plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
            print(f"[Saved] {path}")
        except Exception as e:
            print(f"[ERROR] Boxplot: {e}")

    def scatter(self, df, x="PM2.5", y="AQI"):
        try:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.scatter(df[x].dropna(), df.loc[df[x].notna(), y], alpha=0.3, s=8, color="#E91E63")
            m, b = np.polyfit(df[[x, y]].dropna()[x], df[[x, y]].dropna()[y], 1)
            xs = np.linspace(df[x].min(), df[x].max(), 200)
            ax.plot(xs, m * xs + b, color="black", linewidth=1.5, label=f"y={m:.2f}x+{b:.1f}")
            ax.set_title(f"Scatter: {x} vs {y}", fontsize=14, fontweight="bold")
            ax.set_xlabel(x); ax.set_ylabel(y); ax.legend()
            path = os.path.join(self.output_dir, "static_scatter.png")
            plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
            print(f"[Saved] {path}")
        except Exception as e:
            print(f"[ERROR] Scatter: {e}")

    def heatmap(self, corr_matrix):
        try:
            fig, ax = plt.subplots(figsize=(10, 8))
            mask = np.zeros_like(corr_matrix, dtype=bool)
            mask[np.triu_indices_from(mask)] = True
            sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
                        mask=mask, ax=ax, linewidths=0.5, vmin=-1, vmax=1)
            ax.set_title("Pollutant Correlation Heatmap", fontsize=14, fontweight="bold")
            path = os.path.join(self.output_dir, "static_heatmap.png")
            plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
            print(f"[Saved] {path}")
        except Exception as e:
            print(f"[ERROR] Heatmap: {e}")

    def bar_aqi_bucket(self, df):
        try:
            counts = df["AQI_Bucket"].value_counts()
            order = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
            counts = counts.reindex([o for o in order if o in counts.index])
            colors = ["#4CAF50","#8BC34A","#FFC107","#FF9800","#F44336","#9C27B0"]
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(counts.index, counts.values, color=colors[:len(counts)], edgecolor="white")
            ax.set_title("Record Count by AQI Bucket", fontsize=14, fontweight="bold")
            ax.set_xlabel("AQI Bucket"); ax.set_ylabel("Count")
            for i, v in enumerate(counts.values):
                ax.text(i, v + 20, str(v), ha="center", fontsize=9)
            path = os.path.join(self.output_dir, "static_bar_bucket.png")
            plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
            print(f"[Saved] {path}")
        except Exception as e:
            print(f"[ERROR] Bar chart: {e}")


# ─────────────────────────────────────────────
# MODULE 5: ANIMATION
# ─────────────────────────────────────────────
class AnimationModule:
    """Creates animated visualizations using Matplotlib Animation."""

    def __init__(self, output_dir="outputs"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def aqi_trend_animation(self, df, city="Delhi"):
        """Animated line chart: AQI trend over time for a city."""
        try:
            city_df = df[df["City"] == city].copy() if "City" in df.columns else df.copy()
            city_df = city_df.dropna(subset=["AQI"]).sort_values("Date")
            if len(city_df) < 10:
                print(f"[WARN] Not enough data for {city} animation, using all cities")
                city_df = df.dropna(subset=["AQI"]).sort_values("Date").head(200)

            dates = city_df["Date"].values[:120]
            aqi_vals = city_df["AQI"].values[:120]

            fig, ax = plt.subplots(figsize=(10, 5))
            line, = ax.plot([], [], color="#2196F3", linewidth=2)
            ax.set_xlim(0, len(dates))
            ax.set_ylim(0, max(aqi_vals) * 1.1)
            ax.set_title(f"AQI Trend Over Time – {city}", fontsize=13, fontweight="bold")
            ax.set_xlabel("Time Steps"); ax.set_ylabel("AQI Value")
            ax.axhline(100, color="orange", linestyle="--", alpha=0.5, label="Moderate threshold")
            ax.axhline(200, color="red", linestyle="--", alpha=0.5, label="Poor threshold")
            ax.legend(loc="upper right")

            def update(frame):
                line.set_data(range(frame), aqi_vals[:frame])
                return line,

            ani = animation.FuncAnimation(fig, update, frames=len(dates),
                                          interval=60, blit=True)
            path = os.path.join(self.output_dir, "animation_aqi_trend.gif")
            ani.save(path, writer="pillow", fps=20)
            plt.close()
            print(f"[Saved] {path}")
        except Exception as e:
            print(f"[ERROR] AQI trend animation: {e}")

    def pollution_bar_race(self, df):
        """Animated bar chart: average PM2.5 by AQI bucket shifting over simulated time."""
        try:
            buckets = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
            present = [b for b in buckets if b in df["AQI_Bucket"].unique()]
            means = [df[df["AQI_Bucket"] == b]["PM2.5"].mean() for b in present]
            colors = ["#4CAF50","#8BC34A","#FFC107","#FF9800","#F44336","#9C27B0"][:len(present)]

            fig, ax = plt.subplots(figsize=(10, 5))

            def update(frame):
                ax.clear()
                noise = np.random.normal(0, 2, len(present))
                vals = np.array(means) + noise * (frame / 30)
                ax.barh(present, vals, color=colors)
                ax.set_xlim(0, max(means) * 1.3)
                ax.set_title(f"Avg PM2.5 by AQI Category (Frame {frame+1})",
                             fontsize=12, fontweight="bold")
                ax.set_xlabel("PM2.5 (µg/m³)")

            ani = animation.FuncAnimation(fig, update, frames=40, interval=120)
            path = os.path.join(self.output_dir, "animation_pm25_race.gif")
            ani.save(path, writer="pillow", fps=8)
            plt.close()
            print(f"[Saved] {path}")
        except Exception as e:
            print(f"[ERROR] Bar race animation: {e}")


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  AQI Analysis Pipeline | OLARTE, DENIEL A. | TUPM-25-0841")
    print("=" * 60)

    # 1. Ingest
    ingester = DataIngestion(base_path="data")
    station_day = ingester.load("station_day.csv", parse_dates=["Date"])
    stations    = ingester.load("stations.csv")
    city_day    = ingester.load("city_day.csv",    parse_dates=["Date"])

    if station_day is None or stations is None:
        print("[FATAL] Required datasets missing. Place CSVs in the /data folder.")
        return

    # Merge station + metadata
    df = station_day.merge(stations, on="StationId", how="left")

    # 2. Clean
    cleaner = DataCleaning()
    df       = cleaner.clean(df,       name="station_day")
    city_day = cleaner.clean(city_day, name="city_day")

    # Save cleaned
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/dataset_cleaned.csv", index=False)
    print("[Saved] data/dataset_cleaned.csv")

    # 3. Analyse
    analyst = Analysis()
    analyst.descriptive(df)
    analyst.distribution(df)
    corr_matrix = analyst.correlation(df)
    analyst.comparative(df)

    # 4. Visualise
    viz = Visualization(output_dir="outputs")
    viz.histogram(df)
    viz.boxplot(df)
    viz.scatter(df, x="PM2.5", y="AQI")
    viz.heatmap(corr_matrix)
    viz.bar_aqi_bucket(df)

    # 5. Animate
    anim = AnimationModule(output_dir="outputs")
    if city_day is not None and "City" in city_day.columns:
        anim.aqi_trend_animation(city_day, city="Delhi")
        anim.pollution_bar_race(city_day)
    else:
        anim.aqi_trend_animation(df)
        anim.pollution_bar_race(df)

    print("\n" + "=" * 60)
    print("  Pipeline complete. Check the /outputs folder.")
    print("=" * 60)


if __name__ == "__main__":
    main()
