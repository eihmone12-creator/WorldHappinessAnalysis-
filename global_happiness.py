from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

FEATURES = [
    'gdp_per_capita',
    'social_support',
    'life_expectancy',
    'freedom',
    'generosity',
    'corruption',
]

# File naming patterns for different years (FIXED)
FILE_PATTERNS = {
    2015: '2015_WHR.xlsx',
    2016: '2016_WHR.xlsx',
    2017: '2017_WHR.xlsx',
    2018: '2018_WHR.xlsx',
    2019: '2019_WHR.xlsx',
    2020: '2020_WHR.xlsx',
    2021: '2021_WHR.xlsx',
    2022: '2022_WHR.xlsx',
    2023: '2023_WHR.xlsx',
    2024: '2024_WHR.xlsx',
    2025: '2025_WHR.xlsx',  # This is actually your 2026 data renamed
}

def find_base_dir() -> Path:
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir / 'ProjectFinal',
        script_dir / 'extracted7z' / 'ProjectFinal',
        script_dir,
    ]
    # Check for files
    for folder in candidates:
        # Check if at least 2015 file exists
        if (folder / '2015_WHR.xlsx').exists():
            print(f"Found data folder: {folder}")
            return folder
    raise FileNotFoundError(
        "Could not find the Excel files. Please ensure all WHR files (2015-2025) are in the current directory or in a 'ProjectFinal' folder."
    )


BASE_DIR = find_base_dir()
OUT_DIR = Path(__file__).resolve().parent / 'report_outputs'
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"\n📁 Data directory: {BASE_DIR}")
print(f"📂 Output directory: {OUT_DIR}\n")


def load_year(year: int) -> pd.DataFrame:
    """Load data for a specific year (2015-2025)"""
    file_path = BASE_DIR / FILE_PATTERNS[year]
    
    if not file_path.exists():
        print(f"  Warning: {FILE_PATTERNS[year]} not found for year {year}")
        return pd.DataFrame()
    
    print(f"  Loading {FILE_PATTERNS[year]}...")
    df = pd.read_excel(file_path)

    # Handle different formats based on year
    if year in [2015, 2016]:
        # 2015-2016 format
        rename_dict = {
            'Country': 'country',
            'Region': 'region',
            'Happiness Score': 'happiness_score',
            'Economy (GDP per Capita)': 'gdp_per_capita',
            'Family': 'social_support',
            'Health (Life Expectancy)': 'life_expectancy',
            'Freedom': 'freedom',
            'Generosity': 'generosity',
            'Trust (Government Corruption)': 'corruption',
        }
        # Only rename columns that exist
        for old, new in rename_dict.items():
            if old in df.columns:
                df = df.rename(columns={old: new})
        
    elif year == 2017:
        # 2017 format
        rename_dict = {
            'Country': 'country',
            'Happiness.Score': 'happiness_score',
            'Economy..GDP.per.Capita.': 'gdp_per_capita',
            'Family': 'social_support',
            'Health..Life.Expectancy.': 'life_expectancy',
            'Freedom': 'freedom',
            'Generosity': 'generosity',
            'Trust..Government.Corruption.': 'corruption',
        }
        for old, new in rename_dict.items():
            if old in df.columns:
                df = df.rename(columns={old: new})
        df['region'] = 'Unknown'
        
    elif year in [2018, 2019]:
        # 2018-2019 format
        rename_dict = {
            'Country or region': 'country',
            'Score': 'happiness_score',
            'GDP per capita': 'gdp_per_capita',
            'Social support': 'social_support',
            'Healthy life expectancy': 'life_expectancy',
            'Freedom to make life choices': 'freedom',
            'Generosity': 'generosity',
            'Perceptions of corruption': 'corruption',
        }
        for old, new in rename_dict.items():
            if old in df.columns:
                df = df.rename(columns={old: new})
        df['region'] = 'Unknown'
        
    else:  # 2020-2025 format
        # New format with different column names
        rename_dict = {
            'Country name': 'country',
            'Regional indicator': 'region',
            'Ladder score': 'happiness_score',
            'Logged GDP per capita': 'gdp_per_capita',
            'Social support': 'social_support',
            'Healthy life expectancy': 'life_expectancy',
            'Freedom to make life choices': 'freedom',
            'Generosity': 'generosity',
            'Perceptions of corruption': 'corruption',
        }
        for old, new in rename_dict.items():
            if old in df.columns:
                df = df.rename(columns={old: new})

    # Keep only the columns we need
    keep = [
        'country', 'region', 'happiness_score', 'gdp_per_capita', 'social_support',
        'life_expectancy', 'freedom', 'generosity', 'corruption'
    ]
    # Filter to existing columns
    keep = [col for col in keep if col in df.columns]
    df = df[keep].copy()
    df['year'] = year
    
    print(f"    ✓ Loaded {len(df)} countries")
    return df


def build_dataset() -> pd.DataFrame:
    """Build complete dataset for all years 2015-2025"""
    print("Loading data for years 2015-2025...")
    
    # Load all years (FIXED: only up to 2025 since you renamed 2026 to 2025)
    all_data = []
    for year in range(2015, 2026):  # Changed from 2027 to 2026
        df_year = load_year(year)
        if not df_year.empty:
            all_data.append(df_year)
            print(f"  ✓ Loaded {year}: {len(df_year)} countries")
    
    if not all_data:
        raise ValueError("No data files could be loaded!")
    
    # Combine all years
    data = pd.concat(all_data, ignore_index=True)
    print(f"\n✓ Total dataset: {len(data)} rows, {data['year'].nunique()} years")
    print(f"  Years: {sorted(data['year'].unique())}")
    print(f"  Countries: {data['country'].nunique()}")

    # Fill region information for years without region data (2017-2019)
    # Use region information from 2015-2016 and 2020-2025 as reference
    known_regions = data[data['region'] != 'Unknown'].copy()
    if len(known_regions) > 0:
        region_map = (
            known_regions.groupby('country')['region']
            .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
            .to_dict()
        )
        # Apply region mapping to unknown regions
        mask = (data['region'] == 'Unknown') | (data['region'].isna())
        data.loc[mask, 'region'] = data.loc[mask, 'country'].map(region_map).fillna('Unknown')

    # Manual region assignments for specific countries
    manual_regions = {
        'Taiwan Province of China': 'Eastern Asia',
        'Hong Kong S.A.R., China': 'Eastern Asia',
        'Trinidad & Tobago': 'Latin America and Caribbean',
        'Northern Cyprus': 'Middle East and Northern Africa',
        'North Macedonia': 'Central and Eastern Europe',
        'Gambia': 'Sub-Saharan Africa',
        'Somaliland region': 'Sub-Saharan Africa',
        'Palestinian Territories': 'Middle East and Northern Africa',
        'Kosovo': 'Central and Eastern Europe',
    }
    mask = data['region'] == 'Unknown'
    data.loc[mask, 'region'] = data.loc[mask, 'country'].map(manual_regions).fillna('Unknown')
    
    # Fill missing values with median (for any missing data)
    for col in FEATURES + ['happiness_score']:
        if col in data.columns:
            data[col] = data[col].fillna(data[col].median())
    
    print(f"✓ Final dataset: {len(data)} rows, {data['country'].nunique()} countries")
    print(f"  Regions: {data['region'].nunique()}")
    
    return data


def run_models(df: pd.DataFrame):
    """Run regression, random forest, and clustering models"""
    print("\n" + "="*60)
    print("RUNNING MODELS")
    print("="*60)
    
    X = df[FEATURES]
    y = df['happiness_score']

    # Standardize features
    X_std = (X - X.mean()) / X.std(ddof=0)
    
    # OLS with year fixed effects
    year_dummies = pd.get_dummies(df['year'], prefix='year', drop_first=True).astype(int)
    X_ols = pd.concat([X_std, year_dummies], axis=1)
    X_ols = sm.add_constant(X_ols).astype(float)
    ols = sm.OLS(y.astype(float), X_ols).fit()
    
    print(f"\n📊 OLS Regression Results:")
    print(f"  R-squared: {ols.rsquared:.4f}")
    print(f"  Adj. R-squared: {ols.rsquared_adj:.4f}")
    print(f"  F-statistic: {ols.fvalue:.2f} (p={ols.f_pvalue:.4f})")

    # Random Forest with cross-validation
    rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rf_r2 = cross_val_score(rf, X, y, cv=cv, scoring='r2')
    rf_rmse = np.sqrt(-cross_val_score(rf, X, y, cv=cv, scoring='neg_mean_squared_error'))
    rf.fit(X, y)
    
    print(f"\n🌲 Random Forest Results:")
    print(f"  5-fold CV R²: {rf_r2.mean():.4f} (±{rf_r2.std():.4f})")
    print(f"  5-fold CV RMSE: {rf_rmse.mean():.4f} (±{rf_rmse.std():.4f})")

    # Feature importance
    rf_importance = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    print(f"\n📈 Feature Importance (Random Forest):")
    for feature, importance in rf_importance.items():
        print(f"  {feature}: {importance:.4f}")

    # Scale features for clustering
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    # Evaluate different numbers of clusters
    clustering_eval = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil_score = silhouette_score(X_scaled, labels)
        db_score = davies_bouldin_score(X_scaled, labels)
        clustering_eval.append({
            'k': k,
            'silhouette_score': sil_score,
            'davies_bouldin_score': db_score,
        })
        print(f"\n🔍 k={k}: Silhouette={sil_score:.3f}, Davies-Bouldin={db_score:.3f}")

    # Choose k=3 for final clustering (based on silhouette score)
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    km_labels = km.fit_predict(X_scaled)
    agg = AgglomerativeClustering(n_clusters=3, linkage='ward')
    agg_labels = agg.fit_predict(X_scaled)
    
    # Calculate cluster stability across years
    stability_rows = []
    yearly_labels = {}
    
    for year in sorted(df['year'].unique()):
        yearly = df[df['year'] == year].copy()
        if len(yearly) >= 5:  # Need enough countries for meaningful clustering
            X_year = scaler.transform(yearly[FEATURES])
            model = KMeans(n_clusters=3, random_state=42, n_init=10)
            yearly['cluster'] = model.fit_predict(X_year)
            yearly_labels[year] = yearly[['country', 'cluster']]

    years = sorted(yearly_labels.keys())
    for a, b in zip(years[:-1], years[1:]):
        merged = yearly_labels[a].merge(yearly_labels[b], on='country', suffixes=(f'_{a}', f'_{b}'))
        if len(merged) > 0:
            ari = adjusted_rand_score(merged[f'cluster_{a}'], merged[f'cluster_{b}'])
            stability_rows.append({
                'year_pair': f'{a}-{b}',
                'common_countries': len(merged),
                'adjusted_rand_index': ari,
            })
    
    # Calculate agreement between clustering methods
    ari_between = adjusted_rand_score(km_labels, agg_labels)
    print(f"\n🤝 Agreement between K-means and Hierarchical: ARI={ari_between:.3f}")

    return {
        'ols': ols,
        'rf_r2_mean': rf_r2.mean(),
        'rf_r2_std': rf_r2.std(),
        'rf_rmse_mean': rf_rmse.mean(),
        'rf_rmse_std': rf_rmse.std(),
        'rf_importance': rf_importance,
        'clustering_eval': pd.DataFrame(clustering_eval),
        'X_scaled': X_scaled,
        'kmeans': km,
        'agg_labels': agg_labels,
        'ari_between_methods': ari_between,
        'stability': pd.DataFrame(stability_rows),
        'scaler': scaler,
    }


def save_summary_tables(df: pd.DataFrame, models: dict):
    """Save all results to CSV files"""
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)
    
    # Predictor correlations and importance
    corr = {col: df['happiness_score'].corr(df[col]) for col in FEATURES}
    predictor_table = pd.DataFrame({
        'Correlation_with_happiness': pd.Series(corr).round(4),
        'Standardized_OLS_beta': models['ols'].params[FEATURES].round(4),
        'OLS_p_value': models['ols'].pvalues[FEATURES].round(6),
        'OLS_significant': models['ols'].pvalues[FEATURES] < 0.05,
        'RF_importance': models['rf_importance'].round(4),
    })
    predictor_table.to_csv(OUT_DIR / 'table_predictor_results.csv')
    print("  ✓ Predictor results table")

    # Cluster profiles
    cluster_df = df.copy()
    cluster_df['cluster'] = models['kmeans'].labels_
    cluster_summary = cluster_df.groupby('cluster')[['happiness_score'] + FEATURES].agg(['mean', 'std']).round(3)
    cluster_summary['n_countries'] = cluster_df['cluster'].value_counts().sort_index()
    cluster_summary.to_csv(OUT_DIR / 'table_cluster_profiles.csv')
    print("  ✓ Cluster profiles table")

    # Cluster validity
    models['clustering_eval'].round(4).to_csv(OUT_DIR / 'table_cluster_validity.csv', index=False)
    print("  ✓ Cluster validity table")
    
    # Cluster stability
    if len(models['stability']) > 0:
        models['stability'].round(4).to_csv(OUT_DIR / 'table_cluster_stability.csv', index=False)
        print("  ✓ Cluster stability table")
    
    # Yearly summary statistics
    yearly_summary = df.groupby('year')['happiness_score'].agg(['mean', 'std', 'min', 'max', 'count']).round(4)
    yearly_summary.to_csv(OUT_DIR / 'table_yearly_summary.csv')
    print("  ✓ Yearly summary table")
    
    # Regional summary
    regional_summary = df.groupby('region')['happiness_score'].agg(['mean', 'std', 'count']).round(4).sort_values('mean', ascending=False)
    regional_summary.to_csv(OUT_DIR / 'table_regional_summary.csv')
    print("  ✓ Regional summary table")


def make_figures(df: pd.DataFrame, models: dict):
    """Create all visualization figures"""
    print("\n" + "="*60)
    print("CREATING FIGURES")
    print("="*60)
    
    # Figure 1: Regional happiness heatmap over time
    region_avg = df.groupby('region')['happiness_score'].mean().sort_values(ascending=False)
    pivot = df.groupby(['region', 'year'])['happiness_score'].mean().unstack()
    pivot = pivot.reindex(index=region_avg.index)
    
    fig, ax = plt.subplots(figsize=(14, 8), dpi=200)
    # Using coolwarm colormap (blue for low, red for high)
    im = ax.imshow(pivot.values, aspect='auto', cmap='coolwarm')
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)
    ax.set_title('Average Happiness Score by Region and Year (2015-2025)', fontsize=14, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label('Happiness Score', fontsize=11)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            if not pd.isna(pivot.iloc[i, j]):
                ax.text(j, i, f"{pivot.iloc[i, j]:.2f}", ha='center', va='center', fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig_region_year_heatmap.png', bbox_inches='tight')
    plt.close(fig)
    print("  ✓ Figure 1: Regional heatmap")

    # Figure 2: Correlation heatmap
    corr = df[['happiness_score'] + FEATURES].corr()
    fig, ax = plt.subplots(figsize=(8, 7), dpi=200)
    # Using RdBu_r colormap (red for positive, blue for negative correlation)
    im = ax.imshow(corr.values, cmap='coolwarm', vmin=-1, vmax=1)
    labels = corr.columns
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_title('Correlation Heatmap: Happiness and Key Predictors', fontsize=14, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label('Correlation', fontsize=11)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha='center', va='center', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig_correlation_heatmap.png', bbox_inches='tight')
    plt.close(fig)
    print("  ✓ Figure 2: Correlation heatmap")

    # Figure 3: PCA visualization of clusters
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(models['X_scaled'])
    fig, ax = plt.subplots(figsize=(10, 7), dpi=200)
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=models['kmeans'].labels_, 
                        cmap='coolwarm', s=30, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax.set_title('K-means Country Clusters in PCA Space (k=2)' ,fontsize=14,fontweight='bold')
    ax.set_xlabel(f'First Principal Component ({pca.explained_variance_ratio_[0]*100:.1f}% variance)', fontsize=11)
    ax.set_ylabel(f'Second Principal Component ({pca.explained_variance_ratio_[1]*100:.1f}% variance)', fontsize=11)
    legend = ax.legend(*scatter.legend_elements(), title='Cluster', loc='best')
    ax.add_artist(legend)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig_cluster_pca.png', bbox_inches='tight')
    plt.close(fig)
    print("  ✓ Figure 3: PCA cluster visualization")

    # Figure 4: Temporal stability of clusters
    if len(models['stability']) > 0:
        stability = models['stability']
        fig, ax = plt.subplots(figsize=(12, 6), dpi=200)
        bars = ax.bar(stability['year_pair'], stability['adjusted_rand_index'], 
                      color='#2E86AB', edgecolor='black')
        ax.set_ylim(0, 1)
        ax.set_ylabel('Adjusted Rand Index', fontsize=12)
        ax.set_xlabel('Year Pairs', fontsize=12)
        ax.set_title('Temporal Stability of Country Clusters Across Consecutive Years', 
                    fontsize=14, fontweight='bold')
        ax.axhline(y=0.7, color='green', linestyle='--', label='Good stability (0.7)')
        ax.axhline(y=0.5, color='orange', linestyle='--', label='Moderate stability (0.5)')
        ax.legend()
        for bar, value in zip(bars, stability['adjusted_rand_index']):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                   f'{value:.3f}', ha='center', va='bottom', fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
        fig.tight_layout()
        fig.savefig(OUT_DIR / 'fig_cluster_stability.png', bbox_inches='tight')
        plt.close(fig)
        print("  ✓ Figure 4: Cluster stability")
    
    # Figure 5: Happiness trend over time
    yearly_trend = df.groupby('year')['happiness_score'].agg(['mean', 'std'])
    fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
    ax.plot(yearly_trend.index, yearly_trend['mean'], 'o-', linewidth=2, markersize=8, color='#2E86AB')
    ax.fill_between(yearly_trend.index, 
                    yearly_trend['mean'] - yearly_trend['std'], 
                    yearly_trend['mean'] + yearly_trend['std'], 
                    alpha=0.2, color='#2E86AB')
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Happiness Score', fontsize=12)
    ax.set_title('Global Happiness Trend (2015-2025)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig_happiness_trend.png', bbox_inches='tight')
    plt.close(fig)
    print("  ✓ Figure 5: Happiness trend")
    
    # Figure 6: Feature importance bar chart
    fig, ax = plt.subplots(figsize=(8, 6), dpi=200)
    importance_df = models['rf_importance'].sort_values()
    ax.barh(importance_df.index, importance_df.values, color='#A23B72', edgecolor='black')
    ax.set_xlabel('Importance Score', fontsize=12)
    ax.set_title('Random Forest Feature Importance', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig_feature_importance.png', bbox_inches='tight')
    plt.close(fig)
    print("  ✓ Figure 6: Feature importance")


def main():
    """Main execution function"""
    print("="*60)
    print("WORLD HAPPINESS REPORT - COMPLETE ANALYSIS")
    print("2015-2025")
    print("="*60)
    
    try:
        # Build the complete dataset
        df = build_dataset()
        
        # Save the merged dataset
        output_file = OUT_DIR / 'merged_happiness_panel_2015_2025.csv'
        df.to_csv(output_file, index=False)
        print(f"\n✓ Saved merged dataset to {output_file}")
        
        # Run all models
        models = run_models(df)
        
        # Save results
        save_summary_tables(df, models)
        
        # Create figures
        make_figures(df, models)
        
        # Print final summary
        print("\n" + "="*60)
        print("✅ ANALYSIS COMPLETE!")
        print("="*60)
        print(f"\n📁 Data folder: {BASE_DIR}")
        print(f"📂 Outputs saved to: {OUT_DIR}")
        print(f"\n📊 Model Performance:")
        print(f"   • Random Forest 5-fold CV R²: {models['rf_r2_mean']:.4f} (±{models['rf_r2_std']:.4f})")
        print(f"   • Random Forest 5-fold CV RMSE: {models['rf_rmse_mean']:.4f} (±{models['rf_rmse_std']:.4f})")
        print(f"   • OLS R-squared: {models['ols'].rsquared:.4f}")
        print(f"   • OLS Adj. R-squared: {models['ols'].rsquared_adj:.4f}")
        
        print(f"\n🔍 Optimal Number of Clusters:")
        best_k = models['clustering_eval'].loc[models['clustering_eval']['silhouette_score'].idxmax(), 'k']
        best_score = models['clustering_eval']['silhouette_score'].max()
        print(f"   • k={int(best_k)} with silhouette score={best_score:.4f}")
        
        print(f"\n📈 Top 3 Most Important Features:")
        for i, (feature, importance) in enumerate(models['rf_importance'].head(3).items(), 1):
            print(f"   {i}. {feature}: {importance:.4f}")
        
        print(f"\n🌍 Dataset Summary:")
        print(f"   • Total observations: {len(df)}")
        print(f"   • Countries: {df['country'].nunique()}")
        print(f"   • Years: {df['year'].nunique()}")
        print(f"   • Regions: {df['region'].nunique()}")
        
        print("\n✅ All outputs saved successfully!")
        
    except Exception as e:
        print(f'\n❌ Error: {e}', file=sys.stderr)
        import traceback
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()