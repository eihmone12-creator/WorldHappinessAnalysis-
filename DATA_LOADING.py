import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
import glob
import warnings
warnings.filterwarnings('ignore')

# ============================================
# AUTO-DETECT AVAILABLE FILES
# ============================================

def find_available_files(directory='.'):
    """Automatically find all WHR Excel files in the directory"""
    
    # Look for all Excel files
    all_excel_files = glob.glob(os.path.join(directory, "*.xlsx"))
    
    # Define patterns for WHR files
    whr_patterns = [
        "2015_WHR.xlsx", "2016_WHR.xlsx", "2017_WHR.xlsx", 
        "2018_WHR.xlsx", "2019_WHR.xlsx",
        "WHR20_Data_Figure_2.1.xlsx", "WHR21_Data_Figure_2.1.xlsx",
        "WHR22_Data_Figure_2.1.xlsx", "WHR23_Data_Figure_2.1.xlsx",
        "WHR24_Data_Figure_2.1.xlsx", "WHR25_Data_Figure_2.1v3.xlsx",
        "WHR26_Data_Figure_2.1.xlsx"
    ]
    
    # Alternative patterns (some files might have different names)
    alt_patterns = {
        2020: ["WHR20_Data_Figure_2.1.xlsx", "WHR_2020.xlsx", "2020_WHR.xlsx"],
        2021: ["WHR21_Data_Figure_2.1.xlsx", "WHR_2021.xlsx", "2021_WHR.xlsx"],
        2022: ["WHR22_Data_Figure_2.1.xlsx", "WHR_2022.xlsx", "2022_WHR.xlsx"],
        2023: ["WHR23_Data_Figure_2.1.xlsx", "WHR_2023.xlsx", "2023_WHR.xlsx"],
        2024: ["WHR24_Data_Figure_2.1.xlsx", "WHR_2024.xlsx", "2024_WHR.xlsx"],
        2025: ["WHR25_Data_Figure_2.1v3.xlsx", "WHR_2025.xlsx", "2025_WHR.xlsx"],
        2025: ["WHR26_Data_Figure_2.1.xlsx", "WHR_2025.xlsx", "2025_WHR.xlsx"]
    }
    
    # Map year to actual filename found
    file_mapping = {}
    
    # First try exact matches
    for pattern in whr_patterns:
        filepath = os.path.join(directory, pattern)
        if os.path.exists(filepath):
            # Extract year from pattern
            if pattern.startswith("2015"): year = 2015
            elif pattern.startswith("2016"): year = 2016
            elif pattern.startswith("2017"): year = 2017
            elif pattern.startswith("2018"): year = 2018
            elif pattern.startswith("2019"): year = 2019
            elif "20" in pattern:
                # Extract year from WHR20, WHR21, etc.
                year = int(pattern[3:5]) + 2000 if pattern[3:5].isdigit() else None
            else:
                year = None
            
            if year:
                file_mapping[year] = filepath
    
    # If still missing years, try alternative patterns
    for year, patterns in alt_patterns.items():
        if year not in file_mapping:
            for pattern in patterns:
                filepath = os.path.join(directory, pattern)
                if os.path.exists(filepath):
                    file_mapping[year] = filepath
                    break
    
    return file_mapping

# ============================================
# 1. DATA COLLECTION - Load and Combine Files
# ============================================

def load_and_combine_whr_data(file_mapping):
    """
    Load all WHR files and combine into master panel dataset
    """
    
    all_years_data = []
    
    # Column name mappings for different year formats
    column_mappings = {
        'Ladder Score': ['Ladder score', 'Happiness Score', 'Life Ladder', 'Score', 'Ladder'],
        'GDP per person': ['GDP per capita', 'Log GDP per capita', 'Economy (GDP per Capita)', 'GDP', 'Log GDP'],
        'Social support': ['Social support', 'Family', 'Social Support'],
        'Healthy life expectancy': ['Healthy life expectancy', 'Health', 'Life expectancy'],
        'Freedom': ['Freedom', 'Freedom to make life choices', 'Choice'],
        'Generosity': ['Generosity', 'Generosity (Gift)'],
        'Perceptions of corruption': ['Perceptions of corruption', 'Corruption', 'Govt Corruption']
    }
    
    for year, filepath in sorted(file_mapping.items()):
        try:
            print(f"  Loading {os.path.basename(filepath)}...")
            
            # Load the Excel file
            df = pd.read_excel(filepath)
            
            # Add year column
            df['year'] = year
            
            # Standardize country name column
            country_cols = [col for col in df.columns if 'country' in col.lower() or 'Country' in col]
            if country_cols:
                df = df.rename(columns={country_cols[0]: 'country'})
            else:
                # Sometimes first column is country
                df = df.rename(columns={df.columns[0]: 'country'})
            
            # Standardize target columns
            for standard_name, possible_names in column_mappings.items():
                for possible in possible_names:
                    if possible in df.columns:
                        df = df.rename(columns={possible: standard_name})
                        break
            
            # Keep only relevant columns
            relevant_cols = ['country', 'year'] + list(column_mappings.keys())
            existing_cols = [col for col in relevant_cols if col in df.columns]
            df = df[existing_cols]
            
            all_years_data.append(df)
            print(f"    ✓ {len(df)} rows, columns: {list(df.columns)}")
            
        except Exception as e:
            print(f"  ✗ Error loading {filepath}: {e}")
    
    if not all_years_data:
        raise ValueError("No files could be loaded. Please check file paths.")
    
    # Combine all years
    master_df = pd.concat(all_years_data, ignore_index=True)
    print(f"\n✓ Combined master dataset: {len(master_df)} rows")
    
    return master_df

# ============================================
# 2. STANDARDIZE COUNTRY NAMES
# ============================================

COUNTRY_NAME_MAPPING = {
    'United States': 'USA', 'United States of America': 'USA', 'USA': 'USA',
    'United Kingdom': 'UK', 'UK': 'UK', 'Great Britain': 'UK',
    'Russia': 'Russian Federation', 'Russian Federation': 'Russian Federation',
    'Iran': 'Iran, Islamic Rep.', 'Vietnam': 'Viet Nam', 'South Korea': 'Korea, Rep.',
    'Korea': 'Korea, Rep.', 'Czech Republic': 'Czechia', 'Czechia': 'Czechia',
    'Macedonia': 'North Macedonia', 'North Macedonia': 'North Macedonia',
    'Swaziland': 'Eswatini', 'Eswatini': 'Eswatini',
    'Hong Kong': 'Hong Kong SAR, China', 'Taiwan': 'Taiwan, China'
}

def standardize_country_names(df, country_col='country'):
    """Standardize country names"""
    df[country_col] = df[country_col].astype(str).replace(COUNTRY_NAME_MAPPING)
    df[country_col] = df[country_col].str.strip().str.title()
    return df

# ============================================
# 3. HANDLE MISSING VALUES
# ============================================

def handle_missing_values(df, method='median', threshold=0.5):
    """Handle missing values"""
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    initial_missing = df.isnull().sum().sum()
    
    print(f"  Initial missing values: {initial_missing}")
    
    # Drop columns with too many missing values
    for col in df.columns:
        missing_frac = df[col].isnull().mean()
        if missing_frac > threshold and missing_frac < 1.0:
            print(f"  Dropping {col} ({(missing_frac*100):.1f}% missing)")
            df = df.drop(columns=[col])
    
    # Update numeric columns after potential drops
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    if method == 'drop':
        df = df.dropna(subset=numeric_cols)
    elif method in ['mean', 'median', 'mode']:
        if method == 'mean':
            imputer = SimpleImputer(strategy='mean')
        elif method == 'median':
            imputer = SimpleImputer(strategy='median')
        else:
            imputer = SimpleImputer(strategy='most_frequent')
        
        df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    
    final_missing = df.isnull().sum().sum()
    print(f"  Final missing values: {final_missing}")
    
    return df

# ============================================
# 4. NORMALIZE NUMERICAL FEATURES
# ============================================

def normalize_features(df, exclude_cols=['country', 'year']):
    """Apply min-max scaling"""
    
    cols_to_normalize = [col for col in df.columns 
                        if col not in exclude_cols 
                        and df[col].dtype in ['float64', 'int64']]
    
    if cols_to_normalize:
        scaler = MinMaxScaler()
        df_normalized = df.copy()
        df_normalized[cols_to_normalize] = scaler.fit_transform(df[cols_to_normalize])
        df_normalized.attrs['scaler'] = scaler
        print(f"  Normalized {len(cols_to_normalize)} columns")
    else:
        df_normalized = df
        print(f"  No numeric columns to normalize")
    
    return df_normalized

# ============================================
# 5. MAIN PIPELINE
# ============================================

def create_master_panel_dataset(directory='.'):
    """
    Complete preprocessing pipeline
    """
    print("=" * 60)
    print("DATA PREPROCESSING PIPELINE")
    print("=" * 60)
    
    # Step 0: Find available files
    print("\n[0/5] Scanning for available files...")
    print(f"  Directory: {os.path.abspath(directory)}")
    
    file_mapping = find_available_files(directory)
    
    if not file_mapping:
        print("\n❌ ERROR: No WHR Excel files found!")
        print("\nPlease ensure your files are in the current directory.")
        print("Current directory contains:")
        for f in os.listdir(directory):
            if f.endswith('.xlsx') or f.endswith('.xls'):
                print(f"  - {f}")
        return None
    
    print(f"\n  Found {len(file_mapping)} files:")
    for year, path in sorted(file_mapping.items()):
        print(f"    Year {year}: {os.path.basename(path)}")
    
    # Step 1: Load and combine
    print("\n[1/5] Loading and combining files...")
    df = load_and_combine_whr_data(file_mapping)
    
    if df is None or df.empty:
        print("❌ No data loaded!")
        return None
    
    # Step 2: Standardize country names
    print("\n[2/5] Standardizing country names...")
    df = standardize_country_names(df)
    print(f"  Unique countries: {df['country'].nunique()}")
    
    # Step 3: Handle missing values
    print("\n[3/5] Handling missing values...")
    df = handle_missing_values(df, method='median', threshold=0.5)
    
    # Step 4: Normalize features
    print("\n[4/5] Normalizing numerical features...")
    df = normalize_features(df)
    
    # Step 5: Final validation
    print("\n[5/5] Final validation...")
    print(f"  Final shape: {df.shape}")
    print(f"  Years covered: {sorted(df['year'].unique())}")
    print(f"  No missing values: {df.isnull().sum().sum() == 0}")
    
    print("\n" + "=" * 60)
    print("✓ PREPROCESSING COMPLETE!")
    print("=" * 60)
    
    return df

# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    
    # Use current directory (where your script is running)
    current_dir = os.getcwd()
    print(f"\nWorking directory: {current_dir}")
    
    # List all Excel files in current directory
    print("\nExcel files in current directory:")
    excel_files = [f for f in os.listdir(current_dir) if f.endswith(('.xlsx', '.xls'))]
    for f in excel_files:
        print(f"  📄 {f}")
    
    # Create master panel dataset
    master_data = create_master_panel_dataset(directory=current_dir)
    
    if master_data is not None:
        # Display sample
        print("\n" + "=" * 60)
        print("SAMPLE OF PROCESSED DATA:")
        print("=" * 60)
        print(master_data.head(10))
        
        # Save to CSV
        output_file = 'master_happiness_panel_2015_2025.csv'
        master_data.to_csv(output_file, index=False)
        print(f"\n✓ Saved to '{output_file}'")
        
        # Summary statistics
        print("\n" + "=" * 60)
        print("SUMMARY STATISTICS:")
        print("=" * 60)
        numeric_cols = master_data.select_dtypes(include=[np.number]).columns
        print(master_data[numeric_cols].describe())
        
        # Check for inflation file
        inflation_file = 'WHI_Inflation.xlsx'
        if os.path.exists(inflation_file):
            print(f"\n✓ Found inflation data file: {inflation_file}")
            # You can add code here to merge inflation data
        else:
            print(f"\n⚠ Inflation file '{inflation_file}' not found (optional)")
    
    else:
        print("\n❌ Failed to create master dataset.")
        print("Please check that your Excel files are in the correct location.")