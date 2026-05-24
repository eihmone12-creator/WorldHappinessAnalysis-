import pandas as pd
import os
import glob

print("=" * 60)
print("LOADING ALL WORLD HAPPINESS DATA")
print("=" * 60)

# Find all Excel files
excel_files = glob.glob("*.xlsx")
print(f"\nFound Excel files: {excel_files}")

# Define the columns we want to extract
columns_to_extract = [
    'Country', 'Regional indicator', 'Ladder score', 
    'Logged GDP per capita', 'Social support', 
    'Healthy life expectancy', 'Freedom to make life choices',
    'Generosity', 'Perceptions of corruption'
]

# Alternative column names (for different year formats)
alt_column_names = {
    'Country': ['Country', 'country', 'Country name'],
    'Regional indicator': ['Regional indicator', 'region', 'Region'],
    'Ladder score': ['Ladder score', 'Happiness Score', 'Score', 'Life Ladder'],
    'Logged GDP per capita': ['Logged GDP per capita', 'GDP per capita', 'Economy (GDP per Capita)'],
    'Social support': ['Social support', 'Family', 'Social Support'],
    'Healthy life expectancy': ['Healthy life expectancy', 'Health', 'Life expectancy'],
    'Freedom to make life choices': ['Freedom to make life choices', 'Freedom', 'Choice'],
    'Generosity': ['Generosity', 'Generosity'],
    'Perceptions of corruption': ['Perceptions of corruption', 'Corruption', 'Trust (Government Corruption)']
}

all_data = []

for file in excel_files:
    print(f"\nProcessing: {file}")
    
    try:
        # Try to extract year from filename
        if '2015' in file:
            year = 2015
        elif '2016' in file:
            year = 2016
        elif '2017' in file:
            year = 2017
        elif '2018' in file:
            year = 2018
        elif '2019' in file:
            year = 2019
        elif '20' in file:
            # Extract year from WHR20, WHR21, etc.
            import re
            year_match = re.search(r'WHR(\d{2})', file)
            if year_match:
                year = 2000 + int(year_match.group(1))
            else:
                year = 2020  # default
        else:
            year = None
        
        if year is None:
            print(f"  Could not determine year for {file}, skipping")
            continue
        
        # Read the Excel file
        df = pd.read_excel(file)
        
        print(f"  Original columns: {df.columns.tolist()[:5]}...")
        
        # Map columns
        row_data = {'year': year}
        
        for target_col, possible_names in alt_column_names.items():
            for name in possible_names:
                if name in df.columns:
                    # Get the value from first row (or appropriate row)
                    # WHR files usually have data starting from row 0
                    value = df[name].iloc[0] if len(df) > 0 else None
                    row_data[target_col] = value
                    break
        
        all_data.append(row_data)
        print(f"  ✓ Extracted data for year {year}")
        
    except Exception as e:
        print(f"  ✗ Error: {e}")

# Create DataFrame
if all_data:
    master_df = pd.DataFrame(all_data)
    print(f"\n" + "=" * 60)
    print(f"✓ Created master dataset: {master_df.shape}")
    print(f"✓ Years included: {sorted(master_df['year'].unique())}")
    
    # Save to CSV
    master_df.to_csv('complete_happiness_data.csv', index=False)
    print(f"✓ Saved to 'complete_happiness_data.csv'")
    
    print("\nPreview of data:")
    print(master_df)
else:
    print("\n❌ No data was extracted!")