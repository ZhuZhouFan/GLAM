"""Preprocess raw CSI300 minute-level data into daily RV.

NOTE: This is a reference script. The raw data is not publicly available.
Pre-computed RV data is provided in ``RV/data/``.
"""

import pandas as pd
import numpy as np
from tqdm import tqdm
import gc
import argparse
from scipy import stats

def detect_and_remove_outliers(prices, method='iqr', multiplier=3.0):
    """
    Detect and remove outliers from price data.
    
    Parameters
    ----------
    prices : array-like
        Price data to clean
    method : str, default='iqr'
        Method for outlier detection: 'iqr', 'zscore', or 'percentile'
    multiplier : float, default=3.0
        Multiplier for IQR method (e.g., 1.5 for standard, 3.0 for more conservative)
        
    Returns
    -------
    clean_prices : array
        Prices with outliers removed
    outlier_mask : array
        Boolean mask indicating which prices were outliers
    """
    prices = np.array(prices)
    
    if method == 'iqr':
        # Interquartile Range method
        Q1 = np.percentile(prices, 25)
        Q3 = np.percentile(prices, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        outlier_mask = (prices < lower_bound) | (prices > upper_bound)
        
    elif method == 'zscore':
        # Z-score method
        z_scores = np.abs(stats.zscore(prices))
        outlier_mask = z_scores > multiplier
        
    elif method == 'percentile':
        # Percentile-based method
        lower_bound = np.percentile(prices, 0.5)  # Bottom 0.5%
        upper_bound = np.percentile(prices, 99.5)  # Top 0.5%
        outlier_mask = (prices < lower_bound) | (prices > upper_bound)
        
    else:
        raise ValueError("Method must be 'iqr', 'zscore', or 'percentile'")
    
    clean_prices = prices[~outlier_mask]
    
    return clean_prices, outlier_mask


def main(remove_outliers=True,
         outlier_method='iqr',
         outlier_multiplier=3.0):
    """
    Main function to calculate daily realized volatility from CSI300 minute-level data.
    
    RV = sum of squared log-returns at minute level
    Log-returns are calculated between consecutive minute-level close prices.
    
    Parameters
    ----------
    remove_outliers : bool, default=True
        If True, remove outliers from price data before calculating RV.
    outlier_method : str, default='iqr'
        Method for outlier detection: 'iqr', 'zscore', or 'percentile'
    outlier_multiplier : float, default=3.0
        Multiplier for IQR method (e.g., 1.5 for standard, 3.0 for more conservative)
    """
    
    # Use list to collect results
    rv_records = []
    
    # Read the single compressed CSV file containing all years (2010-2024)
    data_path = '/home/linyuchang/zzf/GLAM_data//CSI300.csv.gz'
    
    print("Loading CSI300 data from compressed file...")
    # Read CSV - CSI300 data has columns: datetime, order_book_id, open, close, high, low, volume, total_turnover
    # Data is already at minute level, so we only need datetime and close price
    # pandas can read .gz files directly
    df = pd.read_csv(data_path, usecols=['datetime', 'close', 'volume'])
    df = df.loc[df['volume'] > 0, :] # remove the data with volume = 0
        
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.set_index('datetime')
    df = df.sort_index()
    
    # Extract date for grouping
    df['date'] = df.index.date
    dates = df['date'].unique()
    
    print(f"Processing {len(dates)} trading days...")
    
    for date in tqdm(dates):
        
        daily_df = df[df['date'] == date].copy()
        
        # CSI300 data is already at minute level, check minimum number of minutes
        # Typical trading day should have around 240 minutes (4 hours)
        if daily_df.shape[0] < 10:
            # Clean up before continuing
            del daily_df
            continue
        
        outlier_percentage = 0.0
        
        # Remove outliers from close price data if requested
        if remove_outliers:
            original_count = len(daily_df)
            clean_prices, outlier_mask = detect_and_remove_outliers(
                daily_df['close'], 
                method=outlier_method, 
                multiplier=outlier_multiplier
            )
            
            # Filter the dataframe to remove outliers
            daily_df = daily_df[~outlier_mask]
            outlier_count = original_count - len(daily_df)
            
            outlier_percentage = outlier_count / original_count
            
            # If we removed outliers, update the dataframe
            if outlier_count > 0:
                daily_df = daily_df.copy()  # Ensure we have a clean copy
                daily_df['close'] = clean_prices
        
        # Calculate log-returns from consecutive close prices
        # Since data is already at minute level, directly calculate returns
        min_log_return = np.log(daily_df['close']).diff()
        
        # Remove the first NaN value from diff
        min_log_return = min_log_return.dropna()
        
        # Calculate the realized volatility
        rv = (min_log_return ** 2).sum()
        rv_records.append({'DATE': str(date), 'RV': rv, 'Outlier_Percentage': outlier_percentage})
        
        # Explicitly delete temporary objects to free memory
        del daily_df, min_log_return
    
    # Delete the dataframe and force garbage collection
    del df, dates
    gc.collect()
    
    rv_table = pd.DataFrame(rv_records)
    rv_table['SQRT_RV'] = np.sqrt(rv_table['RV'])
    rv_table['LOG_RV'] = np.log(rv_table['RV'])
    
    return rv_table


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(
        description='Calculate daily realized volatility from minute-level CSI300 data.'
    )
    
    parser.add_argument(
        '--outlier_method',
        type=str,
        default='iqr',
        choices=['iqr', 'zscore', 'percentile'],
        help='Method for outlier detection. Default: iqr'
    )
    
    parser.add_argument(
        '--outlier_multiplier',
        type=float,
        default=10.0,
        help='Multiplier for outlier detection (e.g., 1.5, 3.0, 10.0). Default: 10.0'
    )
    
    parser.add_argument(
        '--no_outlier_removal',
        action='store_true',
        help='Disable outlier removal. Default: outliers are removed.'
    )
    
    args = parser.parse_args()
    
    # Calculate RV
    rv_table = main(
        remove_outliers=not args.no_outlier_removal,
        outlier_method=args.outlier_method,
        outlier_multiplier=args.outlier_multiplier
    )
    
    # Save results
    if args.no_outlier_removal:
        output_path = f'/home/linyuchang/zzf/GLAM_data//CSI300_RV_no_outlier_removal_regular_hours.csv'
    else:
        output_path = f'/home/linyuchang/zzf/GLAM_data//CSI300_RV_{args.outlier_method}{int(args.outlier_multiplier)}_regular_hours.csv'
        
    rv_table.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")