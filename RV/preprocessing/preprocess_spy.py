"""Preprocess raw SPY tick-level data into daily RV.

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


def filter_regular_trading_hours(df):
    # Extract time component from datetime index
    time_only = df.index.time
    
    # Define regular trading hours (9:30 AM - 4:00 PM)
    start_time = pd.Timestamp('09:30:00').time()
    end_time = pd.Timestamp('16:00:00').time()
    
    # Create mask for regular trading hours
    trading_hours_mask = (time_only >= start_time) & (time_only <= end_time)
    
    return df[trading_hours_mask]


def main(use_vwap=False, 
         remove_outliers=True,
         regular_hours_only=True,
         outlier_method='iqr',
         outlier_multiplier=3.0):
    """
    Main function to run the complete analysis pipeline.
    Calculate daily realized volatility from tick-by-tick data.
    
    RV = sum of squared log-returns at minute level
    Log-returns are calculated between consecutive minute-level prices.
    
    Parameters
    ----------
    use_vwap : bool, default=False
        If True, use VWAP (Volume-Weighted Average Price) for minute-level prices.
        If False, use close-to-open prices for minute-level log-returns.
    remove_outliers : bool, default=True
        If True, remove outliers from price data before calculating RV.
    outlier_method : str, default='iqr'
        Method for outlier detection: 'iqr', 'zscore', or 'percentile'
    outlier_multiplier : float, default=3.0
        Multiplier for IQR method (e.g., 1.5 for standard, 3.0 for more conservative)
    """
    
    # Use list to collect results
    rv_records = []
    
    for yr in tqdm([2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]):
    # for yr in tqdm([2010]):
        data_path = f'/home/linyuchang/zzf/GLAM_data//SPY_{yr}.csv'
        
        # Read CSV with optimizations: only load necessary columns and use efficient dtypes
        if use_vwap:
            df = pd.read_csv(data_path, usecols=['DATE', 'TIME_M', 'PRICE', 'SIZE'])
        else:
            df = pd.read_csv(data_path, usecols=['DATE', 'TIME_M', 'PRICE'])
            
        df['DATETIME'] = pd.to_datetime(df['DATE'] + ' ' + df['TIME_M'])
        df = df.set_index('DATETIME')
        df = df.sort_index()
        
        # Filter to regular trading hours if requested
        if regular_hours_only:
            df = filter_regular_trading_hours(df)
        
        dates = df['DATE'].unique()
        dates.sort()
        
        for date in dates:
            daily_df = df.query(f"DATE == '{date}'")
            
            # if the daily data is less than 5000, skip
            if daily_df.shape[0] < 5000:
                # Clean up before continuing
                del daily_df
                continue
            
            outlier_percentage = 0.0
            
            # Remove outliers from price data if requested
            if remove_outliers:
                original_count = len(daily_df)
                clean_prices, outlier_mask = detect_and_remove_outliers(
                    daily_df['PRICE'], 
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
                    daily_df['PRICE'] = clean_prices
            
            # Calculate the minute-level log-returns
            if use_vwap:
                # Calculate VWAP (Volume-Weighted Average Price) for each minute
                # VWAP = sum(price * volume) / sum(volume)
                def vwap_func(group):
                    total_volume = group['SIZE'].sum()
                    # If no trading in this minute (total_volume = 0), return NaN
                    # This avoids division by zero and properly handles empty minutes
                    if total_volume == 0 or pd.isna(total_volume):
                        return np.nan
                    return (group['PRICE'] * group['SIZE']).sum() / total_volume
                
                minute_vwap = daily_df.resample('1min').apply(vwap_func)
                
                # Calculate log-returns between consecutive minute VWAPs
                # NaN values from empty minutes will propagate to log-returns
                min_log_return = np.log(minute_vwap).diff()
                
                # Remove the missing values (NaN from empty minutes and from diff)
                min_log_return = min_log_return.dropna()
                
                # calculate the realized volatility
                rv = (min_log_return ** 2).sum()
                rv_records.append({'DATE': date, 'RV': rv, 'Outlier_Percentage': outlier_percentage})
                
                # Explicitly delete temporary objects to free memory
                del daily_df, minute_vwap, min_log_return
            else:
                # Use close-to-open prices within each minute
                close_price = daily_df['PRICE'].resample('1min').last()
                open_price = daily_df['PRICE'].resample('1min').first()
                min_log_return = np.log(close_price) - np.log(open_price)
                
                # remove the missing values
                min_log_return = min_log_return.dropna()
                
                # calculate the realized volatility
                rv = (min_log_return ** 2).sum()
                rv_records.append({'DATE': date, 'RV': rv, 'Outlier_Percentage': outlier_percentage})
                
                # Explicitly delete temporary objects to free memory
                del daily_df, close_price, open_price, min_log_return
        
        # Delete the year's dataframe and force garbage collection after each year
        del df, dates
        gc.collect()
    
    rv_table = pd.DataFrame(rv_records)
    rv_table['SQRT_RV'] = np.sqrt(rv_table['RV'])
    rv_table['LOG_RV'] = np.log(rv_table['RV'])
    
    return rv_table


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(
        description='Calculate daily realized volatility from tick-by-tick SPY data.'
    )
    
    parser.add_argument(
        '--vwap',
        action='store_true',
        help='Use VWAP (Volume-Weighted Average Price) for calculating minute-level returns. '
             'Default: use close-to-open prices within each minute.'
    )
    
    parser.add_argument(
        '--regular_hours_only',
        action='store_true',
        help='Only use regular trading hours. '
             'Default: use all hours.'
    )
    
    args = parser.parse_args()
    
    # Calculate RV
    rv_table = main(
        use_vwap=args.vwap,
        regular_hours_only=args.regular_hours_only,
        remove_outliers=True,
        outlier_method='iqr',
        outlier_multiplier=10.0
    )
    
    # Save results
    if args.vwap:
        output_path = f'/home/linyuchang/zzf/GLAM_data//SPY_RV_vwap_iqr10_{"regular_hours" if args.regular_hours_only else "all_hours"}.csv'
    else:
        output_path = f'/home/linyuchang/zzf/GLAM_data//SPY_RV_iqr10_{"regular_hours" if args.regular_hours_only else "all_hours"}.csv'
        
    rv_table.to_csv(output_path, index=False)