#!/usr/bin/env python3
"""
Cryptocurrency Correlation Analysis Tool

This program fetches cryptocurrency price data from CoinGecko API,
performs correlation analysis between different tokens, and outputs
the results both as a formatted table and JSON file.
"""

import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from tabulate import tabulate
import time
import os
import argparse
import csv
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional


class CryptoCorrelationAnalyzer:
    """Main class for cryptocurrency correlation analysis"""
    
    def __init__(self, config_file: str = "config.json", days_override: Optional[int] = None):
        """Initialize with configuration file and optional days override"""
        self.config = self.load_config(config_file)
        self.base_url = "https://api.coingecko.com/api/v3"
        self.cache_dir = Path("cache")
        self.cache_dir.mkdir(exist_ok=True)
        
        # Override days parameter if provided
        if days_override is not None:
            self.config['days'] = days_override
        
    def load_config(self, config_file: str) -> dict:
        """Load configuration from JSON file"""
        try:
            with open(config_file, 'r') as f:
                config = json.load(f)
            
            if not config.get('coingecko_api_key'):
                print("Warning: No CoinGecko API key found in config.json")
                print("You can still use the free tier with rate limits")
            
            return config
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file {config_file} not found")
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON in {config_file}")
    
    def _get_cache_key(self, token_id: str, days: int) -> str:
        """Generate cache key for token data"""
        return f"{token_id}_{days}d_{self.config.get('vs_currency', 'usd')}"
    
    def _get_cache_file_path(self, cache_key: str) -> Path:
        """Get cache file path for a given cache key"""
        return self.cache_dir / f"{cache_key}.pkl"
    
    def _is_cache_valid(self, cache_file: Path, max_age_hours: int = 1) -> bool:
        """Check if cache file is valid and not too old"""
        if not cache_file.exists():
            return False
        
        file_age = datetime.now() - datetime.fromtimestamp(cache_file.stat().st_mtime)
        return file_age < timedelta(hours=max_age_hours)
    
    def _save_to_cache(self, cache_key: str, data: pd.DataFrame):
        """Save data to cache"""
        cache_file = self._get_cache_file_path(cache_key)
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump({
                    'data': data,
                    'timestamp': datetime.now(),
                    'cache_key': cache_key
                }, f)
        except Exception as e:
            print(f"Warning: Failed to save cache for {cache_key}: {e}")
    
    def _load_from_cache(self, cache_key: str) -> Optional[pd.DataFrame]:
        """Load data from cache"""
        cache_file = self._get_cache_file_path(cache_key)
        try:
            with open(cache_file, 'rb') as f:
                cached_data = pickle.load(f)
                return cached_data['data']
        except Exception as e:
            print(f"Warning: Failed to load cache for {cache_key}: {e}")
            return None
    
    def fetch_price_data(self, token_id: str, days: int = 30) -> Optional[pd.DataFrame]:
        """
        Fetch historical price data for a single token from CoinGecko with caching
        
        Args:
            token_id: CoinGecko token ID (e.g., 'bitcoin', 'ethereum')
            days: Number of days of historical data to fetch
            
        Returns:
            DataFrame with timestamps and prices, or None if failed
        """
        cache_key = self._get_cache_key(token_id, days)
        cache_file = self._get_cache_file_path(cache_key)
        
        # Try to load from cache first
        if self._is_cache_valid(cache_file, max_age_hours=2):  # Cache valid for 2 hours
            print(f"Loading cached data for {token_id}...")
            cached_data = self._load_from_cache(cache_key)
            if cached_data is not None:
                return cached_data
        
        # Cache miss or invalid, fetch from API
        url = f"{self.base_url}/coins/{token_id}/market_chart"
        
        params = {
            'vs_currency': self.config.get('vs_currency', 'usd'),
            'days': days,
            'interval': 'daily'
        }
        
        # Add API key if available
        if self.config.get('coingecko_api_key'):
            params['x_cg_demo_api_key'] = self.config['coingecko_api_key']
        
        try:
            print(f"Fetching fresh data for {token_id}...")
            response = requests.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            
            if 'prices' not in data:
                print(f"No price data found for {token_id}")
                return None
            
            # Convert to DataFrame
            prices = data['prices']
            df = pd.DataFrame(prices, columns=['timestamp', 'price'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df['date'] = df['timestamp'].dt.date
            df = df.set_index('date')
            
            # Add token column for identification
            df['token'] = token_id
            
            result_df = df[['price', 'token']]
            
            # Save to cache
            self._save_to_cache(cache_key, result_df)
            
            return result_df
            
        except requests.exceptions.RequestException as e:
            print(f"Error fetching data for {token_id}: {e}")
            return None
        except KeyError as e:
            print(f"Unexpected data format for {token_id}: {e}")
            return None
    
    def fetch_all_token_data(self) -> pd.DataFrame:
        """
        Fetch price data for all tokens in config
        
        Returns:
            Combined DataFrame with all token prices
        """
        all_data = []
        tokens = self.config.get('tokens', [])
        days = self.config.get('days', 30)
        
        if not tokens:
            raise ValueError("No tokens specified in config.json")
        
        for token in tokens:
            # Add delay to respect rate limits
            if len(all_data) > 0:
                time.sleep(1)
            
            token_data = self.fetch_price_data(token, days)
            if token_data is not None:
                all_data.append(token_data)
        
        if not all_data:
            raise ValueError("No data could be fetched for any tokens")
        
        # Combine all data
        combined_df = pd.concat(all_data, ignore_index=False)
        return combined_df
    
    def calculate_correlations(self, price_data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate correlation matrix between all tokens
        
        Args:
            price_data: DataFrame with price data for all tokens
            
        Returns:
            Correlation matrix as DataFrame
        """
        # Pivot data to have tokens as columns
        pivot_df = price_data.pivot_table(
            index=price_data.index, 
            columns='token', 
            values='price'
        )
        
        # Calculate daily returns (percentage change)
        returns = pivot_df.pct_change().dropna()
        
        # Calculate correlation matrix
        correlation_matrix = returns.corr()
        
        return correlation_matrix
    
    def format_correlation_table(self, correlation_matrix: pd.DataFrame) -> str:
        """
        Format correlation matrix as a readable table
        
        Args:
            correlation_matrix: Correlation matrix DataFrame
            
        Returns:
            Formatted table string
        """
        # Round to 3 decimal places for readability
        rounded_matrix = correlation_matrix.round(3)
        
        # Create table with headers
        table_data = []
        tokens = list(correlation_matrix.columns)
        
        # Add header row
        headers = ['Token'] + tokens
        
        # Add data rows
        for token in tokens:
            row = [token] + [rounded_matrix.loc[token, col] for col in tokens]
            table_data.append(row)
        
        return tabulate(table_data, headers=headers, tablefmt='grid')
    
    def save_correlation_json(self, correlation_matrix: pd.DataFrame, output_file: str = "correlation_results.json"):
        """
        Save correlation results to JSON file
        
        Args:
            correlation_matrix: Correlation matrix DataFrame
            output_file: Output JSON file path
        """
        # Convert to dictionary format
        correlation_dict = {}
        tokens = list(correlation_matrix.columns)
        
        for token1 in tokens:
            correlation_dict[token1] = {}
            for token2 in tokens:
                correlation_dict[token1][token2] = round(correlation_matrix.loc[token1, token2], 4)
        
        # Add metadata
        results = {
            "timestamp": datetime.now().isoformat(),
            "analysis_period_days": self.config.get('days', 30),
            "vs_currency": self.config.get('vs_currency', 'usd'),
            "tokens_analyzed": tokens,
            "correlation_matrix": correlation_dict
        }
        
        # Save to file (overwrite existing)
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Correlation results saved to {output_file}")
    
    def save_correlation_csv(self, correlation_matrix: pd.DataFrame, output_file: str = "correlation_results.csv"):
        """
        Save correlation results to CSV file
        
        Args:
            correlation_matrix: Correlation matrix DataFrame
            output_file: Output CSV file path
        """
        # Round to 4 decimal places for readability
        rounded_matrix = correlation_matrix.round(4)
        
        # Save the correlation matrix directly as CSV
        # This preserves the matrix format with token names as both row and column headers
        rounded_matrix.to_csv(output_file)
        
        print(f"Correlation matrix saved to {output_file}")
    
    def clear_cache(self):
        """Clear all cached data"""
        try:
            import shutil
            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir)
                self.cache_dir.mkdir(exist_ok=True)
                print("Cache cleared successfully")
            else:
                print("No cache directory found")
        except Exception as e:
            print(f"Error clearing cache: {e}")
    
    def cache_info(self):
        """Display cache information"""
        if not self.cache_dir.exists():
            print("No cache directory found")
            return
        
        cache_files = list(self.cache_dir.glob("*.pkl"))
        if not cache_files:
            print("No cached files found")
            return
        
        print(f"Cache directory: {self.cache_dir}")
        print(f"Number of cached files: {len(cache_files)}")
        
        total_size = sum(f.stat().st_size for f in cache_files)
        print(f"Total cache size: {total_size / 1024:.1f} KB")
        
        print("\nCached tokens:")
        for cache_file in sorted(cache_files):
            try:
                with open(cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                    timestamp = cached_data['timestamp']
                    age = datetime.now() - timestamp
                    cache_key = cached_data['cache_key']
                    print(f"  {cache_key}: {timestamp.strftime('%Y-%m-%d %H:%M')} ({age.total_seconds()/3600:.1f}h ago)")
            except Exception:
                print(f"  {cache_file.name}: (corrupted)")
    
    def run_analysis(self):
        """
        Main function to run the complete correlation analysis
        """
        try:
            print("Starting Cryptocurrency Correlation Analysis...")
            print("=" * 50)
            
            # Fetch price data
            print("Fetching price data from CoinGecko...")
            price_data = self.fetch_all_token_data()
            
            print(f"Successfully fetched data for {len(price_data['token'].unique())} tokens")
            print(f"Data range: {price_data.index.min()} to {price_data.index.max()}")
            print()
            
            # Calculate correlations
            print("Calculating correlations...")
            correlation_matrix = self.calculate_correlations(price_data)
            
            # Display results in table format
            print("CORRELATION ANALYSIS RESULTS")
            print("=" * 50)
            table_output = self.format_correlation_table(correlation_matrix)
            print(table_output)
            print()
            
            # Save to JSON and CSV
            self.save_correlation_json(correlation_matrix)
            self.save_correlation_csv(correlation_matrix)
            
            print("Analysis complete!")
            print("\nInterpretation:")
            print("- Values close to 1.0: Strong positive correlation")
            print("- Values close to 0.0: No correlation")
            print("- Values close to -1.0: Strong negative correlation")
            
        except Exception as e:
            print(f"Error during analysis: {e}")
            raise


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Cryptocurrency Correlation Analysis Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                    # Use default 365 days (1 year)
  %(prog)s --days 30          # Analyze past 30 days
  %(prog)s --days 90          # Analyze past 90 days (3 months)
  %(prog)s --days 180         # Analyze past 180 days (6 months)
  %(prog)s --days 730         # Analyze past 730 days (2 years)
  %(prog)s --clear-cache      # Clear all cached data
  %(prog)s --cache-info       # Show cache information

Caching:
  Data is automatically cached for 2 hours to reduce API calls.
  Use --clear-cache to force fresh data retrieval.

Interpretation of correlation values:
  1.0  = Perfect positive correlation (move together)
  0.7+ = Strong positive correlation
  0.3+ = Moderate positive correlation
  0.0  = No correlation (independent movement)
 -0.3- = Moderate negative correlation
 -0.7- = Strong negative correlation
 -1.0  = Perfect negative correlation (move opposite)
        """
    )
    
    parser.add_argument(
        '--days', 
        type=int, 
        default=365,
        help='Number of days of historical data to analyze (default: 365 days / 1 year)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.json',
        help='Path to configuration file (default: config.json)'
    )
    
    parser.add_argument(
        '--clear-cache',
        action='store_true',
        help='Clear all cached data and exit'
    )
    
    parser.add_argument(
        '--cache-info',
        action='store_true',
        help='Show cache information and exit'
    )
    
    args = parser.parse_args()
    
    try:
        analyzer = CryptoCorrelationAnalyzer(
            config_file=args.config,
            days_override=args.days
        )
        
        # Handle cache management commands
        if args.clear_cache:
            analyzer.clear_cache()
            return 0
        
        if args.cache_info:
            analyzer.cache_info()
            return 0
        
        print(f"Analyzing correlation over the past {args.days} days ({args.days/365:.1f} years)")
        print("=" * 60)
        
        analyzer.run_analysis()
    except Exception as e:
        print(f"Fatal error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())